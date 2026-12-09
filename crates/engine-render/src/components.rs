//! Renderer-side ECS components.
//!
//! These implement the core [`engine_core::Component`] trait but live in
//! `engine-render` because they bridge the ECS to GPU state. Today that's just
//! [`MeshRenderer`].

use std::path::Path;

use parking_lot::Mutex;

use engine_core::asset::{self, MeshId};
use engine_core::component::OnChange;
use engine_core::material::{self, MaterialId};
use engine_core::reflect::Export;
use engine_core::util::parallel::global::parallel_map;
use engine_core::{Component, Entity, Transform, World, WorldId};

use crate::gpu_renderers::{MATERIAL_INHERIT, NO_RENDERER};

/// A drawable mesh attached to an entity.
///
/// The component stores only a stable [`MeshId`] — never a path. Its
/// constructor resolves the path against the global [`asset`] registry
/// (deduped), so the returned id points at the placeholder until an async load
/// completes (or the error mesh if it fails). The renderer's `MeshId` never
/// changes; the registry's redirect map handles the placeholder→real swap.
///
/// # Materials
///
/// By default a renderer **inherits** the mesh's authored material (whatever
/// the OBJ MTL / glTF primitive assigned, or the engine default) — resolved
/// GPU-side, so it tracks the mesh through its placeholder→real swap with no
/// component involvement. [`with_material`](Self::with_material) /
/// [`set_material`](Self::set_material) override it with an explicit
/// [`MaterialId`]; swapping back to [`None`] restores inheritance.
///
/// Each slot it is added to or removed from gets a `(transform_id, mesh_id,
/// material_word)` record at the frame boundary, from what the slot holds then
/// ([`Component::ON_CHANGE`]). The renderer drains them and scatters them into
/// the `GPURenderers` buffer each frame. `set_material` on a live entity
/// pushes a fresh record over the same slot.
///
/// # Reflection
///
/// Both properties route through methods rather than the fields behind them:
/// a plain write would skip the registry refcount and the GPU record, which
/// is why the derive has method routing at all (ADR-0010 §3).
#[derive(Export)]
pub struct MeshRenderer {
    #[export(get = mesh_id, set = set_mesh)]
    mesh_id: MeshId,
    /// Explicit material override; `None` = inherit the mesh's authored
    /// material (scattered as [`MATERIAL_INHERIT`]).
    #[export(get = material, set = set_material)]
    material: Option<MaterialId>,
}

/// A copy is one more renderer drawing the mesh and material.
impl Clone for MeshRenderer {
    fn clone(&self) -> Self {
        asset::global().lock().retain(self.mesh_id);
        if let Some(m) = self.material {
            material::global().lock().retain(m);
        }
        Self { ..*self }
    }
}

impl MeshRenderer {
    /// Request `path` from the global asset registry and store the resulting
    /// (deduped) [`MeshId`]. The mesh resolves to the placeholder until a
    /// loader resolves it. The renderer inherits the mesh's authored
    /// material.
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self {
            mesh_id: asset::request_path(path.as_ref()),
            material: None,
        }
    }
}

impl MeshRenderer {
    /// Renderers of `mesh` for `World::spawn_many(n)`, with all `n` references taken in one lock.
    /// Note: the closure must be called `n` times, as the batch does.
    pub fn many(mesh: MeshId, n: usize) -> impl Fn(usize) -> Self + Send + Sync + 'static {
        asset::global().lock().retain_n(mesh, n as u32);
        move |_| Self {
            mesh_id: mesh,
            material: None,
        }
    }
}

impl Default for MeshRenderer {
    /// No mesh chosen: draws the placeholder until one is dropped onto the
    /// `mesh_id` property, which is what the inspector's typed drop target
    /// is for.
    fn default() -> Self {
        Self {
            mesh_id: asset::global().lock().empty(),
            material: None,
        }
    }
}

impl MeshRenderer {
    /// Build a renderer directly from an existing [`MeshId`] — no path
    /// lookup. Used when instantiating a subscene template (each template
    /// proxy already minted its id) or wherever a handle is shared without
    /// re-requesting the path. Bumps the registry refcount, so this
    /// renderer counts toward the id's instance total like a `new` would.
    pub fn from_id(mesh_id: MeshId) -> Self {
        asset::global().lock().retain(mesh_id);
        Self {
            mesh_id,
            material: None,
        }
    }

    /// Builder-style explicit material override (bumps the material
    /// refcount). Apply before the component is added to an entity.
    pub fn with_material(mut self, material_id: MaterialId) -> Self {
        material::global().lock().retain(material_id);
        self.material = Some(material_id);
        self
    }

    /// Swap the mesh this renderer draws on a live entity; the change lands
    /// via the next frame's scatter. Refcounts move with it, so the old mesh
    /// can be evicted once nothing draws it.
    pub fn set_mesh(&mut self, transform: &Transform, mesh_id: MeshId) {
        {
            let mut reg = asset::global().lock();
            reg.retain(mesh_id);
            reg.release(self.mesh_id);
        }
        self.mesh_id = mesh_id;
        self.publish(transform);
    }

    /// Swap this renderer's material on a live entity: `Some(id)` overrides,
    /// `None` restores inheritance of the mesh's authored material. Takes
    /// the entity's transform to locate the GPU record; the change lands via
    /// the next frame's scatter.
    pub fn set_material(&mut self, transform: &Transform, material: Option<MaterialId>) {
        {
            let mut reg = material::global().lock();
            if let Some(id) = material {
                reg.retain(id);
            }
            if let Some(old) = self.material {
                reg.release(old);
            }
        }
        self.material = material;
        self.publish(transform);
    }

    /// The mesh this renderer draws (via the registry's redirect map).
    pub fn mesh_id(&self) -> MeshId {
        self.mesh_id
    }

    /// The explicit material override, if any (`None` = inheriting).
    pub fn material(&self) -> Option<MaterialId> {
        self.material
    }

    /// The material word scattered into the GPU record.
    fn material_word(&self) -> u32 {
        self.material.map_or(MATERIAL_INHERIT, |m| m.0)
    }

    /// What the GPU is told about slot `idx` while this renderer is on it.
    fn record(&self, idx: u32) -> [u32; 3] {
        [idx, self.mesh_id.0, self.material_word()]
    }

    /// Queue this renderer's current record, for a change made on a live entity.
    fn publish(&self, transform: &Transform) {
        let idx = transform.get_idx();
        push_records(transform.world(), [self.record(idx)]);
    }
}

/// Rewrites each changed slot's record from the renderer it holds now.
/// A slot without one gets [`NO_RENDERER`], which the cull kernel skips, or a deleted entity would keep drawing.
fn changed(world: &mut World, ids: &[u32]) {
    let w = &*world;
    let gone = |idx: u32| [idx, NO_RENDERER, MATERIAL_INHERIT];
    let record = |k: usize| {
        let r = w.get_component::<MeshRenderer>(Entity::new(ids[k]));
        r.map_or(gone(ids[k]), |r| r.lock().record(ids[k]))
    };
    push_records(world.id(), parallel_map(ids.len(), 1024, record));
}

impl Component for MeshRenderer {
    // Pure data — no per-frame `update`. The renderer pulls its state via the
    // GPURenderers buffer, not a component hook.
    const HAS_UPDATE: bool = false;
    const ON_CHANGE: Option<OnChange> = Some(changed);
}

// ─────────────────────────────────────────────────────────────────────────────
// Spawn queue
// ─────────────────────────────────────────────────────────────────────────────

/// By world, the records the renderer has yet to scatter, oldest first.
/// Note: static so a setter can reach it without `RenderContext`.
static RECORDS: Mutex<Vec<(WorldId, Vec<[u32; 3]>)>> = Mutex::new(Vec::new());

fn push_records(world: WorldId, records: impl IntoIterator<Item = [u32; 3]>) {
    let mut all = RECORDS.lock();
    match all.iter_mut().find(|(w, _)| *w == world) {
        Some((_, queued)) => queued.extend(records),
        None => all.push((world, records.into_iter().collect())),
    }
}

/// An undrawn world's records are left queued until a camera shows it.
pub(crate) fn take_spawns(world: WorldId) -> Vec<[u32; 3]> {
    let mut all = RECORDS.lock();
    let at = all.iter().position(|(w, _)| *w == world);
    at.map_or_else(Vec::new, |i| all.swap_remove(i).1)
}

/// Dead-world records are dropped to avoid a reused world id.
pub(crate) fn forget_dead_worlds(live: &[engine_core::WorldHandle]) {
    RECORDS
        .lock()
        .retain(|(id, _)| live.iter().any(|w| w.id() == *id));
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::asset::MeshSlot;

    /// `RECORDS` is process-global and several tests use world 0, so two
    /// tests asserting on their own records would steal each other's.
    /// Hold this for the whole of any test that pushes or drains.
    static QUEUE: Mutex<()> = Mutex::new(());

    #[test]
    fn new_requests_and_resolves_to_placeholder() {
        // Unique path so this test doesn't depend on other tests' requests.
        let r = MeshRenderer::new("components_test_unique_a.mesh");
        let slot = asset::global().lock().redirect_of(r.mesh_id());
        assert_eq!(slot, MeshSlot::PLACEHOLDER);
        assert_eq!(r.material(), None, "fresh renderers inherit");
    }

    #[test]
    fn spawn_queue_round_trips() {
        let _q = QUEUE.lock();
        // Drain any prior state, then push a known batch and drain it.
        let _ = take_spawns(0);
        push_records(0, [[5, 7, MATERIAL_INHERIT], [9, 2, 3]]);
        push_records(1, [[5, 4, 4]]);
        let drained = take_spawns(0);
        assert!(drained.contains(&[5, 7, MATERIAL_INHERIT]));
        assert!(drained.contains(&[9, 2, 3]));
        assert!(
            !drained.contains(&[5, 4, 4]),
            "another world's index would land on whatever slot shares it"
        );
        assert!(take_spawns(0).is_empty(), "queue must be empty after drain");
    }

    /// The case ADR-0010 says a naïve value model breaks on: the property is
    /// private, its setter refcounts, and the write has to reach the GPU.
    #[test]
    fn reflected_material_write_refcounts_and_scatters() {
        let _q = QUEUE.lock();
        use engine_core::reflect::{AssetRef, Value};
        use engine_core::transform::{_Transform, TransformHierarchy};

        let mut h = TransformHierarchy::new(0);
        let idx = h.create_transform(_Transform::default()).get_idx();
        let t = h.get_transform_unchecked(idx);

        let id = material::global()
            .lock()
            .create(engine_core::MaterialData::default());
        let before = material::global().lock().refcount_of(id);

        let mut r = MeshRenderer::new("components_test_unique_c.mesh");
        let _ = take_spawns(0);
        assert!(r.set("material", Value::Asset(Some(AssetRef::Material(id))), &t));

        assert_eq!(r.material(), Some(id));
        assert!(
            material::global().lock().refcount_of(id) > before,
            "retained"
        );
        assert!(
            take_spawns(0).contains(&[idx, r.mesh_id().0, id.0]),
            "a field write would not have reached the GPU"
        );
        assert_eq!(
            r.get("material"),
            Some(Value::Asset(Some(AssetRef::Material(id))))
        );
    }

    /// Deleting an entity used to leave its mesh drawing at a dead slot.
    /// The boundary after the removal writes the sentinel over it.
    #[test]
    fn removal_scatters_the_sentinel() {
        let _q = QUEUE.lock();
        use engine_core::transform::_Transform;
        // No frame is running in a test, so `&mut` is sound.
        let h = engine_core::new_world();
        let world = unsafe { h.get_mut() };
        let top = world.new_entity(_Transform::default());
        let child = world.new_entity(_Transform {
            parent: Some(top.id),
            .._Transform::default()
        });
        world.add_component(child, MeshRenderer::new("components_test_unique_f.mesh"));
        let _ = take_spawns(h.id());

        world.remove_entity(top);
        // Note: the boundary places a simulating world's arrays on the pool.
        use engine_core::util::parallel::{BackendKind, global};
        let _ = global::init(BackendKind::MyPool, 4);
        unsafe { engine_core::worlds::apply_pending(&[h.clone()]) };
        assert!(take_spawns(h.id()).contains(&[child.id, NO_RENDERER, MATERIAL_INHERIT]));
    }

    /// A slot destroyed and respawned at one boundary ends on its new renderer's record.
    #[test]
    fn a_reused_slot_ends_on_its_new_renderer() {
        let _q = QUEUE.lock();
        use engine_core::transform::_Transform;
        use engine_core::util::parallel::{BackendKind, global};
        let _ = global::init(BackendKind::MyPool, 4);
        let h = engine_core::new_world();
        // No frame is running in a test, so `&mut` is sound.
        let world = unsafe { h.get_mut() };
        let e = world.new_entity(_Transform::default());
        world.add_component(e, MeshRenderer::new("components_test_unique_i.mesh"));
        let next = MeshRenderer::new("components_test_unique_j.mesh");
        let mesh = next.mesh_id();
        unsafe { engine_core::worlds::apply_pending(&[h.clone()]) };
        let _ = take_spawns(h.id());

        h.destroy(e);
        h.spawn_many(1).with(MeshRenderer::many(mesh, 1)).build();
        unsafe { engine_core::worlds::apply_pending(&[h.clone()]) };
        let last = take_spawns(h.id()).into_iter().rfind(|r| r[0] == e.id);
        assert_eq!(last, Some([e.id, mesh.0, MATERIAL_INHERIT]));
    }

    /// A renderer in a non-simulating world still reaches the GPU: edit mode
    /// stops behaviour, not drawing, or the viewport would go black.
    #[test]
    fn an_edited_world_still_publishes_its_renderer() {
        let _q = QUEUE.lock();
        use engine_core::transform::_Transform;
        let h = engine_core::new_world();
        // No frame is running in a test, so `&mut` is sound.
        let doc = unsafe { h.get_mut() };
        doc.set_simulating(false);
        let e = doc.new_entity(_Transform::default());
        let _ = take_spawns(h.id());

        let r = MeshRenderer::new("components_test_unique_h.mesh");
        let mesh = r.mesh_id().0;
        doc.add_component(e, r);
        unsafe { engine_core::worlds::apply_pending(&[h.clone()]) };
        assert!(take_spawns(h.id()).contains(&[e.id, mesh, MATERIAL_INHERIT]));
    }

    /// A texture dragged onto the material slot: declined, and nothing moved.
    #[test]
    fn a_wrong_asset_kind_is_declined() {
        use engine_core::reflect::{AssetRef, Value};
        use engine_core::texture::TextureId;
        use engine_core::transform::{_Transform, TransformHierarchy};

        let mut h = TransformHierarchy::new(0);
        let idx = h.create_transform(_Transform::default()).get_idx();
        let t = h.get_transform_unchecked(idx);
        let mut r = MeshRenderer::new("components_test_unique_d.mesh");
        let wrong = Value::Asset(Some(AssetRef::Texture(TextureId(1))));
        assert!(!r.set("material", wrong, &t));
        assert_eq!(r.material(), None);
    }

    #[test]
    fn with_material_overrides_and_retains() {
        let id = material::global()
            .lock()
            .create(engine_core::MaterialData::default());
        let r = MeshRenderer::new("components_test_unique_b.mesh").with_material(id);
        assert_eq!(r.material(), Some(id));
        assert!(
            material::global().lock().refcount_of(id) >= 2,
            "with_material must retain"
        );
    }
}
