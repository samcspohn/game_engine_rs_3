# Physics wrap-up

What has to land before physics is put down for other work, in order. Each
item was checked against the code on 2026-12-09. Delete an item when it is
done, and delete this file once the list is empty.

## 1. Collision layers and filters

No collider has a layer or mask, so every shape touches every other, and
`raycast` can't skip its caster's team. Contacts and queries should share one
mask test.

## 2. Contact and trigger events

There is no sensor collider and no begin or end event. Scripts learn about
hits only by casting rays. Events should be handed out per step with the
snapshot, in the same batch shape as everything else.

## 3. Compound bodies

`describe` reads only the entity's own components. A collider on a child
entity becomes a separate fixed body at the child's pose, even under a
dynamic parent. Child colliders should merge into the nearest ancestor body.
With `MeshCollider` fixed-only, a dynamic body can be only one primitive
until then.

## 4. Shape casts and overlap queries

Sphere, box and capsule casts and an overlap test, on the trees and snapshot
`raycast` already reads. A character controller needs them.

## Later

- joints
- body settings: a mass override, axis locks and gravity scale
- queries on rapier
- the performance items in [todo](todo.md), unless a real scene shows one
  limiting the frame
