//! The separating axis test of many box pairs at once, one pair per SIMD lane.
//! It runs 8 lanes on a CPU with AVX2 and 4 otherwise, as docs/notes/physics.md explains.

use std::simd::cmp::SimdPartialOrd;
use std::simd::num::SimdFloat;
use std::simd::{Mask, Select, Simd, StdFloat};
use std::sync::OnceLock;

use super::collide::{BoxPair, Sat, box_sat};

/// How many pairs one test covers. `ENGINE_SAT_LANES=1` runs the scalar test, for comparing.
fn lanes() -> usize {
    static LANES: OnceLock<usize> = OnceLock::new();
    *LANES.get_or_init(|| match std::env::var("ENGINE_SAT_LANES") {
        Ok(v) if v == "1" => 1,
        Ok(v) if v == "4" => 4,
        _ if avx2() => 8,
        _ => 4,
    })
}

#[cfg(target_arch = "x86_64")]
fn avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(not(target_arch = "x86_64"))]
fn avx2() -> bool {
    false
}

/// Fills `out` with the test of each pair, in order.
pub(super) fn separate(pairs: &[BoxPair], out: &mut Vec<Sat>) {
    out.clear();
    match lanes() {
        1 => out.extend(pairs.iter().map(box_sat)),
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `lanes` picks 8 only when the CPU has AVX2 and FMA.
        8 => unsafe { separate_avx2(pairs, out) },
        _ => separate_in::<4>(pairs, out),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn separate_avx2(pairs: &[BoxPair], out: &mut Vec<Sat>) {
    separate_in::<8>(pairs, out);
}

type F<const N: usize> = Simd<f32, N>;
type V<const N: usize> = [F<N>; 3];

/// `box_sat` over `N` pairs at a time. A short last batch repeats its last pair in the spare lanes.
/// Note: it inlines into its caller, so the AVX2 caller compiles it with 8-wide instructions.
#[inline(always)]
fn separate_in<const N: usize>(pairs: &[BoxPair], out: &mut Vec<Sat>) {
    for batch in pairs.chunks(N) {
        let lane = |f: fn(&BoxPair) -> f32| {
            F::<N>::from_array(std::array::from_fn(|l| f(&batch[l.min(batch.len() - 1)])))
        };
        let ua = axes([
            lane(|p| p.qa.x),
            lane(|p| p.qa.y),
            lane(|p| p.qa.z),
            lane(|p| p.qa.w),
        ]);
        let ub = axes([
            lane(|p| p.qb.x),
            lane(|p| p.qb.y),
            lane(|p| p.qb.z),
            lane(|p| p.qb.w),
        ]);
        let d = [lane(|p| p.d.x), lane(|p| p.d.y), lane(|p| p.d.z)];
        let ha = [lane(|p| p.ha.x), lane(|p| p.ha.y), lane(|p| p.ha.z)];
        let hb = [lane(|p| p.hb.x), lane(|p| p.hb.y), lane(|p| p.hb.z)];
        let speculative = lane(|p| p.speculative);
        let r: [V<N>; 3] = std::array::from_fn(|i| std::array::from_fn(|j| dot(ua[i], ub[j])));
        let abs = r.map(|row| row.map(|x| x.abs()));
        let t: V<N> = std::array::from_fn(|i| dot(ua[i], d));
        let mut apart = Mask::<i32, N>::splat(false);
        let mut keep = |best: &mut (F<N>, F<N>), s: F<N>, at: usize| {
            apart |= s.simd_gt(speculative);
            let better = s.simd_gt(best.0);
            *best = (
                better.select(s, best.0),
                better.select(F::splat(at as f32), best.1),
            );
        };
        let none = (F::splat(f32::MIN), F::splat(0.0));
        let (mut fa, mut fb, mut edge) = (none, none, none);
        for i in 0..3 {
            keep(&mut fa, t[i].abs() - ha[i] - dot(hb, abs[i]), i);
            let (column, abs_column) = (
                [r[0][i], r[1][i], r[2][i]],
                [abs[0][i], abs[1][i], abs[2][i]],
            );
            keep(
                &mut fb,
                dot(t, column).abs() - hb[i] - dot(ha, abs_column),
                i,
            );
        }
        for i in 0..3 {
            let (i1, i2) = ((i + 1) % 3, (i + 2) % 3);
            for j in 0..3 {
                let (j1, j2) = ((j + 1) % 3, (j + 2) % 3);
                let len = (r[i1][j] * r[i1][j] + r[i2][j] * r[i2][j]).sqrt();
                let along = (t[i2] * r[i1][j] - t[i1] * r[i2][j]).abs();
                let reach_a = ha[i1] * abs[i2][j] + ha[i2] * abs[i1][j];
                let reach_b = hb[j1] * abs[i][j2] + hb[j2] * abs[i][j1];
                let s = (along - reach_a - reach_b) / len;
                // Note: near-parallel edges give no axis, as in `box_sat`.
                let s = len.simd_ge(F::splat(1e-5)).select(s, F::splat(f32::MIN));
                keep(&mut edge, s, i * 3 + j);
            }
        }
        let apart = apart.to_array();
        let (fa, fb, edge) = (
            (fa.0.to_array(), fa.1.to_array()),
            (fb.0.to_array(), fb.1.to_array()),
            (edge.0.to_array(), edge.1.to_array()),
        );
        out.extend((0..batch.len()).map(|l| {
            let e = edge.1[l] as usize;
            Sat {
                apart: apart[l],
                fa: (fa.0[l], fa.1[l] as usize),
                fb: (fb.0[l], fb.1[l] as usize),
                edge: (edge.0[l], e / 3, e % 3),
            }
        }));
    }
}

#[inline(always)]
fn dot<const N: usize>(a: V<N>, b: V<N>) -> F<N> {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// A box's three axes from its turn, as glam's `Mat3::from_quat` gives them.
#[inline(always)]
fn axes<const N: usize>([x, y, z, w]: [F<N>; 4]) -> [V<N>; 3] {
    let (x2, y2, z2) = (x + x, y + y, z + z);
    let (xx, xy, xz) = (x * x2, x * y2, x * z2);
    let (yy, yz, zz) = (y * y2, y * z2, z * z2);
    let (wx, wy, wz) = (w * x2, w * y2, w * z2);
    let one = F::splat(1.0);
    [
        [one - (yy + zz), xy + wz, xz - wy],
        [xy - wz, one - (xx + zz), yz + wx],
        [xz + wy, yz - wx, one - (xx + yy)],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec3};

    #[test]
    fn every_lane_count_agrees_with_the_scalar_test() {
        let mut seed = 1u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        let mut v = || Vec3::new(next(), next(), next());
        let pairs: Vec<BoxPair> = (0..1001)
            .map(|k| {
                let qa = Quat::from_scaled_axis(v() * 6.0 - 3.0);
                // Note: every third pair is nearly aligned, where edge axes vanish.
                let turn = if k % 3 == 0 { 1e-4 } else { 6.0 };
                let qb = qa * Quat::from_scaled_axis((v() - 0.5) * turn);
                let (ha, hb) = (v() + 0.1, v() + 0.1);
                let d = (v() - 0.5) * 4.0;
                BoxPair {
                    qa,
                    qb,
                    d,
                    ha,
                    hb,
                    speculative: 0.01,
                }
            })
            .collect();
        let want: Vec<Sat> = pairs.iter().map(box_sat).collect();
        let mut got = Vec::new();
        let mut check = |got: &[Sat], lanes: usize| {
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.apart, w.apart, "{lanes} lanes, pair {k}");
                if w.apart {
                    continue;
                }
                let close = |a: f32, b: f32| (a - b).abs() < 1e-4;
                let same =
                    (g.fa.1, g.fb.1, g.edge.1, g.edge.2) == (w.fa.1, w.fb.1, w.edge.1, w.edge.2);
                let near =
                    close(g.fa.0, w.fa.0) && close(g.fb.0, w.fb.0) && close(g.edge.0, w.edge.0);
                assert!(same && near, "{lanes} lanes, pair {k}");
            }
        };
        separate_in::<4>(&pairs, &mut got);
        check(&got, 4);
        if avx2() {
            got.clear();
            // SAFETY: the CPU has AVX2 and FMA.
            unsafe { separate_avx2(&pairs, &mut got) };
            check(&got, 8);
        }
    }
}
