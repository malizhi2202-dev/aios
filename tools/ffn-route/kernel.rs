// Included inside host::transposed to use the engine's existing integer dot products.
use super::route::{Bound, Counts, GROUPS, HOT, STOPS};
pub(super) fn route_blocks(m: &Transposed) -> &[Q4_16x2] {
    match m {
        Transposed::Q4 {
            blocks,
            rows: 9728,
            nb: 10,
            tiled: false,
        } => blocks,
        _ => panic!("route requires 9728 x 2560 Q4"),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn front<const N: usize>(
    gate: &[Q4_16x2],
    up: &[Q4_16x2],
    acts: &[Activation],
    start: usize,
    buf: &mut [f32],
) {
    let a: [&Activation; N] = core::array::from_fn(|t| &acts[t]);
    for (j, vals) in buf.chunks_exact_mut(16 * N).enumerate() {
        let i = start + j;
        let g = unsafe { q4_group_n::<N>(&gate[i * 10..][..10], &a) };
        let u = if i < HOT {
            unsafe { q4_group_n::<N>(&up[i * 10..][..10], &a) }
        } else {
            [_mm512_set1_ps(1.0); N]
        };
        for t in 0..N {
            let dst = &mut vals[t * 16..][..16];
            let mut tmp = [0f32; 16];
            unsafe {
                _mm512_storeu_ps(dst.as_mut_ptr(), g[t]);
                _mm512_storeu_ps(tmp.as_mut_ptr(), u[t]);
            }
            crate::swiglu_slice(dst, &tmp);
        }
    }
}

// Bounds use the same Q4 block order and accumulator as q4_group_n. A failed
// test resumes the live accumulator. No re-reading the prefix to finish it.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn finish<const N: usize>(
    up: &[Q4_16x2],
    acts: &[Activation],
    first: usize,
    buf: &mut [f32],
    bounds: &[Bound],
    predict: &[f32],
    xnorm: &[[f32; 5]],
    threshold: &[f32],
) -> Counts {
    let a: [&Activation; N] = core::array::from_fn(|t| &acts[t]);
    let mut c = Counts::default();
    let mask = _mm256_set1_epi8(15);
    'groups: for (j, vals) in buf.chunks_exact_mut(16 * N).enumerate() {
        let i = first + j;
        let mut test = true;
        let prior = unsafe { _mm512_loadu_ps(predict[i * 16..].as_ptr()) };
        let mut gate = [_mm512_setzero_ps(); N];
        for t in 0..N {
            let s = unsafe { _mm512_loadu_ps(vals[t * 16..].as_ptr()) };
            gate[t] = s;
            let y = _mm512_mul_ps(_mm512_abs_ps(s), prior);
            // Prediction only chooses the inspection schedule, never permission to skip.
            test &=
                _mm512_cmp_ps_mask::<_CMP_LT_OQ>(y, _mm512_set1_ps(threshold[t] * 2.0)) == 0xffff;
        }
        if !test {
            let u = unsafe { q4_group_n::<N>(&up[i * 10..][..10], &a) };
            for t in 0..N {
                unsafe {
                    _mm512_storeu_ps(vals[t * 16..].as_mut_ptr(), _mm512_mul_ps(gate[t], u[t]))
                }
            }
            c.direct += 1;
            continue;
        }
        let mut tot = [_mm512_setzero_ps(); N];
        let mut cursor = 0;
        for (k, &stop) in STOPS.iter().enumerate() {
            while cursor < stop {
                unsafe { q4_blk_n(&up[i * 10 + cursor], cursor, &a, mask, &mut tot) };
                cursor += 1;
            }
            let w = unsafe { _mm512_loadu_ps(bounds[i - HOT].tail[k].as_ptr()) };
            let mut safe = true;
            for t in 0..N {
                let partial = _mm512_mul_ps(_mm512_abs_ps(tot[t]), _mm512_set1_ps(a[t].step));
                let rem = _mm512_mul_ps(w, _mm512_set1_ps(xnorm[t][k]));
                let y = _mm512_mul_ps(_mm512_abs_ps(gate[t]), _mm512_add_ps(partial, rem));
                if _mm512_cmp_ps_mask::<_CMP_LT_OQ>(y, _mm512_set1_ps(threshold[t])) != 0xffff {
                    safe = false;
                    break;
                }
            }
            if safe {
                vals.fill(0.0);
                c.ends[k] += 1;
                continue 'groups;
            }
        }
        while cursor < 10 {
            unsafe { q4_blk_n(&up[i * 10 + cursor], cursor, &a, mask, &mut tot) };
            cursor += 1;
        }
        for t in 0..N {
            let u = _mm512_mul_ps(tot[t], _mm512_set1_ps(a[t].step));
            unsafe { _mm512_storeu_ps(vals[t * 16..].as_mut_ptr(), _mm512_mul_ps(gate[t], u)) }
        }
        c.fallback += 1;
    }
    c
}

pub(super) fn routed(
    pool: &mut Pool,
    g: &Transposed,
    u: &Transposed,
    act: &[Activation],
    tmp: &mut [f32],
    bounds: &[Bound],
    prior: &[f32],
) -> Counts {
    assert!(active_isa() == Isa::Avx512Vnni);
    let n = act.len();
    let nt = pool.dispatch_threads(n);
    let (gb, ub) = (route_blocks(g), route_blocks(u));
    assert_eq!(tmp.len(), GROUPS * n * 16);
    let addr = tmp.as_mut_ptr() as usize;
    macro_rules! dispatch {
        ($f:ident, $($x:expr),+) => {{
            // active_isa also checks F16C, FMA, VL, BW and DQ.
            unsafe{match n{
                1=>$f::<1>($($x),+),2=>$f::<2>($($x),+),3=>$f::<3>($($x),+),4=>$f::<4>($($x),+),
                5=>$f::<5>($($x),+),6=>$f::<6>($($x),+),7=>$f::<7>($($x),+),8=>$f::<8>($($x),+),_=>unreachable!()
            }}
        }}
    }
    pool.scope(nt, |tid, nt| {
        // Each thread owns two disjoint group ranges. The scope joins before
        // the main thread observes the completed prefix.
        for base in [0, HOT] {
            let start = base + HOT * tid / nt;
            let end = base + HOT * (tid + 1) / nt;
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    (addr as *mut f32).add(start * n * 16),
                    (end - start) * n * 16,
                )
            };
            dispatch!(front, gb, ub, act, start, dst);
        }
    });
    let mut peak = [1e-16f32; 8];
    for row in tmp[..HOT * n * 16].chunks_exact(16 * n) {
        for t in 0..n {
            for &v in &row[t * 16..][..16] {
                peak[t] = peak[t].max(v.abs());
            }
        }
    }
    // Guard band below the 0.5 activation quantizer threshold. Covers the
    // remaining <=10 fp32 additions, scaling, gate multiply and rounding.
    let threshold = peak.map(|v| v * (0.499 / 8191.));
    let mut xn = [[0f32; 5]; 8];
    for (t, a) in act.iter().enumerate() {
        let mut sum = 0i64;
        for b in (0..10).rev() {
            let s = a.q[b * 256..][..256]
                .iter()
                .map(|&x| i64::from(x) * i64::from(x))
                .sum::<i64>();
            sum += s;
            if let Some(k) = STOPS.iter().position(|&v| v == b) {
                xn[t][k] = (sum as f64).sqrt() as f32 * a.step;
            }
        }
    }
    let stats: Vec<_> = (0..nt).map(|_| std::sync::OnceLock::new()).collect();
    let addr = tmp.as_mut_ptr() as usize;
    pool.scope(nt, |tid, nt| {
        let start = HOT + HOT * tid / nt;
        let end = HOT + HOT * (tid + 1) / nt;
        let dst = unsafe {
            std::slice::from_raw_parts_mut(
                (addr as *mut f32).add(start * n * 16),
                (end - start) * n * 16,
            )
        };
        let r = dispatch!(finish, ub, act, start, dst, bounds, prior, &xn, &threshold);
        assert!(stats[tid].set(r).is_ok());
    });
    let mut sum = Counts::default();
    for stat in stats {
        sum.add(stat.into_inner().unwrap())
    }
    sum
}
