//! Groups in storage order: always Q8, switch Q8, switch Q4, always Q4.
//! Gate, Up and Down use the same permutation. Only one switch copy executes.
use super::*;
pub(crate) mod residual;
use crate::host::qwen4 as engine;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

const SWITCH: usize = 64;
const MAIN: usize = 320;
const LOW: usize = WIDTH - MAIN - SWITCH;
const PROJECTION: usize = DIM * RANK / 32 * 34;
const HEAD: usize = 2 * SWITCH * RANK / 32 * 34;
const RECORD: usize = HEAD + 4;
const fn bytes(n: usize, block: usize) -> usize {
    n * DIM / 32 * block
}
pub(crate) const DOWN: usize = bytes(MAIN + SWITCH, 34) + bytes(SWITCH + LOW, 18);
pub(crate) const GATE: usize = 2 * DOWN;
fn signature(root: &Path, cache: &Path) -> String {
    format!(
        "guided-v1-320-64-128/{:x}",
        Sha256::digest(engine::binding(root, cache))
    )
}
// Compare predicted activation energy per unit of projected input energy.
// Normalization also keeps the threshold useful on unseen, weak projections.
fn risk(head: &[u8], z: &[f32]) -> f32 {
    let p = q8::rows(head, z);
    let sum: f32 = (0..SWITCH)
        .map(|i| (silu(p[i]) * p[i + SWITCH]).powi(2))
        .sum();
    sum / dot(z, z).max(1e-12).powi(2)
}

#[cfg(test)]
fn prepare(gate: &[u8], down: &[u8], basis: &Basis, zs: &[Vec<f32>]) -> [Vec<u8>; 3] {
    let guide = ChannelGuide::build(&pack8(gate), basis);
    let mut scores = [0.; WIDTH];
    for z in zs {
        for (s, v) in scores.iter_mut().zip(guide.scores(z)) {
            *s += v * v;
        }
    }
    let mut energy = [0.; WIDTH];
    for (i, b) in down.chunks_exact(2).enumerate() {
        energy[i % WIDTH] += q8::bf(b).powi(2);
    }
    for i in 0..WIDTH {
        scores[i] *= energy[i];
    }
    let high = select(&scores, MAIN);
    let medium = select(&scores, MAIN + SWITCH);
    let ids = |a, b| {
        (0..WIDTH)
            .filter(|&i| high[i] == a && medium[i] == b)
            .collect::<Vec<_>>()
    };
    let dual = ids(false, true);
    let mut head = Vec::with_capacity(RECORD);
    for off in [0, WIDTH] {
        for &i in &dual {
            let start = (off + i) * 34;
            head.extend_from_slice(&guide.weights[start..start + 34]);
        }
    }
    assert_eq!(head.len(), HEAD);
    let mut rs: Vec<_> = zs.iter().map(|z| risk(&head, z)).collect();
    rs.sort_by(f32::total_cmp);
    let threshold = rs[rs.len() / 2];
    assert!(threshold.is_finite());
    head.extend_from_slice(&threshold.to_le_bytes());
    let mut g = Vec::with_capacity(GATE);
    let mut d = Vec::with_capacity(DOWN);
    for (channels, q4) in [
        (ids(true, true), false),
        (dual.clone(), false),
        (dual, true),
        (ids(false, false), true),
    ] {
        let part = Part::build(gate, down, channels, q4);
        g.extend(part.gate);
        d.extend(part.down);
    }
    assert_eq!((g.len(), d.len()), (GATE, DOWN));
    [g, d, head]
}

#[test]
#[ignore = "offline conversion requires local BF16, Q8 and calibration trace"]
fn pack_all() {
    use engine::{sparse, weights};
    use std::{io::Write, time::Instant};
    let started = Instant::now();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let base = root.join("models/qwen4-parts");
    let cache = root.join("output/qwen4-q8-v1");
    let index = weights::index(&base, false);
    let dest = std::path::PathBuf::from(std::env::var_os("AIOS_PACK_GUIDED").unwrap());
    fs::create_dir(&dest).unwrap();
    let train = sparse::replay(&base, &cache, &index, "AIOS_CHANNEL_CAL", 8);
    let mut manifest = fs::File::create_new(dest.join("hashes.tsv")).unwrap();
    for l in 0..40 {
        let xs: Vec<_> = train
            .iter()
            .filter(|s| s.0 == l)
            .map(|s| s.2.as_slice())
            .collect();
        assert_eq!(xs.len(), 32);
        let basis = Basis::fit(&xs);
        let zs = xs.iter().map(|x| basis.project(x)).collect::<Vec<_>>();
        let names = ["gate", "down", "guide"].map(|kind| format!("{l}.{kind}"));
        let mut files = names
            .each_ref()
            .map(|name| fs::File::create_new(dest.join(name)).unwrap());
        let mut hashes = [Sha256::new(), Sha256::new(), Sha256::new()];
        files[2].write_all(&basis.projection).unwrap();
        hashes[2].update(&basis.projection);
        for start in (0..256).step_by(8) {
            let (base, index, basis, zs) = (&base, &index, &basis, &zs);
            std::thread::scope(|scope| {
                let works: Vec<_> = (start..start + 8)
                    .map(|id| {
                        scope.spawn(move || {
                            let gate = sparse::raw(base, index, l, id, "gate_up");
                            let down = sparse::raw(base, index, l, id, "down");
                            prepare(&gate, &down, basis, zs)
                        })
                    })
                    .collect();
                for job in works {
                    for (i, data) in job.join().unwrap().into_iter().enumerate() {
                        hashes[i].update(&data);
                        files[i].write_all(&data).unwrap();
                    }
                }
            });
        }
        for (name, h) in names.into_iter().zip(hashes) {
            writeln!(manifest, "{:x}\t{name}", h.finalize()).unwrap();
        }
        println!(
            "packed_layer={l} elapsed_s={:.2}",
            started.elapsed().as_secs_f64()
        );
    }
    drop(manifest);
    fs::write(dest.join("complete"), signature(&base, &cache)).unwrap();
}

use std::{
    os::windows::fs::OpenOptionsExt,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
#[derive(Default)]
pub(crate) struct Counts([AtomicUsize; 2]);
impl Counts {
    pub(crate) fn take(&self) -> [usize; 2] {
        self.0.each_ref().map(|n| n.swap(0, Ordering::Relaxed))
    }
}
pub(crate) struct Layer {
    data: Vec<u8>,
    dynamic: bool,
    counts: Arc<Counts>,
}
pub(crate) fn install(
    w: &mut engine::weights::Weights,
    root: &Path,
    cache: &Path,
    dir: &Path,
    dynamic: bool,
) -> Arc<Counts> {
    assert_eq!(
        fs::read_to_string(dir.join("complete")).unwrap(),
        signature(root, cache),
        "wrong guided model or version"
    );
    assert_eq!(w.experts.len(), 40);
    let counts = Arc::new(Counts::default());
    let flags = if std::env::var_os("AIOS_Q4_BUFFERED").is_some() {
        0
    } else {
        0x20000000
    };
    for (l, lanes) in w.experts.iter_mut().enumerate() {
        let data = fs::read(dir.join(format!("{l}.guide"))).unwrap();
        assert_eq!(data.len(), PROJECTION + 256 * RECORD);
        let layer = Arc::new(Layer {
            data,
            dynamic,
            counts: counts.clone(),
        });
        for files in lanes {
            files.guided = Some(layer.clone());
            files.files = [("gate", GATE), ("down", DOWN)].map(|(kind, size)| {
                let file = fs::File::options()
                    .read(true)
                    .custom_flags(flags)
                    .open(dir.join(format!("{l}.{kind}")))
                    .unwrap();
                assert_eq!(file.metadata().unwrap().len(), (256 * size) as u64);
                Arc::new(file)
            });
        }
    }
    counts
}
impl Layer {
    fn high(&self, id: usize, x: &[f32]) -> bool {
        if !self.dynamic {
            return true;
        }
        let start = PROJECTION + id * RECORD;
        let (head, threshold) = self.data[start..start + RECORD].split_at(HEAD);
        let z = q8::rows(&self.data[..PROJECTION], x);
        risk(head, &z) >= f32::from_le_bytes(threshold.try_into().unwrap())
    }
    pub(crate) fn run(
        &self,
        id: usize,
        g: &[u8],
        d: &[u8],
        x: &[f32],
        mut pool: Option<&mut engine::Pool>,
    ) -> Vec<f32> {
        let high = self.high(id, x);
        self.counts.0[usize::from(high)].fetch_add(1, Ordering::Relaxed);
        let a = bytes(MAIN, 34);
        let b = a + bytes(SWITCH, 34);
        let c = b + bytes(SWITCH, 18);
        let variable = if high { (a, b, false) } else { (b, c, true) };
        let mut output = vec![0.; DIM];
        for (start, end, q4) in [(0, a, false), variable, (c, DOWN, true)] {
            let mut project = |w: &[u8], v: &[f32]| {
                if q4 {
                    rows4(w, v)
                } else if let Some(p) = pool.as_deref_mut() {
                    q8::mv(p, w, v)
                } else {
                    q8::rows(w, v)
                }
            };
            let mut pair = project(&g[2 * start..2 * end], x);
            let n = pair.len() / 2;
            for i in 0..n {
                pair[i] = silu(pair[i]) * pair[n + i];
            }
            let y = project(&d[start..end], &pair[..n]);
            for (o, v) in output.iter_mut().zip(y) {
                *o += v;
            }
        }
        output
    }
}

// Exercise the packed format against independent Part projections with
// deterministic channel IDs. The one-hot calibration direction sees zeros,
// so the score tie-breaker assigns IDs in increasing order.
#[test]
fn routed_formats_match_both_precision_choices() {
    if !(is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c"))
    {
        return;
    }
    let make = |size: usize, cols: usize| {
        (0..size)
            .flat_map(|i| {
                let f = if i % cols == 0 {
                    0.
                } else {
                    ((i * 7 % 29) as f32 - 14.) / 64.
                };
                ((f.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect::<Vec<_>>()
    };
    let gate = make(2 * DIM * WIDTH, DIM);
    let down = make(DIM * WIDTH, WIDTH);
    let mut calibration = vec![0.; DIM];
    calibration[0] = 1.;
    let basis = Basis::fit(&[&calibration]);
    let [g, d, head] = prepare(&gate, &down, &basis, &[basis.project(&calibration)]);
    let x: Vec<f32> = (0..DIM).map(|i| (i as f32 * 0.031).cos()).collect();
    let mut layer = Layer {
        data: [basis.projection, head].concat(),
        dynamic: true,
        counts: Arc::default(),
    };
    let mut pool = engine::Pool::new(2).unwrap();
    for high in [false, true] {
        let threshold = if high { 0f32 } else { f32::MAX };
        layer.data[PROJECTION + HEAD..].copy_from_slice(&threshold.to_le_bytes());
        let mut reference = vec![0f32; DIM];
        for (range, low) in [
            (0..MAIN, false),
            (MAIN..MAIN + SWITCH, !high),
            (MAIN + SWITCH..WIDTH, true),
        ] {
            let part = Part::build(&gate, &down, range.collect(), low);
            for (r, y) in reference.iter_mut().zip(part.run(&x, None)) {
                *r += y;
            }
        }
        assert_eq!(layer.run(0, &g, &d, &x, None), reference);
        assert_eq!(layer.run(0, &g, &d, &x, Some(&mut pool)), reference);
    }
    assert_eq!(layer.counts.take(), [2, 2]);
    assert_eq!(layer.counts.take(), [0, 0]);
}
