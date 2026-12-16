//! Numerical check using the original GGUF DP4A kernel as a separate reference.
//! The only shared inputs are the pinned file and identical per-token activations.
use super::*;

// Independent CPU oracle. For the finite test range, quantize binary16
// and bfloat16 by their spacing within each power-of-two interval.
fn rounded_groups(data: &[f32], format: Precision) -> Vec<f32> {
    use Precision::*;
    let mut out = data.to_vec();
    let (limit, levels, integer) = match format {
        Fp32 => return out,
        Fp16 | Bf16 => {
            let (bits, min) = if format == Fp16 { (10, -14) } else { (7, -126) };
            for v in &mut out {
                let e = ((*v).abs().to_bits() >> 23) as i32 - 127;
                let unit = 2f32.powi(e.max(min) - bits);
                *v = (*v / unit).round_ties_even() * unit;
            }
            return out;
        }
        Int8 => (127., vec![], true),
        Int4 => (7., vec![], true),
        Fp4 => (6., vec![0., 0.5, 1., 1.5, 2., 3., 4., 6.], false),
        Fp8 => (
            448.,
            (0..127)
                .map(|i| {
                    if i < 8 {
                        i as f32 / 512.
                    } else {
                        (8 + i % 8) as f32 * 2f32.powi(i / 8 - 10)
                    }
                })
                .collect(),
            false,
        ),
        Fp2 | Int2 | Int16 | Int32 => unreachable!("CUDA legacy test covers 0..=6"),
    };
    for group in out.chunks_exact_mut(32) {
        let step = group.iter().map(|x| x.abs()).fold(0., f32::max) / limit;
        if step == 0. {
            continue;
        }
        for v in group {
            let x = v.abs() / step;
            let q = if integer {
                x.round_ties_even()
            } else {
                let mut i = 0;
                for (j, &l) in levels.iter().enumerate().skip(1) {
                    let d = (l - x).abs();
                    let prev = (levels[i] - x).abs();
                    if d < prev || (d == prev && j % 2 == 0) {
                        i = j;
                    }
                }
                levels[i]
            };
            *v = (q * step).copysign(*v);
        }
    }
    out
}

#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn mixed_projections_match_cpu() -> Result<(), String> {
    use Precision::*;
    let path = std::env::var_os("AIOS_QWEN_FILE").unwrap();
    let (model, _) = crate::host::Model::open(std::path::Path::new(&path)).unwrap();
    let mut d = Device::new(4096 * M, 4 * M)?;
    let mut res = Resident::new(&mut d, model.bytes(), true, true, 1024)?;
    let t = res.tensor.as_mut().unwrap();
    t.fp8 = Tensor::load_fp8(&mut d)?;
    println!("native_fp8={}", t.fp8.is_some());
    let formats = [Fp32, Fp16, Bf16, Fp8, Int8, Fp4, Int4];
    const C: usize = 256;
    const R: usize = 16;
    const B: usize = 9;
    let mut seed = 775u32;
    let mut sample = |size: usize| {
        (0..size)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if i < 32 {
                    0.
                } else {
                    ((seed >> 24) as f32 - 128.) / 128.
                }
            })
            .collect::<Vec<_>>()
    };
    let w = sample(C * R);
    let x = sample(C * B);
    let ptr = d.scratch;
    t.matrices.insert((0, C as u64, R as u64, 12), ptr);
    let mut worst = 0f32;
    for wf in formats {
        let weights = rounded_groups(&w, wf);
        check!((d.driver.cuMemcpyHtoD_v2)(
            d.x,
            w.as_ptr().cast(),
            w.len() * 4
        ));
        d.launch(t.convert, R, 256, &mut [d.x, ptr, 0, wf as u64])?;
        check!((d.driver.cuMemcpyHtoD_v2)(
            d.x,
            x.as_ptr().cast(),
            x.len() * 4
        ));
        for af in formats {
            let activations = rounded_groups(&x, af);
            t.convert_input(&d, d.x, 0, C, B, af)?;
            t.project_as(&d, [0, d.y, C as u64, R as u64, 12], B, Some((wf, af)))?;
            let mut y = [0f32; B * R];
            check!((d.driver.cuMemcpyDtoH_v2)(
                y.as_mut_ptr().cast(),
                d.y,
                y.len() * 4
            ));
            for (n, &got) in y.iter().enumerate() {
                let expected = weights[n % R * C..][..C]
                    .iter()
                    .zip(&activations[n / R * C..][..C])
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum::<f64>() as f32;
                let err = (got - expected).abs();
                assert!(
                    err < 0.0001,
                    "{wf:?}/{af:?} n={n} got={got} expected={expected}"
                );
                worst = worst.max(err);
            }
        }
    }
    println!("projection pairs=49 values={} max_abs={worst}", 49 * R * B);
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn mixed_kv_matches_cpu_across_noncontiguous_slots() -> Result<(), String> {
    use Precision::*;
    let path = std::env::var_os("AIOS_QWEN_FILE").unwrap();
    let (model, _) = crate::host::Model::open(std::path::Path::new(&path)).unwrap();
    let mut d = Device::new(4096 * M, 4 * M)?;
    let res = Resident::new(&mut d, model.bytes(), true, true, 1024)?;
    let t = res.tensor.as_ref().unwrap();
    let get = |name: &std::ffi::CStr| -> Result<Handle, String> {
        let mut f = std::ptr::null_mut();
        check!((d.driver.cuModuleGetFunction)(
            &mut f,
            d.extra,
            name.as_ptr()
        ));
        Ok(f)
    };
    let slots = [11usize, 3, 14];
    let mut meta = [0u32; 3 * 129];
    for (i, row) in meta.chunks_mut(129).enumerate() {
        row[0] = i as u32;
        for (j, slot) in slots.iter().enumerate() {
            row[j + 1] = *slot as u32
        }
    }
    let [q, k, v, scale, rot, m, raw, packed] =
        [0, 1, 2, 3, 4, 5, 6, 7].map(|i| t.workspace + (i * M) as u64);
    let upload = |dst, src: &[f32]| -> Result<(), String> {
        check!((d.driver.cuMemcpyHtoD_v2)(
            dst,
            src.as_ptr().cast(),
            src.len() * 4
        ));
        Ok(())
    };
    let read = |src, len| -> Result<Vec<f32>, String> {
        let mut data = vec![0f32; len];
        check!((d.driver.cuMemcpyDtoH_v2)(
            data.as_mut_ptr().cast(),
            src,
            len * 4
        ));
        Ok(data)
    };
    let mut seed = 97u32;
    let mut values = |n: usize| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32) / 2147483648.
            })
            .collect::<Vec<_>>()
    };
    let query = values(3 * 4096);
    upload(k, &values(3 * 1024))?;
    upload(v, &values(3 * 1024))?;
    upload(scale, &[1.; 128])?;
    upload(rot, &[0.6, 0.8].repeat(3 * 64))?;
    check!((d.driver.cuMemcpyHtoD_v2)(
        m,
        meta.as_ptr().cast(),
        meta.len() * 4
    ));
    let rotate = |op, dst, kv: KvStorage| -> Result<(), String> {
        upload(q, &query)?;
        d.launch(
            op,
            3 * 40,
            128,
            &mut [q, k, v, scale, scale, dst, m, rot, kv.codes()],
        )
    };
    rotate(res.rotate, raw, KvStorage::Fp32)?;
    let base = read(raw, 15 * 2048)?;
    let formats = [Fp32, Fp16, Bf16, Fp8, Int8, Fp4, Int4];
    let mut worst = 0f32;
    for (i, key) in formats.into_iter().enumerate() {
        for (j, value) in formats.into_iter().enumerate() {
            let kv = KvStorage { key, value };
            let (writer, reader) = match kv {
                KvStorage::Fp32 => (res.rotate, res.grouped),
                KvStorage::Fp16 => (get(c"rotate_half")?, get(c"attend_half")?),
                KvStorage::Int8 => (get(c"rotate_int8")?, get(c"attend_int8")?),
                _ => (get(c"rotate_mixed")?, get(c"attend_mixed")?),
            };
            rotate(writer, packed, kv)?;
            for slot in slots {
                for (part, f) in [key, value].into_iter().enumerate() {
                    let offset = slot * 2048 + part * 1024;
                    let cpu = rounded_groups(&base[offset..][..1024], f);
                    upload(raw + (offset * 4) as u64, &cpu)?;
                }
            }
            d.launch(res.grouped, 24, 128, &mut [q, raw, m, d.y])?;
            d.launch(reader, 24, 128, &mut [q, packed, m, d.x, kv.codes()])?;
            for (gold, actual) in read(d.y, 3 * 4096)?.into_iter().zip(read(d.x, 3 * 4096)?) {
                let err = (gold - actual).abs();
                assert!(err < 0.00001, "{kv:?}: {gold} vs {actual}");
                worst = worst.max(err);
            }
            let a = formats[(i + j) % 7];
            let dst = t.workspace + PACKED_OFFSET as u64;
            let bytes = 3 * 128 * a.group_bytes();
            t.convert_input(&d, d.x, 0, 4096, 3, a)?;
            let snapshot = || -> Result<Vec<u8>, String> {
                let mut data = vec![0u8; bytes];
                check!((d.driver.cuMemcpyDtoH_v2)(
                    data.as_mut_ptr().cast(),
                    dst,
                    bytes
                ));
                Ok(data)
            };
            let expected = snapshot()?;
            d.launch(
                t.converted_attention,
                24,
                128,
                &mut [q, packed, m, dst, 3, kv.codes(), a as u64],
            )?;
            assert!(snapshot()? == expected, "fused {kv:?} to {a:?}");
        }
    }
    println!("kv pairs=49 values={} max_abs={worst}", 49 * 3 * 4096);
    Ok(())
}

// Cover every combination of the two 6-bit coefficients in each half
// of a row pair. The source is a standard GGUF Q4_K byte stream.
#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn packed_q4_preserves_all_scale_codes() -> Result<(), String> {
    let path = std::env::var_os("AIOS_QWEN_FILE").unwrap();
    let (model, _) = crate::host::Model::open(std::path::Path::new(&path)).unwrap();
    let mut d = Device::new(4096 * M, 4 * M)?;
    let r = Resident::new(&mut d, model.bytes(), true, true, 1024)?;
    let t = r.tensor.as_ref().unwrap();
    let source: u64 = t
        .matrices
        .keys()
        .map(|&(_, c, rows, ty)| c / 256 * rows * if ty == 12 { 144 } else { 210 })
        .sum();
    assert_eq!(
        t.layer_bytes + t.head_bytes,
        source,
        "packed matrices expanded"
    );
    let mut pack = std::ptr::null_mut();
    check!((d.driver.cuModuleGetFunction)(
        &mut pack,
        d.extra,
        c"tile_weights".as_ptr()
    ));
    const ROWS: usize = 64 * 16;
    let code = |row: usize, g: usize| {
        let i = (row / 16 * 8 + row % 8) * 8 + g;
        if row % 16 < 8 {
            i
        } else {
            (i * 1619 + 119) & 4095
        }
    };
    let mut data = vec![0u8; ROWS * 144];
    for (row, block) in data.chunks_exact_mut(144).enumerate() {
        for g in 0..4 {
            let x = code(row, g);
            let y = code(row, g + 4);
            block[4 + g] = ((x & 63) | ((y >> 4 & 3) << 6)) as u8;
            block[8 + g] = ((x >> 6) | ((y >> 10) << 6)) as u8;
            block[12 + g] = ((y & 15) | ((y >> 6 & 15) << 4)) as u8;
        }
    }
    check!((d.driver.cuMemcpyHtoD_v2)(
        d.x,
        data.as_ptr().cast(),
        data.len()
    ));
    d.launch(pack, ROWS / 8, 256, &mut [d.x, d.y, 256, ROWS as u64, 0])?;
    check!((d.driver.cuMemcpyDtoH_v2)(
        data.as_mut_ptr().cast(),
        d.y,
        data.len()
    ));
    for (tile, bytes) in data.chunks_exact(16 * 144).enumerate() {
        for i in 0..64 {
            let off = 2112 + 2 * i;
            let pair = u16::from_le_bytes([bytes[off], bytes[off + 1]]) as usize
                | ((bytes[2240 + i] as usize) << 16);
            let row = 16 * tile + i % 8;
            assert_eq!(pair, code(row, i / 8) | (code(row + 8, i / 8) << 12));
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn compare_tensor_tiles_to_gguf_rows() -> Result<(), String> {
    let path = std::env::var_os("AIOS_QWEN_FILE").expect("verified GGUF path");
    let (model, _) = crate::host::Model::open(std::path::Path::new(&path)).unwrap();
    let mut d = Device::new(6144 * M, 4 * M)?;
    let mut resident = Resident::new(
        &mut d,
        model.bytes(),
        true,
        true,
        crate::MAX_CONCURRENT * crate::shared::CTX,
    )?;
    let tensor = resident.tensor.take().unwrap();
    let base = d.cache(model.bytes())?;
    let input = tensor.workspace + HIDDEN_OFFSET as u64;
    let mut count = 0;
    let mut worst = 0.0f64;
    let mut random = 84137u32;
    let (_, start, _, gate, down) = layers().next().unwrap();
    for (offset, c, r, ty) in [
        (start, 2560, 1024, 12),
        (start + 13282304, 2560, 1024, 14),
        (start + gate, 2560, 9728, 12),
        (start + down, 9728, 2560, 14),
        (EMB, 2560, 151648, 14),
    ] {
        for b in [
            2usize, 7, 8, 9, 15, 16, 24, 31, 32, 33, 47, 48, 49, 63, 64, 65, 79, 80, 81, 95, 96,
            97, 127, 128, 129, 155, 160, 161, 192,
        ] {
            if b * c * 4 > 2 * M || b * r * 4 > 8 * M {
                continue;
            }
            let weights = resident.weights + offset as u64;
            let x: Vec<f32> = (0..b * c)
                .map(|i| {
                    random = random.wrapping_mul(1664525).wrapping_add(1013904223);
                    if i < c {
                        0.
                    } else {
                        (random as i32 as f32) / 2147483648.
                    }
                })
                .collect();
            let mut a = vec![0f32; r * b];
            let mut reference = vec![0f32; r * b];
            check!((d.driver.cuMemcpyHtoD_v2)(
                input,
                x.as_ptr().cast(),
                x.len() * 4
            ));
            tensor.mat(&d, weights, input, d.y, c as u64, r as u64, ty, b)?;
            check!((d.driver.cuMemcpyDtoH_v2)(
                a.as_mut_ptr().cast(),
                d.y,
                a.len() * 4
            ));
            for j in (0..b).step_by(8) {
                let n = (b - j).min(8);
                resident.mat(
                    &d,
                    base + weights,
                    input + (j * c * 4) as u64,
                    d.y,
                    c as u64,
                    r as u64,
                    ty,
                    n,
                )?;
                check!((d.driver.cuMemcpyDtoH_v2)(
                    reference[j * r..].as_mut_ptr().cast(),
                    d.y,
                    n * r * 4
                ));
            }
            let mut diff = 0f64;
            let mut norm = 0f64;
            for (v, w) in a.iter().zip(reference.iter()) {
                diff += (*v as f64 - *w as f64).powi(2);
                norm += (*w as f64).powi(2);
                assert!(
                    (v - w).abs() < 0.0001 * (1. + w.abs()),
                    "batch={b} shape={r}x{c} type={ty} {v} vs {w}"
                );
            }
            let rel = (diff / norm).sqrt();
            assert!(rel < 0.00001);
            worst = worst.max(rel);
            count += a.len();
        }
    }
    println!("checked {count} entries; worst relative L2 {worst:.8}");
    Ok(())
}
// Maxima in different reduction partitions, a masked token, a padded row,
// and a valid end-of-turn token. Check narrow and wide paths independently.
#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn top_preserves_global_ids() -> Result<(), String> {
    let path = std::env::var_os("AIOS_QWEN_FILE").unwrap();
    let (model, _) = crate::host::Model::open(std::path::Path::new(&path)).unwrap();
    let mut d = Device::new(3072 * M, 4 * M)?;
    let r = Resident::new(
        &mut d,
        model.bytes(),
        false,
        true,
        crate::MAX_CONCURRENT * crate::shared::CTX,
    )?;
    let dense = d.alloc(128 * 151648 * 4)?;
    for (stride, batch) in [
        (151646usize, 1usize),
        (151648, 8),
        (151648, 96),
        (151648, 128),
    ] {
        let mut x = vec![-4.0f32; stride * batch];
        let mut expected = Vec::new();
        for (i, row) in x.chunks_mut(stride).enumerate() {
            row[151644] = 1000.;
            row[151646..].fill(2000.);
            let id = match i % 4 {
                0 => {
                    row[151643] = 2.;
                    257
                }
                1 => 151645,
                2 => 0,
                _ => 130000 + i,
            };
            row[id] = 2.;
            expected.push(id as u32);
        }
        let p = dense;
        check!((d.driver.cuMemcpyHtoD_v2)(
            p,
            x.as_ptr().cast(),
            x.len() * 4
        ));
        let mut ids = vec![0u32; batch];
        r.argmax(&d, p, stride as u64, &mut ids)?;
        assert_eq!(ids, expected);
    }
    Ok(())
}
#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn packed_head_matches_host_activation_bits() -> Result<(), String> {
    let path = std::env::var_os("AIOS_QWEN_FILE").unwrap();
    let (model, _) = crate::host::Model::open(std::path::Path::new(&path)).unwrap();
    let mut d = Device::new(3072 * M, 4 * M)?;
    let r = Resident::new(&mut d, model.bytes(), true, false, 1024)?;
    let norm = r.weights + (EMB - 2560 * 4) as u64;
    let mut seed = 12837u32;
    let mut rows = vec![0f32; 8 * 2560];
    let mut activation: crate::Activation = unsafe { std::mem::zeroed() };
    for n in 1..=8 {
        // Include zero input and a non-contiguous ordered selection.
        for v in &mut rows[2560..] {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (seed as i32 as f32) * 1.0e-9;
        }
        let indices: Vec<u32> = (0..n).map(|i| (8 * i / n) as u32).collect();
        check!((d.driver.cuMemcpyHtoD_v2)(d.x, rows.as_ptr().cast(), rows.len() * 4));
        check!((d.driver.cuMemcpyHtoD_v2)(d.y, indices.as_ptr().cast(), n * 4));
        d.launch(r.packed_head, n, 256, &mut [d.x, d.y, norm, d.scratch])?;
        let mut result = vec![0f32; n * 2560];
        check!((d.driver.cuMemcpyDtoH_v2)(
            result.as_mut_ptr().cast(),
            d.scratch,
            result.len() * 4
        ));
        let mut expected = [0f32; 2560];
        for (actual, index) in result.chunks_exact(2560).zip(indices) {
            let mut row = rows[index as usize * 2560..][..2560].to_vec();
            crate::shared::head_activation(model.bytes(), &mut row, &mut activation);
            activation.unpack(&mut expected);
            for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "width {n} row {index} value {i}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn selected_head_matches_cpu() -> Result<(), String> {
    let path = std::env::var_os("AIOS_QWEN_FILE").unwrap();
    let (model, _) = crate::host::Model::open(std::path::Path::new(&path)).unwrap();
    let mut d = Device::new(3072 * M, 4 * M)?;
    let r = Resident::new(
        &mut d,
        model.bytes(),
        false,
        true,
        crate::MAX_CONCURRENT * crate::shared::CTX,
    )?;
    let t = r.tensor.as_ref().unwrap();
    let mut x = vec![0f32; 192 * 2560];
    let mut random = 12837u32;
    for v in &mut x[2560..] {
        random = random.wrapping_mul(1664525).wrapping_add(1013904223);
        *v = (random as i32 as f32) * 1.0e-9;
    }
    let mut act: crate::Activation = unsafe { std::mem::zeroed() };
    let heads: Vec<u32> = (0..95).map(|n| n * 2).chain([191]).collect();
    let mut actual = vec![0f32; heads.len() * 2560];
    let mut expected = actual.clone();
    check!((d.driver.cuMemcpyHtoD_v2)(
        t.workspace,
        x.as_ptr().cast(),
        x.len() * 4
    ));
    check!((d.driver.cuMemcpyHtoD_v2)(
        d.scratch,
        heads.as_ptr().cast(),
        heads.len() * 4
    ));
    t.gather(&d, t.workspace, d.scratch, heads.len())?;
    check!((d.driver.cuMemcpyDtoH_v2)(
        actual.as_mut_ptr().cast(),
        d.x,
        actual.len() * 4
    ));
    for (dst, &i) in expected.chunks_exact_mut(2560).zip(&heads) {
        crate::shared::head_activation(
            model.bytes(),
            &mut x[i as usize * 2560..][..2560],
            &mut act,
        );
        act.unpack(dst);
    }
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "mismatch at {i}: {a} != {b}");
    }
    // Compare all packed bytes, including the padding consumed by a full MMA tile.
    for b in [1, 2, 7, 8, 9, 17, 33, 49, 64, 65, 81, 96] {
        let bytes = t.padded_groups(b) * 80 * 320;
        let snapshot = || -> Result<Vec<u8>, String> {
            let mut packed = vec![0u8; bytes];
            check!((d.driver.cuMemcpyDtoH_v2)(
                packed.as_mut_ptr().cast(),
                t.workspace + PACKED_OFFSET as u64,
                bytes
            ));
            Ok(packed)
        };
        t.prepare(&d, d.x, 2560, b)?;
        let reference = snapshot()?;
        // Poison the destination to expose missing zero fills.
        let dirty = vec![0xa5u8; bytes];
        check!((d.driver.cuMemcpyHtoD_v2)(
            t.workspace + PACKED_OFFSET as u64,
            dirty.as_ptr(),
            bytes
        ));
        t.gather_packed(&d, t.workspace, d.scratch, b)?;
        assert!(reference == snapshot()?, "fused head packing at width {b}");
    }
    println!("bitwise equal head values={}", actual.len());
    Ok(())
}
#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn projection_row_invariance() -> Result<(), String> {
    let path = std::env::var_os("AIOS_QWEN_FILE").unwrap();
    let (model, _) = crate::host::Model::open(std::path::Path::new(&path)).unwrap();
    let mut d = Device::new(3072 * M, 4 * M)?;
    let r = Resident::new(
        &mut d,
        model.bytes(),
        false,
        true,
        crate::MAX_CONCURRENT * crate::shared::CTX,
    )?;
    let t = r.tensor.as_ref().unwrap();
    let (_, start, _, _, _) = layers().next().unwrap();
    let mut random = 604649u32;
    let row: Vec<_> = (0..2560)
        .map(|_| {
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            random as i32 as f32 / 2147483648.
        })
        .collect();
    let mut failures = 0;
    for (w, ty) in [(start, 12), (start + 13282304, 14)] {
        let mut reference = None;
        for b in [
            1usize, 8, 9, 16, 32, 33, 47, 48, 49, 63, 64, 80, 96, 127, 128, 129, 160, 161, 192,
        ] {
            let repeat = row.repeat(b);
            check!((d.driver.cuMemcpyHtoD_v2)(
                d.x,
                repeat.as_ptr().cast(),
                repeat.len() * 4
            ));
            t.mat(&d, w as u64, d.x, d.y, 2560, 1024, ty, b)?;
            let mut output = vec![0f32; 1024 * b];
            check!((d.driver.cuMemcpyDtoH_v2)(
                output.as_mut_ptr().cast(),
                d.y,
                output.len() * 4
            ));
            let first = reference.get_or_insert_with(|| output[..1024].to_vec());
            let diff = output
                .chunks_exact(1024)
                .filter(|a| *a != first.as_slice())
                .count();
            println!("shape={b} ty={ty} nonidentical_rows={diff}");
            failures += diff;
        }
    }
    assert_eq!(failures, 0, "row placement changed the result");
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn grouped_attention_matches_direct_at_page_boundaries() -> Result<(), String> {
    let path = std::env::var_os("AIOS_QWEN_FILE").unwrap();
    let (model, _) = crate::host::Model::open(std::path::Path::new(&path)).unwrap();
    let mut d = Device::new(4096 * M, 4 * M)?;
    let r = Resident::new(&mut d, model.bytes(), true, true, 1024)?;
    let mut rng = 7331u32;
    let mut sample = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        ((rng >> 24) as f32 - 128.) / 128.
    };
    let queries: Vec<_> = (0..128 * 4096).map(|_| sample()).collect();
    let cache: Vec<_> = (0..128 * 128 * 2048).map(|_| sample()).collect();
    let mut meta = vec![0u32; 128 * 129];
    let q = d.x;
    let m = d.scratch;
    let kv = d.alloc(cache.len() * 4)?;
    check!((d.driver.cuMemcpyHtoD_v2)(
        q,
        queries.as_ptr().cast(),
        queries.len() * 4
    ));
    check!((d.driver.cuMemcpyHtoD_v2)(
        kv,
        cache.as_ptr().cast(),
        cache.len() * 4
    ));
    let separate = [
        (1usize, 1usize),
        (7, 8),
        (8, 16),
        (8, 32),
        (8, 64),
        (8, 96),
        (8, 128),
        (15, 13),
        (17, 30),
        (64, 48),
        (65, 48),
        (96, 48),
        (128, 80),
        (128, 128),
        (128, 0),
    ];
    // A real decode plus its speculative rows attend to the same pages,
    // each seeing one more token than the row before it.
    let speculative = [
        (2, 24),
        (4, 56),
        (6, 56),
        (7, 56),
        (8, 16),
        (8, 32),
        (8, 48),
        (8, 64),
        (8, 80),
        (8, 120),
    ];
    for (b, len, shared) in separate
        .into_iter()
        .map(|(b, l)| (b, l, false))
        .chain(speculative.into_iter().map(|(b, l)| (b, l, true)))
    {
        for (i, row) in meta.chunks_exact_mut(129).enumerate() {
            let prompt = if shared { 0 } else { i };
            row[0] = if shared {
                len + i - 1
            } else if len == 0 {
                i
            } else {
                len - 1
            } as u32;
            for (j, phys) in row[1..].iter_mut().enumerate() {
                *phys = (((prompt * 32 + j / 4) * 101 % 4096) * 4 + j % 4) as u32;
            }
        }
        check!((d.driver.cuMemcpyHtoD_v2)(
            m,
            meta.as_ptr().cast(),
            meta.len() * 4
        ));
        let mut expected = None;
        for (op, heads) in [(r.attend, 32), (r.grouped, 8)] {
            let mut result = vec![0u32; b * 4096];
            let launch = || d.launch(op, b * heads, 128, &mut [q, kv, m, d.y]);
            launch()?;
            check!((d.driver.cuStreamSynchronize)(std::ptr::null_mut()));
            let t = std::time::Instant::now();
            for _ in 0..64 {
                launch()?;
            }
            check!((d.driver.cuStreamSynchronize)(std::ptr::null_mut()));
            println!(
                "attention width={b} len={len} shared={shared} blocks={heads} us={:.2}",
                t.elapsed().as_secs_f64() * 1e6 / 64.
            );
            check!((d.driver.cuMemcpyDtoH_v2)(
                result.as_mut_ptr().cast(),
                d.y,
                result.len() * 4
            ));
            let tensor = r.tensor.as_ref().unwrap();
            let bytes = tensor.padded_groups(b) * 128 * 320;
            let read_packed = || -> Result<Vec<u8>, String> {
                let mut packed = vec![0u8; bytes];
                check!((d.driver.cuMemcpyDtoH_v2)(
                    packed.as_mut_ptr().cast(),
                    tensor.workspace + PACKED_OFFSET as u64,
                    bytes
                ));
                Ok(packed)
            };
            tensor.prepare(&d, d.y, 4096, b)?;
            let standalone = read_packed()?;
            let pack = || tensor.attention_input(&d, q, kv, m, b, heads == 8, KvStorage::Fp32);
            pack()?;
            if b <= 8 {
                check!((d.driver.cuStreamSynchronize)(std::ptr::null_mut()));
                let t = std::time::Instant::now();
                for _ in 0..512 {
                    pack()?;
                }
                check!((d.driver.cuStreamSynchronize)(std::ptr::null_mut()));
                println!(
                    "packed width={b} len={len} shared={shared} blocks={heads} us={:.3}",
                    t.elapsed().as_secs_f64() * 1e6 / 512.
                );
            }
            assert!(
                standalone == read_packed()?,
                "packed attention mismatch width={b} len={len} heads={heads}"
            );
            if let Some(row) = expected.as_ref() {
                assert!(row == &result, "FP32 mismatch for width={b},len={len}");
            } else {
                expected = Some(result);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn packed_matrix_throughput() -> Result<(), String> {
    let path = std::env::var_os("AIOS_QWEN_FILE").unwrap();
    let (model, _) = crate::host::Model::open(std::path::Path::new(&path)).unwrap();
    let mut d = Device::new(4096 * M, 4 * M)?;
    let r = Resident::new(&mut d, model.bytes(), true, true, 1024)?;
    let t = r.tensor.as_ref().unwrap();
    let dense = d.alloc(128 * 151648 * 4)?;
    let mut scan = std::ptr::null_mut();
    check!((d.driver.cuModuleGetFunction)(
        &mut scan,
        d.extra,
        c"scan_weights".as_ptr()
    ));
    let mut matrices = t
        .matrices
        .iter()
        .map(|(&(w, c, r, ty), &addr)| {
            let bytes = c / 256 * r * if ty == 14 { 210 } else { 144 };
            (w, c, r, ty, addr, bytes)
        })
        .collect::<Vec<_>>();
    matrices.sort_unstable_by_key(|m| m.0);
    let bytes: u64 = matrices.iter().map(|m| m.5).sum();
    assert_eq!(bytes as usize + 36 * 21504 + 10240, t.bytes);
    assert_eq!(matrices.len(), 253);
    let head = matrices.iter().find(|m| m.0 == EMB as u64).unwrap().5;
    assert_eq!(r.projection_bytes(8, 1), (bytes, bytes));
    for w in [65, 80, 81, 96, 97, 128] {
        assert_eq!(r.projection_bytes(w, w), (bytes, bytes), "width {w}");
    }
    assert_eq!(
        r.projection_bytes(192, 0),
        (bytes - head, 2 * (bytes - head))
    );
    assert_eq!(
        r.projection_bytes(192, 1),
        (bytes, 2 * (bytes - head) + head)
    );
    let seed = vec![0x3cu8; 3 * M];
    check!((d.driver.cuMemcpyHtoD_v2)(
        t.workspace + PACKED_OFFSET as u64,
        seed.as_ptr().cast(),
        seed.len()
    ));
    for width in [0, 1, 8, 64, 80, 96, 128, 192] {
        let sweep = || -> Result<(), String> {
            for &(w, c, r, ty, addr, size) in &matrices {
                if width == 0 {
                    let blocks = size.div_ceil(2048 * 16) as usize;
                    assert!(blocks * 8 * 4 <= d.capacity);
                    d.launch(scan, blocks, 256, &mut [addr, d.scratch, size / 16])?;
                } else {
                    let batch = if r == 151648 { width.min(128) } else { width };
                    t.project(&d, w, dense, c, r, ty, batch)?;
                }
            }
            Ok(())
        };
        let repetitions = if width <= 8 { 12 } else { 3 };
        for trial in 0..=3 {
            check!((d.driver.cuStreamSynchronize)(std::ptr::null_mut()));
            let start = std::time::Instant::now();
            for _ in 0..repetitions {
                sweep()?;
            }
            check!((d.driver.cuStreamSynchronize)(std::ptr::null_mut()));
            let sec = start.elapsed().as_secs_f64() / repetitions as f64;
            println!(
                "matrix_scan width={width} trial={trial} bytes={bytes} ms={:.4} model_gbs={:.3}",
                sec * 1e3,
                bytes as f64 / sec / 1e9
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn check_embedding_and_input_fusions() -> Result<(), String> {
    let path = std::env::var_os("AIOS_QWEN_FILE").unwrap();
    let (model, _) = crate::host::Model::open(std::path::Path::new(&path)).unwrap();
    let mut d = Device::new(4096 * M, 4 * M)?;
    let r = Resident::new(&mut d, model.bytes(), true, true, 1024)?;
    let t = r.tensor.as_ref().unwrap();
    let mut seed = 98731u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut ids: Vec<u32> = (0..192).map(|_| random() % 151646).collect();
    ids[..7].copy_from_slice(&[0, 7, 8, 15, 16, 151643, 151645]);
    let mut cpu = vec![0f32; ids.len() * 2560];
    crate::shared::embed(model.bytes(), &ids, &mut cpu);
    check!((d.driver.cuMemcpyHtoD_v2)(
        d.scratch,
        ids.as_ptr().cast(),
        ids.len() * 4
    ));
    t.embed(&d, d.scratch, t.workspace, ids.len())?;
    let mut gpu = vec![0f32; cpu.len()];
    check!((d.driver.cuMemcpyDtoH_v2)(
        gpu.as_mut_ptr().cast(),
        t.workspace,
        gpu.len() * 4
    ));
    for (i, (a, b)) in cpu.iter().zip(gpu).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "embedding [{i}] {a} vs {b}");
    }
    let g = t.workspace;
    let u = g + UP_OFFSET as u64;
    for b in [1usize, 8, 37, 80, 128, 192] {
        for addr in [g, u] {
            let values: Vec<f32> = (0..b * 9728)
                .map(|_| random() as i32 as f32 / 134217728.)
                .collect();
            check!((d.driver.cuMemcpyHtoD_v2)(
                addr,
                values.as_ptr().cast(),
                values.len() * 4
            ));
        }
        let groups = b.div_ceil(8);
        let bytes = groups.next_multiple_of(t.projection_shape(groups).1) * (9728 / 32) * 320;
        let read_packed = |bytes: usize| -> Result<Vec<u8>, String> {
            let mut result = vec![0u8; bytes];
            check!((d.driver.cuMemcpyDtoH_v2)(
                result.as_mut_ptr().cast(),
                t.workspace + PACKED_OFFSET as u64,
                bytes
            ));
            Ok(result)
        };
        let norm = t.norms + 1024;
        let saved = g + HIDDEN_OFFSET as u64;
        let size = groups.next_multiple_of(t.projection_shape(groups).1) * 80 * 320;
        for carry in [0, u] {
            let mut original = vec![0u32; b * 2560];
            check!((d.driver.cuMemcpyDtoH_v2)(
                original.as_mut_ptr().cast(),
                g,
                original.len() * 4
            ));
            t.norm_input(&d, g, norm, carry, b)?;
            let packed = read_packed(size)?;
            let mut hidden = vec![0u32; original.len()];
            check!((d.driver.cuMemcpyDtoH_v2)(
                hidden.as_mut_ptr().cast(),
                g,
                hidden.len() * 4
            ));
            check!((d.driver.cuMemcpyHtoD_v2)(
                g,
                original.as_ptr().cast(),
                original.len() * 4
            ));
            d.launch(r.rms, b, 256, &mut [g, saved, norm, carry])?;
            t.prepare(&d, saved, 2560, b)?;
            assert!(
                packed == read_packed(size)?,
                "RMS packing mismatch at width {b}"
            );
            check!((d.driver.cuMemcpyDtoH_v2)(
                original.as_mut_ptr().cast(),
                g,
                original.len() * 4
            ));
            assert!(hidden == original, "hidden mismatch at width {b}");
        }
        t.pack_input(&d, g, u, 9728, b)?;
        let fused = read_packed(bytes)?;
        d.launch(r.gate, b * 38, 256, &mut [g, u])?;
        t.prepare(&d, g, 9728, b)?;
        let standalone = read_packed(bytes)?;
        assert!(fused == standalone, "gate mismatch at width {b}");
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn compact_head_matches_dense_logits() -> Result<(), String> {
    let path = std::env::var_os("AIOS_QWEN_FILE").unwrap();
    let (model, _) = crate::host::Model::open(std::path::Path::new(&path)).unwrap();
    let mut d = Device::new(4096 * M, 4 * M)?;
    let r = Resident::new(&mut d, model.bytes(), true, true, 1024)?;
    let t = r.tensor.as_ref().unwrap();
    let dense = d.alloc(128 * 151648 * 4)?;
    let mut random = 1237u32;
    let mut x = vec![0f32; 128 * 2560];
    for v in &mut x[2560..] {
        random = random.wrapping_mul(1664525).wrapping_add(1013904223);
        *v = random as i32 as f32 * 1.0e-9;
    }
    for b in [
        1, 2, 3, 5, 7, 8, 9, 15, 17, 31, 40, 48, 63, 64, 65, 80, 81, 96, 97, 127, 128,
    ] {
        check!((d.driver.cuMemcpyHtoD_v2)(
            d.x,
            x.as_ptr().cast(),
            b * 2560 * 4
        ));
        let mut full = vec![0u32; b];
        t.mat(&d, EMB as u64, d.x, dense, 2560, 151648, 14, b)?;
        r.argmax(&d, dense, 151648, &mut full)?;
        assert_eq!(full[0], 0, "ties select the smallest vocabulary ID");
        let mut compact = vec![0u32; b];
        r.compact_head(&d, t, &mut compact)?;
        assert_eq!(compact, full, "compact output at {b}");
    }
    Ok(())
}
#[test]
fn tensor_workspace_fits_live_ranges() {
    assert!(PACKED_OFFSET + 3 * M + TEMPLATE_BUDGET <= 22 * M);
    assert!(CHAT_PREFIX.len() * KV_TOKEN <= TEMPLATE_BUDGET);
    assert!(192 * 2560 * 4 <= PACKED_OFFSET - HIDDEN_OFFSET);
    assert!(crate::MAX_TENSOR_CONCURRENT * (151648 / 16) * 8 < META_OFFSET);
    assert!(192 * 9728 * 4 <= UP_OFFSET);
    assert!(UP_OFFSET + 192 * 9728 * 4 <= META_OFFSET);
    assert!(24 * (9728 / 32) * 320 <= 3 * M);
}

#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn narrow_qkv_matches_separate_projections() -> Result<(), String> {
    let path = std::env::var_os("AIOS_QWEN_FILE").unwrap();
    let (model, _) = crate::host::Model::open(std::path::Path::new(&path)).unwrap();
    let mut d = Device::new(4096 * M, 4 * M)?;
    let r = Resident::new(&mut d, model.bytes(), true, true, 1024)?;
    let t = r.tensor.as_ref().unwrap();
    let mut random = 7369u32;
    let x: Vec<f32> = (0..8 * 2560)
        .map(|_| {
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            random as i32 as f32 / 2147483648.
        })
        .collect();
    check!((d.driver.cuMemcpyHtoD_v2)(
        d.x,
        x.as_ptr().cast(),
        x.len() * 4
    ));
    let rows = [4096, 1024, 1024];
    let out = [0, 3 * M, 4 * M].map(|off| t.workspace + off as u64);
    let projections = layers()
        .map(|(_, base, six, _, _)| {
            let w = base as u64;
            [
                (w + 7383552, out[0], 4096, 12),
                (w, out[1], 1024, 12),
                (w + 13282304, out[2], 1024, if six { 14 } else { 12 }),
            ]
        })
        .collect::<Vec<_>>();
    let run = |mode: usize, projs: [(u64, u64, u64, u64); 3], b: usize| -> Result<(), String> {
        if mode == 0 {
            for (w, y, n, ty) in projs {
                t.project(&d, w, y, 2560, n, ty, b)?;
            }
            return Ok(());
        }
        t.qkv(&d, projs, b)
    };
    let read = || -> Result<Vec<u32>, String> {
        let mut bits = vec![];
        for (&addr, n) in out.iter().zip(rows) {
            let i = bits.len();
            bits.resize(i + 8 * n, 0u32);
            check!((d.driver.cuMemcpyDtoH_v2)(
                bits[i..].as_mut_ptr().cast(),
                addr,
                8 * n * 4
            ));
        }
        Ok(bits)
    };
    // Reset the whole tile to catch out-of-range writes on partial batches.
    // Include layers with both Q4_K and Q6_K values.
    for ty in [12, 14] {
        let projs = *projections.iter().find(|p| p[2].3 == ty).unwrap();
        for b in 1..=8 {
            t.prepare(&d, d.x, 2560, b)?;
            let mut gold = None;
            for mode in 0..=1 {
                for (&addr, n) in out.iter().zip(rows) {
                    let guard = vec![0xdeadbeefu32; 8 * n];
                    check!((d.driver.cuMemcpyHtoD_v2)(
                        addr,
                        guard.as_ptr().cast(),
                        8 * n * 4
                    ));
                }
                run(mode, projs, b)?;
                let got = read()?;
                assert!(
                    gold.get_or_insert_with(|| got.clone()) == &got,
                    "type {ty} width {b} mode {mode}"
                );
            }
        }
    }
    for trial in 0..=10 {
        for i in 0..=1 {
            let mode = (i + trial) % 2;
            check!((d.driver.cuStreamSynchronize)(std::ptr::null_mut()));
            let start = std::time::Instant::now();
            for _ in 0..16 {
                for &projs in &projections {
                    run(mode, projs, 8)?;
                }
            }
            check!((d.driver.cuStreamSynchronize)(std::ptr::null_mut()));
            println!(
                "qkv trial={trial} mode={mode} us={:.3}",
                start.elapsed().as_secs_f64() * 1e6 / 16.
            );
        }
    }
    Ok(())
}
