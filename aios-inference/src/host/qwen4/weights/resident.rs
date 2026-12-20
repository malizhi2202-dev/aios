//! Opt-in Windows x64 weight prefetch and physical page sampling.
use super::{MmapView, Path, Weights};
use std::{mem::size_of_val, time::Instant};

const PAGE: usize = 4096;

impl Weights {
    fn ranges(&self, mut visit: impl FnMut(usize, usize)) {
        fn add<T>(slice: &[T], f: &mut impl FnMut(usize, usize)) {
            if !slice.is_empty() {
                f(slice.as_ptr() as usize, size_of_val(slice));
            }
        }
        for layer in &self.experts {
            for map in layer[0].mmap.as_ref().expect("requires AIOS_Q4_MMAP=1") {
                add(map.as_slice(), &mut visit);
            }
        }
        for v in self.matrices.values() {
            add(v, &mut visit);
        }
        for v in self.vectors.values() {
            add(v, &mut visit);
        }
        for v in self.integers.values() {
            add(v, &mut visit);
        }
        if let Some(map) = &self.hot_embed {
            add(map.as_slice(), &mut visit);
        }
        for (map, (_, offset, rows)) in self.hot_tables.iter().zip(&self.tables) {
            let start = *offset as usize;
            add(&map.as_slice()[start..start + rows * 256], &mut visit);
        }
    }

    pub(crate) fn mapped_experts(&self) -> bool {
        !self.experts.is_empty() && self.experts.iter().all(|layer| layer[0].mmap.is_some())
    }

    pub(crate) fn warm_core(&mut self, policy: &mut crate::host::AutoPreload) {
        if self.hot_embed.is_none() {
            self.hot_embed = Some(MmapView::map_file(
                self.embed.try_clone().unwrap(),
                Path::new("embed_tokens"),
            ));
        }
        let mut spans = Vec::new();
        for layer in &self.experts {
            for map in layer[0].mmap.as_ref().unwrap() {
                spans.push(map.as_slice());
            }
        }
        spans.push(self.hot_embed.as_ref().unwrap().as_slice());
        policy.advance(&spans);
    }

    pub(crate) fn preload(&mut self, mode: &str) {
        assert!(matches!(mode, "q4" | "full"), "AIOS_Q4_PRELOAD=q4 or full");
        let start = Instant::now();
        let mem = crate::host::working_set::memory_status()
            .expect("manual preload requires memory status");
        self.hot_embed = Some(MmapView::map_file(
            self.embed.try_clone().unwrap(),
            Path::new("embed_tokens"),
        ));
        let mut core = 0u64;
        self.ranges(|_, n| core += n as u64);
        let table: u64 = self.tables.iter().map(|(_, _, n)| *n as u64 * 256).sum();
        println!(
            "preload={mode} pid={} core_bytes={core} table_bytes={table} physical={} available={}",
            std::process::id(),
            mem.total,
            mem.available
        );
        if mode == "full" {
            assert!(
                core + table <= mem.total && table <= mem.available,
                "full weights exceed physical memory budget, use AIOS_Q4_PRELOAD=q4"
            );
            for (file, _, _) in &self.tables {
                self.hot_tables.push(MmapView::map_file(
                    file.try_clone().unwrap(),
                    Path::new("ngram"),
                ));
            }
        }
        // Touch only read-only file views. Heap matrices were populated by the loader.
        let touch = |bytes: &[u8]| {
            for b in bytes.iter().step_by(PAGE) {
                std::hint::black_box(*b);
            }
            std::hint::black_box(bytes.last().copied());
        };
        for layer in &self.experts {
            for map in layer[0].mmap.as_ref().unwrap() {
                touch(map.as_slice());
            }
        }
        touch(self.hot_embed.as_ref().unwrap().as_slice());
        for (map, (_, offset, rows)) in self.hot_tables.iter().zip(&self.tables) {
            let start = *offset as usize;
            touch(&map.as_slice()[start..start + rows * 256]);
        }
        println!("preload_ms={:.3}", start.elapsed().as_secs_f64() * 1000.);
        let (valid, pages) = self.report_pages(0);
        if mode == "full" {
            assert_eq!(valid, pages, "incomplete physical residency");
        }
    }

    pub(crate) fn report_pages(&self, waves: usize) -> (usize, usize) {
        let mut spans = Vec::new();
        self.ranges(|base, len| spans.push((base, len)));
        let (valid, total) = crate::host::working_set::sample(&spans);
        println!(
            "resident_pid={} after_waves={waves} valid_pages={valid} pages={total}",
            std::process::id()
        );
        (valid, total)
    }
}
