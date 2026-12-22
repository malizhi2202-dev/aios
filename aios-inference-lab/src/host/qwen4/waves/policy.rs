//! Wave-level decisions only. Do not resize a live pool or change process
//! environment while any reader, draft or GPU worker can be active.
use super::Decoder;
use crate::host::Pool;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Auto,
    Latency,
    Throughput,
}

impl Mode {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(Self::Auto),
            "latency" => Some(Self::Latency),
            "throughput" => Some(Self::Throughput),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cold {
    Off,
    Decode,
    All,
}

#[derive(Clone, Copy)]
pub(super) struct Request {
    pub width: usize,
    mode: Mode,
    wide_at: usize,
}

impl Request {
    // The front-end sends a control line separately from tokenized data.
    pub fn parse(line: &str, max: usize) -> Option<Self> {
        let mut parts = line.split_whitespace();
        if parts.next()? != "@batch" {
            return None;
        }
        let width = parts.next()?.parse().ok()?;
        let mode = Mode::parse(parts.next()?)?;
        let wide_at = parts.next()?.parse().ok()?;
        (parts.next().is_none() && (1..=max).contains(&width) && (2..=8).contains(&wide_at))
            .then_some(Self {
                width,
                mode,
                wide_at,
            })
    }
}

#[derive(Clone, Copy)]
struct Config {
    threads: Option<usize>,
    cold: Option<Cold>,
}

impl Config {
    fn resolve(self, req: Request) -> (usize, Cold) {
        let wide = match req.mode {
            Mode::Latency => false,
            Mode::Throughput => true,
            Mode::Auto => req.width >= req.wide_at,
        };
        (
            self.threads.unwrap_or(if wide { 12 } else { 10 }),
            self.cold
                .unwrap_or(if wide { Cold::Decode } else { Cold::Off }),
        )
    }
}

pub(super) struct Policy {
    config: Config,
    pub default: Request,
    pub framed: bool,
    spare: Option<Pool>,
    original: usize,
}

impl Policy {
    pub fn new(d: &Decoder, width: usize, joint: bool) -> Option<Self> {
        let framed = super::enabled("AIOS_LAB_Q8_FRAMES");
        let eligible = joint
            && std::env::var_os("AIOS_LAB_HOT_PROFILE").is_some()
            && d.w.iq3.iter().all(Option::is_none)
            && crate::host::q8::weight_format() == crate::host::q8::WeightFormat::Q8;
        assert!(
            !framed || eligible,
            "framed scheduling requires full Q8 joint DX12 hot mode"
        );
        if !eligible {
            return None;
        }
        let mode = std::env::var("AIOS_LAB_Q8_POLICY").unwrap_or_else(|_| "auto".into());
        let mode = Mode::parse(&mode).expect("Q8 policy: auto, latency or throughput");
        let wide_at =
            std::env::var("AIOS_LAB_WIDE_AT").map_or(8, |s| s.parse().expect("wide threshold"));
        assert!((2..=8).contains(&wide_at));
        let cold = match std::env::var("AIOS_LAB_COLD_FUSE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("auto") => None,
            Ok("0") => Some(Cold::Off),
            Ok("decode") => Some(Cold::Decode),
            Ok("1") => Some(Cold::All),
            _ => panic!("AIOS_LAB_COLD_FUSE expects auto, 0, decode or 1"),
        };
        let original = d.pool.threads();
        let threads = std::env::var_os("AIOS_Q4_THREADS").map(|_| original);
        Some(Self {
            config: Config { threads, cold },
            default: Request {
                width,
                mode,
                wide_at,
            },
            framed,
            spare: None,
            original,
        })
    }
    pub fn apply(&mut self, d: &mut Decoder, mut request: Request, lanes: usize, wave: usize) {
        request.width = lanes;
        let (threads, cold) = self.config.resolve(request);
        if threads != d.pool.threads() {
            let other = self
                .spare
                .get_or_insert_with(|| Pool::new(threads).expect("alternate Q8 worker pool"));
            assert_eq!(other.threads(), threads);
            std::mem::swap(&mut d.pool, other);
        }
        d.readers
            .cold
            .configure(cold != Cold::Off, cold == Cold::Decode);
        println!(
            "schedule={wave} lanes={lanes} policy={:?} wide_at={} threads={threads} cold={cold:?} pinned_threads={} pinned_cold={}",
            request.mode,
            request.wide_at,
            self.config.threads.is_some(),
            self.config.cold.is_some()
        );
    }
    pub fn restore(self, d: &mut Decoder) {
        // Pool::drop restores the caller's affinity in reverse creation order.
        if let Some(mut spare) = self.spare {
            if d.pool.threads() != self.original {
                std::mem::swap(&mut d.pool, &mut spare);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn auto_returns_to_latency_after_wide() {
        let config = Config {
            threads: None,
            cold: None,
        };
        for n in [1, 2, 4, 7, 8, 1] {
            let req = Request {
                width: n,
                mode: Mode::Auto,
                wide_at: 8,
            };
            assert_eq!(
                config.resolve(req),
                if n == 8 {
                    (12, Cold::Decode)
                } else {
                    (10, Cold::Off)
                }
            );
        }
    }
    #[test]
    fn manual_values_win_independently() {
        let one = Request::parse("@batch 1 throughput 8", 8).unwrap();
        let eight = Request::parse("@batch 8 latency 8", 8).unwrap();
        let normal = Config {
            threads: None,
            cold: None,
        };
        assert_eq!(normal.resolve(one), (12, Cold::Decode));
        assert_eq!(normal.resolve(eight), (10, Cold::Off));
        assert_eq!(
            Config {
                threads: Some(6),
                ..normal
            }
            .resolve(one),
            (6, Cold::Decode)
        );
        assert_eq!(
            Config {
                cold: Some(Cold::All),
                ..normal
            }
            .resolve(eight),
            (10, Cold::All)
        );
        assert_eq!(
            Config {
                cold: Some(Cold::Off),
                ..normal
            }
            .resolve(one),
            (12, Cold::Off)
        );
        assert_eq!(
            normal.resolve(Request::parse("@batch 4 auto 4", 8).unwrap()),
            (12, Cold::Decode)
        );
    }
    #[test]
    fn bad_control_lines_are_rejected() {
        for s in [
            "@batch 0 auto 8",
            "@batch 9 auto 8",
            "@batch 1 auto 1",
            "@batch 1 x 8",
            "@batch 2 auto 8 extra",
            "1 8 4 9",
            "@batch 8 auto",
        ] {
            assert!(Request::parse(s, 8).is_none());
        }
    }
}
