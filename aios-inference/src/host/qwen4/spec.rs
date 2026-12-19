//! Draft proposals never commit output. The target verifies up to four at once.
use super::{
    Instant,
    model::{Cache, Decoder, State, Stats, Undo},
};
use crate::host::{adaptive::Budget, guide::Guide};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Fixed,
    Native,
    Plain,
    Joint,
    Packed,
    Shared,
    Chain,
    Combined,
}
impl Mode {
    pub fn available(native: bool, guide: bool, packed: bool, cap: usize) -> Vec<Self> {
        use Mode::*;
        let mut modes = if native {
            vec![Native, Plain]
        } else {
            vec![Plain]
        };
        if guide {
            modes.push(Joint);
        }
        if native && packed {
            modes.push(Packed);
        }
        if native && cap >= 8 {
            modes.push(Shared);
        }
        if native {
            modes.push(Chain);
        }
        if native && guide && packed && cap >= 8 {
            modes.push(Combined);
        }
        modes
    }
}
pub struct Session<'a> {
    pub(super) mtp: State,
    native: bool,
    guide: Option<&'a Guide>,
    pub budget: Option<Budget>,
    undo: Vec<Vec<Undo>>,
    hidden: Vec<f32>,
}
impl<'a> Session<'a> {
    pub fn new(native: bool, guide: Option<&'a Guide>, adaptive: bool, layers: usize) -> Self {
        Self {
            mtp: State::default(),
            native,
            guide,
            budget: adaptive.then(Budget::default),
            undo: (0..layers)
                .map(|_| (0..4).map(|_| Undo::default()).collect())
                .collect(),
            hidden: vec![],
        }
    }
    fn verify<const N: usize>(
        &mut self,
        d: &mut Decoder,
        states: &mut [State],
        cache: &mut Cache,
        ids: &mut Vec<usize>,
        guesses: &[usize],
        stats: &mut Stats,
    ) -> Vec<usize> {
        assert_eq!(N, guesses.len() + 1);
        let base = ids.len();
        ids.extend_from_slice(guesses);
        let inputs: [&[usize]; N] = std::array::from_fn(|j| &ids[..base + j]);
        let (tokens, mut features) = d.forward(states, inputs, true, stats, Some(&mut self.undo));
        ids.truncate(base);
        let matched = guesses
            .iter()
            .zip(tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        stats.attempted = N - 1;
        stats.accepted = matched;
        stats.guide_correct = stats.guide_used * usize::from(matched > 0);
        // Discard all positions following the first mismatch, newest first.
        for j in (matched..N - 1).rev() {
            for (saved, st) in self.undo.iter_mut().zip(states.iter_mut()) {
                saved[j].rollback(st);
            }
        }
        if self.native {
            // Replace speculative draft history with true backbone features.
            for j in 0..matched {
                d.draft(
                    &mut self.mtp,
                    cache,
                    &features[j],
                    tokens[j],
                    false,
                    true,
                    &mut Stats::default(),
                );
            }
        }
        self.hidden = std::mem::take(&mut features[matched]);
        tokens[..=matched].to_vec()
    }
    pub fn step(
        &mut self,
        d: &mut Decoder,
        states: &mut [State],
        cache: &mut Cache,
        ids: &mut Vec<usize>,
        pos: usize,
        n: usize,
        limit: usize,
        stats: &mut Stats,
        mode: Mode,
        extend: bool,
    ) -> Vec<usize> {
        use Mode::*;
        if pos + 1 < n {
            let (_, [x]) = d.forward(states, [&ids[..=pos]], false, stats, None);
            if self.native {
                d.draft(
                    &mut self.mtp,
                    cache,
                    &x,
                    ids[pos + 1],
                    false,
                    true,
                    &mut Stats::default(),
                );
            }
            return vec![0];
        }
        if pos >= n && ids.len() + 1 < n + limit {
            let start = Instant::now();
            let joint = matches!(mode, Joint | Combined);
            let hint = self
                .guide
                .filter(|_| joint || mode == Fixed)
                .and_then(|m| m.predict(&self.hidden, ids[pos]))
                .filter(|p| !matches!(p.id, 248044 | 248046));
            stats.guide_hit = usize::from(hint.is_some());
            let strong = hint.filter(|p| p.similarity >= 0.68 && p.margin >= 0.025);
            // Even a plain step advances shifted KV, so MTP can resume at the next boundary.
            let mtp = if self.native {
                d.draft(
                    &mut self.mtp,
                    cache,
                    &self.hidden,
                    ids[pos],
                    mode != Plain && (joint || strong.is_none()),
                    true,
                    &mut Stats::default(),
                )
            } else {
                None
            };
            let mut gate = self.budget.as_ref().map_or(1.5, |b| b.threshold(1.5));
            let mut proposal = strong.map(|p| p.id);
            if let Some((id, margin, _)) = &mtp {
                if joint && let Some(p) = strong {
                    if p.id == *id {
                        gate *= 0.5;
                        proposal = None;
                    } else if *margin >= gate || p.support < 2 || p.similarity < 0.8 {
                        proposal = None;
                    }
                }
                if proposal.is_none() && *margin >= gate {
                    proposal = Some(*id);
                }
            }
            stats.share = matches!(mode, Shared | Combined);
            let mut guesses = Vec::with_capacity(d.depth);
            if let Some(id) = proposal {
                guesses.push(id);
            }
            // A draft prefix needs one spare output for the target's own ID.
            // The shifted attention cache is append-only until this loop ends.
            let max = d.depth.min((n + limit - ids.len()).saturating_sub(1));
            if extend
                && let Some((mut id, mut margin, mut hidden)) = mtp
                && proposal == Some(id)
            {
                let base = self.mtp.kv.len();
                while guesses.len() < max && margin >= 2.0 {
                    if let Some(reason) = d.budget.stop(guesses.len(), margin) {
                        use crate::host::scheduler::Stop;
                        match reason {
                            Stop::Confidence => stats.depth_stop = 1,
                            Stop::Latency => stats.late_stop = 1,
                        }
                        break;
                    }
                    let (next, confidence, h) = d
                        .draft(
                            &mut self.mtp,
                            cache,
                            &hidden,
                            id,
                            true,
                            true,
                            &mut Stats::default(),
                        )
                        .unwrap();
                    if confidence < gate || matches!(next, 248044 | 248046) {
                        break;
                    }
                    guesses.push(next);
                    hidden = h;
                    id = next;
                    margin = confidence;
                }
                self.mtp.kv.truncate(base);
                stats.share |= guesses.len() >= 2;
            }
            stats.draft_ms = start.elapsed().as_secs_f64() * 1000.;
            if let Some(&first) = guesses.first() {
                stats.guide_used = usize::from(strong.is_some_and(|p| p.id == first));
                return match guesses.len() {
                    1 => self.verify::<2>(d, states, cache, ids, &guesses, stats),
                    2 => self.verify::<3>(d, states, cache, ids, &guesses, stats),
                    3 => self.verify::<4>(d, states, cache, ids, &guesses, stats),
                    4 => self.verify::<5>(d, states, cache, ids, &guesses, stats),
                    _ => unreachable!(),
                };
            }
        }
        let ([next], [x]) = d.forward(states, [&ids[..=pos]], true, stats, None);
        self.hidden = x;
        vec![next]
    }
}
