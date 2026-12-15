//! Request-local hints for a cold answer. None of these IDs are committed KV.
use super::B;
const WAYS: usize = 128;
const BI_WAYS: usize = 128;
const WINDOW: usize = B - 1;

// Rotate any remainder between live requests. A rank counts only live slots.
pub(super) fn scratch(width: usize, active: usize, rank: usize, step: usize) -> usize {
    let slots = width.min(2 * B).saturating_sub(active);
    let extra = usize::from((rank + step % active) % active < slots % active);
    (slots / active + extra).min(WINDOW)
}

pub(super) struct Forecast {
    transitions: [(u32, u32); WAYS],
    bigrams: [(u64, u32); BI_WAYS],
    tail: [u32; WINDOW],
    len: usize,
}

impl Default for Forecast {
    fn default() -> Self {
        Self {
            transitions: [(u32::MAX, 0); WAYS],
            bigrams: [(u64::MAX, 0); BI_WAYS],
            tail: [0; WINDOW],
            len: 0,
        }
    }
}

impl Forecast {
    #[inline]
    fn bi_key(a: u32, b: u32) -> u64 {
        ((a as u64) << 32) | (b as u64)
    }

    fn bi_slot(&self, key: u64) -> usize {
        let h = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let home = ((h ^ (h >> 32)) as usize) % BI_WAYS;
        for i in home..home + 3 {
            let index = i % BI_WAYS;
            let tag = self.bigrams[index].0;
            if tag == key || tag == u64::MAX {
                return index;
            }
        }
        home
    }

    pub(super) fn observe_unigram(&mut self, prev1: u32, next: u32) {
        if prev1 < 151643 {
            let slot = self.slot(prev1);
            self.transitions[slot] = (prev1, next);
        }
    }

    pub(super) fn observe_bigram(&mut self, prev2: u32, prev1: u32, next: u32) {
        if prev2 < 151643 && prev1 < 151643 {
            let key = Self::bi_key(prev2, prev1);
            let slot = self.bi_slot(key);
            self.bigrams[slot] = (key, next);
        }
    }

    // Bootstrap only from adjacent tokens of this request. A later model
    // prediction for the same key immediately supersedes the initial hint.
    pub(super) fn seed(&mut self, prompt: &[u32]) {
        if prompt.len() >= 2 {
            self.learn(&prompt[..prompt.len() - 1], &prompt[1..]);
        }
        if prompt.len() >= 3 {
            for w in prompt.windows(3) {
                self.observe_bigram(w[0], w[1], w[2]);
            }
        }
    }

    // Three bounded probes keep colliding token IDs distinct without
    // expanding per-request state. There are no deletions. A full run
    // evicts its home entry, and readers still verify the entire key.
    fn slot(&self, key: u32) -> usize {
        let home = key as usize % WAYS;
        for i in home..home + 3 {
            let index = i % WAYS;
            let tag = self.transitions[index].0;
            if tag == key || tag == u32::MAX {
                return index;
            }
        }
        home
    }

    // The row fed a speculative token also predicted its successor.
    // Prefer rows nearer the committed prefix on a collision.
    pub(super) fn learn(&mut self, inputs: &[u32], picks: &[u32]) {
        debug_assert_eq!(inputs.len(), picks.len());
        for (&key, &next) in inputs.iter().zip(picks).rev() {
            let slot = self.slot(key);
            self.transitions[slot] = (key, next);
        }
    }

    // Predictions to the right of a correction are provisional and may be
    // tried once at their original absolute positions in the next pass.
    pub(super) fn retain(&mut self, picks: &[u32]) {
        self.len = picks
            .iter()
            .take(WINDOW)
            .take_while(|&&t| t < 151643)
            .count();
        self.tail[..self.len].copy_from_slice(&picks[..self.len]);
    }

    // The last unfilled slot is the farthest from the verified prefix.
    // Continue the provisional tail there instead of restarting it with an
    // older context token. Never overwrite a complete retained prediction.
    pub(super) fn fill_single(&self, context: &[u32], dst: &mut [u32]) {
        self.fill(context, dst);
        let n = dst.len();
        if n > 2 && self.len < n {
            dst[n - 1] = dst[n - 2];
        }
    }

    pub(super) fn fill(&self, context: &[u32], dst: &mut [u32]) {
        let n = dst.len();
        let saved = self.len.min(n);
        dst[..saved].copy_from_slice(&self.tail[..saved]);
        // Use the recent suffix to seed unfilled positions for parallel refinement.
        for (d, &id) in dst[saved..]
            .iter_mut()
            .rev()
            .zip(context.iter().rev().cycle())
        {
            *d = id;
        }
        let mut prev = context[context.len() - 1];
        let mut prev2 = if context.len() >= 2 {
            context[context.len() - 2]
        } else {
            u32::MAX
        };
        for (i, d) in dst.iter_mut().enumerate() {
            let mut found = None;
            if prev2 != u32::MAX {
                let bk = Self::bi_key(prev2, prev);
                let (tag, next) = self.bigrams[self.bi_slot(bk)];
                if tag == bk {
                    found = Some(next);
                }
            }
            if found.is_none() {
                let (key, next) = self.transitions[self.slot(prev)];
                if key == prev {
                    found = Some(next);
                }
            }
            // A missing edge does not invalidate later, position-aligned
            // predictions. Bridge it with the retained token, never with
            // recycled context or across a known stop or self loop.
            let Some(next) = found else {
                if i < saved {
                    prev2 = prev;
                    prev = *d;
                    continue;
                }
                break;
            };
            if next >= 151643 || next == prev {
                break;
            }
            *d = next;
            prev2 = prev;
            prev = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_retained_positions_can_bridge_a_missing_successor() {
        let mut hints = Forecast::default();
        hints.learn(&[20, 40, 60], &[30, 50, 70]);
        hints.retain(&[20, 21, 40, 41]);
        let mut draft = [0; 6];
        hints.fill_single(&[60, 10], &mut draft);
        // The first and third retained guesses bridge misses after 10 and 30.
        // The fallback context must not start another chain after the tail.
        assert_eq!(draft, [20, 30, 40, 50, 60, 60]);
        hints.retain(&[20]);
        hints.fill(&[60, 10], &mut draft);
        assert_eq!(draft, [20, 30, 60, 10, 60, 10]);
        // An explicit stop or self loop still terminates the chain.
        for blocked in [151645, 10] {
            hints.learn(&[10], &[blocked]);
            hints.fill(&[60, 10], &mut draft);
            assert_eq!(draft, [20, 10, 60, 10, 60, 10]);
        }
    }

    #[test]
    fn colliding_successors_wrap_update_and_replace_only_the_home_entry() {
        let mut hints = Forecast::default();
        for (key, next) in [(127, 10), (255, 11), (383, 12), (255, 13)] {
            hints.learn(&[key], &[next]);
        }
        let first = |f: &Forecast, key: u32| {
            let mut draft = [0];
            f.fill(&[key], &mut draft);
            draft[0]
        };
        assert_eq!(
            [127, 255, 383, 511].map(|id| first(&hints, id)),
            [10, 13, 12, 511]
        );
        hints.learn(&[511], &[14]);
        assert_eq!(
            [127, 255, 383, 511].map(|id| first(&hints, id)),
            [127, 13, 12, 14]
        );
        assert_eq!(first(&Forecast::default(), 255), 255);
    }

    #[test]
    fn single_request_seeds_only_a_vacant_trailing_column() {
        let mut hint = Forecast::default();
        hint.retain(&[21, 22, 23]);
        let mut partial = [0; 4];
        hint.fill_single(&[11, 12], &mut partial);
        assert_eq!(partial, [21, 22, 23, 23]);
        let mut full = [0; 3];
        hint.fill_single(&[11, 12], &mut full);
        assert_eq!(full, [21, 22, 23]);
        hint.retain(&[]);
        let mut pair = [0; 2];
        hint.fill_single(&[11, 12], &mut pair);
        assert_eq!(pair, [11, 12]);
        hint.fill(&[11, 12], &mut partial);
        assert_eq!(partial, [11, 12, 11, 12]);
    }

    #[test]
    fn seed_only_influences_the_local_request_until_a_new_prediction_overwrites_it() {
        let mut hints = Forecast::default();
        hints.seed(&[]);
        hints.seed(&[7]);
        hints.seed(&[7, 8, 9, 151645, 7, 17]);
        let mut dst = [0; 3];
        hints.fill(&[1, 2, 7], &mut dst);
        assert_eq!(dst, [8, 9, 7]);
        hints.learn(&[7], &[15]);
        hints.fill(&[1, 2, 7], &mut dst);
        assert_eq!(dst, [15, 2, 7]);
        Forecast::default().fill(&[1, 2, 7], &mut dst);
        assert_eq!(dst, [1, 2, 7]);
    }

    #[test]
    fn crowded_pass_keeps_the_same_tile_and_rotates_spare_slots() {
        for active in 1..=8 {
            let mut totals = [0; 8];
            for step in 0..active {
                let mut work = active;
                for (rank, total) in totals[..active].iter_mut().enumerate() {
                    let n = scratch(8, active, rank, step);
                    *total += n;
                    work += n;
                }
                assert_eq!(work, 8);
            }
            assert!(totals[..active].iter().all(|&n| n == 8 - active));
        }
        assert_eq!(scratch(0, 1, 0, 0), 0);
        assert_eq!(scratch(16, 8, 7, 0), 1);
        assert_eq!(scratch(usize::MAX, 1, 0, 0), 7);
    }

    #[test]
    fn wrong_path_transitions_must_match_the_full_key_and_stay_local() {
        let mut hints = Forecast::default();
        hints.learn(&[50, 7, 9, 50], &[70, 9, 44, 10]);
        let mut draft = [0; 2];
        hints.fill(&[11, 12, 13, 7], &mut draft);
        assert_eq!(draft, [9, 44]);
        hints.fill(&[11, 12, 13, 50], &mut draft);
        assert_eq!(draft, [70, 50]);
        hints.fill(&[11, 12, 13, 135], &mut draft);
        assert_eq!(draft, [13, 135]);
        Forecast::default().fill(&[11, 12, 13, 7], &mut draft);
        assert_eq!(draft, [13, 7]);
    }

    #[test]
    fn predictions_after_rejection_are_temporary_and_exclude_stop_tokens() {
        let mut hints = Forecast::default();
        hints.learn(&[31, 11], &[151645, 151643]);
        hints.retain(&[70, 71, 151645, 15]);
        let mut draft = [0; 3];
        hints.fill(&[1, 2, 3, 31], &mut draft);
        assert_eq!(draft, [70, 71, 31]);
        hints.retain(&[]);
        hints.fill(&[1, 2, 3, 11], &mut draft);
        assert_eq!(draft, [2, 3, 11]);
    }

    #[test]
    fn bigrams_disambiguate_shared_predecessor_and_chain_with_unigrams() {
        let mut hints = Forecast::default();
        hints.learn(&[5, 20, 30], &[99, 21, 31]);
        hints.observe_bigram(10, 5, 20);
        hints.observe_bigram(11, 5, 30);
        let mut draft = [0; 2];
        hints.fill(&[10, 5], &mut draft);
        assert_eq!(draft, [20, 21]);
        hints.fill(&[11, 5], &mut draft);
        assert_eq!(draft, [30, 31]);
        // Unseen bigram falls back to unigram transition 5 -> 99.
        hints.fill(&[12, 5], &mut draft);
        assert_eq!(draft, [99, 5]);
    }
}
