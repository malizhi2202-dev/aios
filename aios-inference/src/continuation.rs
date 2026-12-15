//! Workspace-local speculative output. Keep a prompt fingerprint, never its text.
const MIN: usize = 4;

#[derive(Default)]
pub(super) struct History {
    entries: [Option<Entry>; 8],
}
struct Entry {
    workspace: u64,
    prompt: u64,
    words: [u32; 64],
    len: usize,
}

// A collision can produce a bad guess, never authorization or a cache hit.
// The workspace ID and the target model's checks remain mandatory.
fn fingerprint(tokens: &[u32]) -> u64 {
    tokens.iter().fold(0xcbf29ce484222325u64, |h, &id| {
        (h ^ u64::from(id)).wrapping_mul(0x100000001b3)
    })
}
impl History {
    pub(super) fn remember(&mut self, workspace: u64, prompt: &[u32], generated: &[u32]) {
        if generated.len() <= MIN {
            return;
        }
        let prompt = fingerprint(prompt);
        // Move an identical replay to the front. A fast finisher must not
        // evict a different in-flight workspace just to store a duplicate.
        if let Some(index) = self.entries.iter().position(|entry| {
            entry
                .as_ref()
                .is_some_and(|e| e.workspace == workspace && &e.words[..e.len] == generated)
        }) {
            self.entries[..=index].rotate_right(1);
            self.entries[0].as_mut().unwrap().prompt = prompt;
            return;
        }
        let mut ids = [0; 64];
        ids[..generated.len()].copy_from_slice(generated);
        self.entries.rotate_right(1);
        self.entries[0] = Some(Entry {
            workspace,
            prompt,
            words: ids,
            len: generated.len(),
        });
    }
    // Matching prompts may propose the very first output. The caller
    // verifies each token again and never publishes the unverified suffix.
    pub(super) fn replay(
        &self,
        workspace: u64,
        prompt: &[u32],
        generated: &[u32],
        dst: &mut [u32],
    ) -> usize {
        if self.entries[0].is_none() || dst.is_empty() {
            return 0;
        }
        let key = fingerprint(prompt);
        for e in self.entries.iter().flatten() {
            if e.workspace != workspace
                || e.prompt != key
                || generated.len() >= e.len
                || !e.words[..e.len].starts_with(generated)
            {
                continue;
            }
            let tail = &e.words[generated.len()..e.len];
            let n = dst.len().min(tail.len());
            dst[..n].copy_from_slice(&tail[..n]);
            return n;
        }
        0
    }
    // Prefer the longest matching suffix. Tied matches may only draft
    // their common continuation. The caller verifies every token.
    pub(super) fn propose(&self, workspace: u64, generated: &[u32], dst: &mut [u32]) -> usize {
        if generated.len() < MIN || dst.is_empty() {
            return 0;
        }
        let mut longest = MIN - 1;
        let mut count = 0;
        for Entry {
            workspace: ws,
            words: ids,
            len: n,
            ..
        } in self.entries.iter().flatten()
        {
            if *ws != workspace {
                continue;
            }
            for end in MIN..*n {
                if ids[end - 1] != generated[generated.len() - 1] {
                    continue;
                }
                let matched = ids[..end]
                    .iter()
                    .rev()
                    .zip(generated.iter().rev())
                    .take_while(|(a, b)| a == b)
                    .count();
                if matched < MIN || matched < longest {
                    continue;
                }
                let tail = &ids[end..*n];
                if matched > longest {
                    longest = matched;
                    count = dst.len().min(tail.len());
                    dst[..count].copy_from_slice(&tail[..count]);
                } else {
                    count = dst[..count]
                        .iter()
                        .zip(tail)
                        .take_while(|(a, b)| a == b)
                        .count();
                }
            }
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_prompt_proposals_need_workspace_and_generated_prefix() {
        let mut history = History::default();
        let mut out = [0; 3];
        let prompt = [8, 22, 44, 55];
        let ids = [11, 12, 13, 14, 15, 16, 17];
        history.remember(0, &prompt, &ids);
        assert_eq!(history.replay(0, &prompt, &[], &mut out), 3);
        assert_eq!(out, [11, 12, 13]);
        assert_eq!(history.replay(0, &prompt, &ids[..1], &mut out), 3);
        assert_eq!(out, [12, 13, 14]);
        assert_eq!(history.replay(1, &prompt, &[], &mut out), 0);
        assert_eq!(history.replay(0, &prompt[..3], &[], &mut out), 0);
        assert_eq!(history.replay(0, &prompt, &[11, 99], &mut out), 0);
        assert_eq!(history.replay(0, &prompt, &ids, &mut out), 0);
        assert_eq!(history.replay(0, &prompt, &ids[..6], &mut out), 1);
        assert_eq!(history.replay(0, &prompt, &[], &mut []), 0);
    }

    #[test]
    fn continuation_needs_a_verified_suffix_in_the_same_workspace() {
        let mut history = History::default();
        history.remember(0, &[], &[10, 11, 12, 13, 14, 15, 16]);
        let mut out = [0; 2];
        assert_eq!(history.propose(1, &[10, 11, 12, 13], &mut out), 0);
        assert_eq!(history.propose(0, &[11, 12, 13], &mut out), 0);
        assert_eq!(history.propose(0, &[8, 10, 11, 12, 13], &mut out), 2);
        assert_eq!(out, [14, 15]);
        assert_eq!(history.propose(0, &[12, 13, 14, 15], &mut out), 1);
        assert_eq!(out[0], 16);
        assert_eq!(history.propose(0, &[13, 14, 15, 16], &mut out), 0);
        assert_eq!(history.propose(0, &[12, 13, 14, 15], &mut []), 0);
    }
    #[test]
    fn longest_suffix_and_consensus_stop_at_conflicts() {
        let mut history = History::default();
        history.remember(9, &[], &[1, 2, 3, 4, 5, 6, 7]);
        history.remember(9, &[], &[0, 2, 3, 4, 5, 6, 8]);
        let mut out = [0; 7];
        assert_eq!(history.propose(9, &[2, 3, 4, 5], &mut out), 1);
        assert_eq!(out[0], 6);
        assert_eq!(history.propose(9, &[1, 2, 3, 4, 5], &mut out), 2);
        assert_eq!(&out[..2], &[6, 7]);
        history.remember(9, &[], &[0, 2, 3, 4, 5, 7]);
        assert_eq!(history.propose(9, &[2, 3, 4, 5], &mut out), 0);
    }
    #[test]
    fn replay_refreshes_one_entry_without_evicting_other_workspaces() {
        let mut h = History::default();
        let answer = [1, 2, 3, 4, 5];
        for ws in 0..8 {
            h.remember(ws, &[], &answer);
        }
        h.remember(3, &[], &answer);
        let mut out = [0; 7];
        for ws in 0..8 {
            assert_eq!(h.propose(ws, &answer[..4], &mut out), 1);
        }
        // Leave room for genuinely new entries. Evict the oldest distinct answer.
        h.remember(8, &[], &answer);
        assert_eq!(h.propose(0, &answer[..4], &mut out), 0);
        for ws in 1..=8 {
            assert_eq!(h.propose(ws, &answer[..4], &mut out), 1);
        }
        for ws in 9..=10 {
            h.remember(ws, &[], &answer);
        }
        h.remember(11, &[], &answer);
        assert_eq!(h.propose(3, &answer[..4], &mut out), 1);
        assert_eq!(h.propose(4, &answer[..4], &mut out), 0);
    }
    #[test]
    fn bounded_retention_overwrites_old_responses() {
        let mut history = History::default();
        for i in 0..=8 {
            history.remember(i, &[], &[1, 2, 3, 4, 5]);
        }
        assert_eq!(history.propose(0, &[1, 2, 3, 4], &mut [0; 7]), 0);
        assert_eq!(history.propose(8, &[1, 2, 3, 4], &mut [0; 7]), 1);
    }
}
