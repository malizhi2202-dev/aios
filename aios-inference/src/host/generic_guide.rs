//! Teacher calibration and verified fixed-length decoding for GenericModel.
//! Uses the same classifier as the hybrid decoder. GenericModel stores the
//! normed LM inputs in scratch, and owns a truncatable paged KV cache.
use super::generic::GenericModel;
use super::guide::{Guide, Trainer};

impl GenericModel {
    /// Completed calibration rounds, policy changes and selected depth cap.
    pub fn guide_schedule(&self) -> Option<(usize, usize, usize)> {
        self.guide_policy
            .as_ref()
            .map(|s| (s.epochs(), s.changes(), s.winner()))
    }
    pub fn guide_restored(&self) -> bool {
        self.guide_policy.as_ref().is_some_and(|s| s.restored())
    }
    pub fn fit_guide(
        &mut self,
        identity: [u8; 32],
        prompts: &[&[u32]],
        steps: usize,
    ) -> Result<Guide, String> {
        let width = super::adaptive::Layout::from_gguf(&self.config, 0).guide_width();
        if steps < 2 || prompts.is_empty() {
            return Err("empty guide calibration".into());
        }
        let mut trainer = Trainer::new(identity, width, self.config.vocab_size);
        for &prompt in prompts {
            if prompt.is_empty() || prompt.iter().any(|&i| i as usize >= self.config.vocab_size) {
                return Err("bad calibration prompt".into());
            }
            self.reset();
            let mut token = self.prefill_greedy(prompt)?;
            let mut prev = self.guide_features((prompt.len() - 1) % 8).to_vec();
            for t in 0..steps - 1 {
                let next = self.forward_batch_greedy(&[token], prompt.len() + t)?[0];
                trainer.observe(&prev, token as usize, next as usize);
                prev.copy_from_slice(self.guide_features(0));
                token = next;
            }
        }
        self.reset();
        Ok(trainer.finish())
    }

    /// Same fixed-length semantics as generate_greedy. The guide never commits
    /// a token on its own. Returns (IDs, proposed positions, accepted positions).
    pub fn generate_guided(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        guide: &Guide,
    ) -> Result<(Vec<u32>, usize, usize), String> {
        if prompt.is_empty() || max_new == 0 {
            return Ok((vec![], 0, 0));
        }
        if self.guide_policy.is_some() {
            let config = self.policy_config();
            self.guide_policy
                .as_mut()
                .unwrap()
                .bind(guide.policy_id(), &config);
        }
        self.reset();
        let first = self.prefill_greedy(prompt)?;
        let mut tokens = vec![first];
        let (mut proposed, mut accepted) = (0, 0);
        let mut row = (prompt.len() - 1) % 8;
        let mut depth = 1usize;
        while tokens.len() < max_new {
            let eligible = tokens.len() + 1 < max_new;
            let timer = self
                .guide_policy
                .as_ref()
                .filter(|_| eligible)
                .map(|_| std::time::Instant::now());
            let cap = self.guide_policy.as_ref().map_or(7, |p| p.current());
            let current = *tokens.last().unwrap();
            let mut input = vec![current];
            if eligible
                && cap > 0
                && let Some(hint) = guide.predict(self.guide_features(row), current as usize)
                && hint.id < self.config.vocab_size
                && hint.similarity >= 0.68
                && hint.margin >= 0.025
            {
                input.push(hint.id as u32);
                while input.len() <= depth.min(cap) && tokens.len() + input.len() < max_new {
                    let Some(id) = guide.successor(*input.last().unwrap() as usize) else {
                        break;
                    };
                    if id >= self.config.vocab_size {
                        break;
                    }
                    input.push(id as u32);
                }
                proposed += input.len() - 1;
            }
            let pos = prompt.len() + tokens.len() - 1;
            let next = self.forward_batch_greedy(&input, pos)?;
            tokens.push(next[0]);
            row = 0;
            while row + 1 < input.len() && input[row + 1] == next[row] {
                row += 1;
                tokens.push(next[row]);
                accepted += 1;
            }
            if input.len() > 1 {
                depth = if row + 1 == input.len() {
                    (2 * depth + 1).min(7)
                } else {
                    (depth / 2).max(1)
                };
            }
            self.kv.truncate(pos + 1 + row);
            if let (Some(start), Some(s)) = (timer, self.guide_policy.as_mut()) {
                s.observe(start.elapsed(), row + 1);
            }
        }
        if let Some(s) = &mut self.guide_policy
            && let Err(err) = s.checkpoint()
        {
            eprintln!("CPU history write failed: {err}");
        }
        Ok((tokens, proposed, accepted))
    }
}
