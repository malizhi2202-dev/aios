//! Resident GGUF inference measures only the live weights. Repacked matrices
//! replace their source ranges, so the old mapped copies need not be faulted in.
use super::{EmbeddingTable, FfnWeights, GenericModel, Transposed, WeightMatrix};

#[derive(Default)]
struct Ranges<'a>(Vec<(usize, usize)>, Vec<&'a [u8]>);

impl<'a> Ranges<'a> {
    fn add<T>(&mut self, data: &[T]) {
        self.0
            .push((data.as_ptr() as usize, std::mem::size_of_val(data)));
    }

    fn mapped(&mut self, data: &'a [u8], preload: bool) {
        self.1.push(data);
        if preload {
            for page in data.chunks(4096) {
                std::hint::black_box(page[0]);
            }
            std::hint::black_box(data.last().copied());
        }
        self.add(data);
    }

    fn matrix(
        &mut self,
        matrix: &WeightMatrix,
        bytes: &'a [u8],
        preload: bool,
    ) -> Result<(), String> {
        match matrix {
            WeightMatrix::Ggml {
                offset,
                rows,
                row_bytes,
                ..
            } => self.mapped(&bytes[*offset..*offset + rows * row_bytes], preload),
            WeightMatrix::Transposed { mat, .. } => match mat {
                Transposed::Q4 { blocks, cached, .. } => {
                    self.add(blocks);
                    self.add(cached);
                }
                Transposed::Q6 { blocks, .. } => self.add(blocks),
            },
            WeightMatrix::Mixed { data, .. } => self.add(data),
            _ => return Err("expected GGUF matrices".into()),
        }
        Ok(())
    }
}

impl GenericModel {
    /// Return (pages present in this process, total unique pages) on Windows.
    /// Load and repack first. Preloading reads the remaining mapped weights.
    pub fn gguf_weight_pages(&self, preload: bool) -> Result<(usize, usize), String> {
        Ok(crate::host::working_set::sample(
            &self.weight_ranges(preload)?.0,
        ))
    }

    /// Budget only file-backed weights still in use after repacking.
    pub fn warm_gguf(
        &self,
        draft: Option<&Self>,
        policy: &mut crate::host::AutoPreload,
    ) -> Result<bool, String> {
        let mut mapped = self.weight_ranges(false)?.1;
        if let Some(d) = draft {
            mapped.extend(d.weight_ranges(false)?.1);
        }
        Ok(policy.advance(&mapped))
    }

    fn weight_ranges(&self, preload: bool) -> Result<Ranges<'_>, String> {
        let mut spans = Ranges::default();
        let bytes = self.backing.as_bytes();
        let EmbeddingTable::Ggml {
            offset, row_bytes, ..
        } = &self.emb
        else {
            return Err("expected GGUF token embeddings".into());
        };
        spans.mapped(
            &bytes[*offset..*offset + self.config.vocab_size * row_bytes],
            preload,
        );
        spans.add(&self.output_norm);
        spans.matrix(&self.lm_head, bytes, preload)?;
        for layer in &self.layers {
            spans.add(&layer.attn_norm);
            spans.add(&layer.ffn_norm);
            for v in [
                &layer.q_norm,
                &layer.k_norm,
                &layer.bq,
                &layer.bk,
                &layer.bv,
            ]
            .into_iter()
            .flatten()
            {
                spans.add(v);
            }
            let FfnWeights::Dense(ffn) = &layer.ffn else {
                return Err("resident GGUF requires dense layers".into());
            };
            for m in [
                &layer.wq, &layer.wk, &layer.wv, &layer.wo, &ffn.gate, &ffn.up, &ffn.down,
            ] {
                spans.matrix(m, bytes, preload)?;
            }
        }
        Ok(spans)
    }
}
