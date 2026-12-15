//! The pinned Qwen vocabulary has rank + 256 as every merged token ID.
//! Pair matching still uses the original split to avoid invalid merges.
use super::CTX;
const SIZE: usize = 524288;
#[repr(C)]
pub struct Lexicon {
    vocab: [u32; 151936],
    merges: [u32; 151387],
    table: [u32; SIZE],
    init: u32,
}
fn hash(a: &[u8], b: &[u8]) -> usize {
    a.iter()
        .chain(&[32])
        .chain(b)
        .fold(2166136261u32, |h, x| (h ^ *x as u32).wrapping_mul(16777619)) as usize
        & (SIZE - 1)
}
fn at(data: &[u8], offset: u32) -> &[u8] {
    let start = offset as usize;
    let len = u64::from_le_bytes(data[start..start + 8].try_into().unwrap()) as usize;
    &data[start + 8..][..len]
}
impl Lexicon {
    pub fn init(&mut self, data: &[u8]) {
        if self.init == 1 {
            return;
        }
        let mut start = 1539;
        for p in &mut self.vocab {
            *p = start;
            start += 8 + at(data, start).len() as u32;
        }
        start = 3197625;
        self.table.fill(0);
        for (i, p) in self.merges.iter_mut().enumerate() {
            *p = start;
            let pair = at(data, start);
            let mid = pair.iter().position(|c| *c == 32).unwrap();
            let mut index = hash(&pair[..mid], &pair[mid + 1..]);
            while self.table[index] != 0 {
                index = (index + 1) & (SIZE - 1);
            }
            self.table[index] = i as u32 + 256;
            start += 8 + pair.len() as u32;
        }
        self.init = 1;
    }
    fn pair(&self, data: &[u8], left: u32, right: u32) -> u32 {
        let a = at(data, self.vocab[left as usize]);
        let b = at(data, self.vocab[right as usize]);
        let mut index = hash(a, b);
        loop {
            let id = self.table[index];
            if id == 0 {
                return u32::MAX;
            }
            let p = at(data, self.merges[id as usize - 256]);
            if p.len() == a.len() + 1 + b.len()
                && p[a.len()] == 32
                && p.starts_with(a)
                && p.ends_with(b)
            {
                return id;
            }
            index = (index + 1) & (SIZE - 1);
        }
    }
    pub fn prompt(&self, data: &[u8], text: &[u8], out: &mut [u32; CTX]) -> usize {
        if text.is_empty() || text.len() > 128 {
            return 0;
        }
        let mut ids = [0u32; 128];
        let mut n = text.len();
        for (id, &b) in ids.iter_mut().zip(text) {
            *id = match b {
                33..=126 => b - 33,
                161..=172 => b - 67,
                174..=255 => b - 68,
                0..=32 => 188 + b,
                127..=160 => 221 + (b - 127),
                173 => 255,
            } as u32;
        }
        loop {
            let mut best = u32::MAX;
            let mut pos = 0;
            for i in 1..n {
                let pair = self.pair(data, ids[i - 1], ids[i]);
                if pair < best {
                    best = pair;
                    pos = i;
                }
            }
            if best == u32::MAX {
                break;
            }
            ids[pos - 1] = best;
            ids.copy_within(pos + 1..n, pos);
            n -= 1;
        }
        if n + 8 >= CTX {
            return 0;
        }
        out[..3].copy_from_slice(&super::CHAT_PREFIX);
        out[3..3 + n].copy_from_slice(&ids[..n]);
        out[3 + n..8 + n].copy_from_slice(&[151645, 198, 151644, 77091, 198]);
        n + 8
    }
    pub fn emit(&self, data: &[u8], id: u32, buf: &mut [u8], len: &mut usize) -> bool {
        if id >= 151643 {
            return false;
        }
        let word = at(data, self.vocab[id as usize]);
        for c in core::str::from_utf8(word).unwrap().chars() {
            if *len == buf.len() {
                return false;
            }
            buf[*len] = match c as u32 {
                n @ 256..=288 => (n - 256) as u8,
                n @ 289..=322 => (n - 289 + 127) as u8,
                323 => 173,
                n => n as u8,
            };
            *len += 1;
        }
        true
    }
}
