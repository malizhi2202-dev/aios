//! The workbench uses the task file store's 32-byte absolute paths. A reserved
//! leaf "/@" represents an empty directory; user-created leaves cannot use @.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Path {
    bytes: [u8; 32],
    len: usize,
}

impl Path {
    pub const ROOT: Self = Self { bytes: [b'/'; 32], len: 1 };

    pub fn text(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len]).unwrap()
    }

    pub fn child(self, leaf: &str) -> Option<Self> {
        let start = self.len + usize::from(self.len > 1);
        if leaf.is_empty() || leaf.contains('/') || matches!(leaf, "." | "..")
            || start > 32 || leaf.len() > 32 - start {
            return None;
        }
        let mut next = self;
        next.len = start + leaf.len();
        next.bytes[start..next.len].copy_from_slice(leaf.as_bytes());
        Some(next)
    }

    pub fn resolve(self, path: &str) -> Option<Self> {
        let mut dir = if path.starts_with('/') { Self::ROOT } else { self };
        for leaf in path.split('/') {
            match leaf {
                "" | "." => (),
                ".." => {
                    let n = dir.text().rfind('/')?.max(1);
                    dir.bytes[n..].fill(b'/');
                    dir.len = n;
                }
                _ => {
                    super::check_name(leaf).ok()?;
                    dir = dir.child(leaf)?;
                }
            }
        }
        Some(dir)
    }

    /// Project stored absolute paths to the first visible child, hiding markers.
    pub fn visible<'a>(&self, stored: &'a str) -> Option<&'a str> {
        let rest = stored.strip_prefix(self.text())?;
        let rest = if self.len == 1 { rest } else { rest.strip_prefix('/')? };
        if rest.is_empty() || rest == "@" { return None; }
        Some(match rest.find('/') {
            Some(i) => &rest[..=i],
            None => rest,
        })
    }
}
