//! In-memory UI state only. The supervisor still authorizes every operation.
use super::{input::PinyinComposer, shell::ShellLineEditor};

pub struct Editor {
    pub line: ShellLineEditor,
    pub composer: PinyinComposer,
    pub pinyin: bool,
}

impl Editor {
    const fn new() -> Self {
        Self { line: ShellLineEditor::new(), composer: PinyinComposer::new(), pinyin: false }
    }
    pub fn has_draft(&self) -> bool {
        !self.line.line().is_empty() || !self.composer.composition().is_empty()
    }
}

pub struct Session {
    handle: u64,
    workspace: u64,
    pub result: [u8; 512],
    pub result_len: usize,
    pub chat: Editor,
    pub shell: Editor,
}

impl Session {
    const fn new() -> Self {
        Self {
            result: [0; 512],
            result_len: 0,
            handle: 0,
            workspace: 0,
            chat: Editor::new(),
            shell: Editor::new(),
        }
    }
    pub fn handle(&self) -> u64 {
        self.handle
    }
    pub fn matches(&self, handle: u64, workspace: u64) -> bool {
        self.handle == handle && self.workspace == workspace
    }
}

// Index zero is the new-conversation draft. Task handles are never recycled
// during the guest boot. Never evict a live editor on capacity exhaustion.
pub struct Sessions<const N: usize> {
    slots: [Session; N],
    index: usize,
}

impl<const N: usize> Sessions<N> {
    pub const fn new() -> Self {
        assert!(N > 0);
        Self { slots: [const { Session::new() }; N], index: 0 }
    }
    pub fn current(&self) -> &Session {
        &self.slots[self.index]
    }
    pub fn current_mut(&mut self) -> &mut Session {
        &mut self.slots[self.index]
    }
    pub fn home(&mut self) {
        self.index = 0;
    }
    pub fn find(&self, handle: u64, workspace: u64) -> Option<&Session> {
        self.slots.iter().find(|s| s.matches(handle, workspace))
    }
    // Caller verifies absence from the supervisor's live task list.
    pub fn retire(&mut self, handle: u64, workspace: u64) {
        if handle == 0 {
            return;
        }
        if let Some(i) = self.slots.iter().position(|s| s.matches(handle, workspace)) {
            if self.index == i {
                self.home();
            }
            let slot = &mut self.slots[i];
            slot.handle = 0;
            slot.workspace = 0;
            slot.result.fill(0);
            slot.result_len = 0;
            for editor in [&mut slot.chat, &mut slot.shell] {
                editor.line.reset();
                editor.composer = PinyinComposer::new();
                editor.pinyin = false;
            }
        }
    }
    pub fn select(&mut self, handle: u64, workspace: u64) -> bool {
        if handle == 0 || workspace == 0 {
            return false;
        }
        let Some(index) = self
            .slots
            .iter()
            .position(|s| s.handle == handle)
            .or_else(|| (1..N).find(|&i| self.slots[i].handle == 0))
        else {
            return false;
        };
        let slot = &mut self.slots[index];
        if slot.handle != 0 && !slot.matches(handle, workspace) {
            return false;
        }
        slot.handle = handle;
        slot.workspace = workspace;
        self.index = index;
        true
    }
}
