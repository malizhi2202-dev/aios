use aios::{input, shell};
#[path = "../user/sessions.rs"]
mod sessions;
use input::{InputEvent, Key, Modifiers};
use sessions::Sessions;

#[test]
fn restored_task_has_its_own_cursor_shell_and_candidates() {
    let mut book = Sessions::<3>::new();
    book.current_mut().chat.line.insert('A').unwrap();
    assert!(book.select(2, 12));
    let a = book.current_mut();
    a.chat.line.insert('你').unwrap();
    a.chat.line.insert('好').unwrap();
    a.chat.line.left();
    a.shell.line.insert('a').unwrap();
    a.shell.line.submit().unwrap();
    a.shell.line.insert('b').unwrap();
    a.chat.pinyin = true;
    for c in b"ni hao2" {
        a.chat.composer.feed(InputEvent {
            key: Key::Ascii(*c),
            pressed: true,
            modifiers: Modifiers::default(),
            unicode: Some(*c as char),
        });
    }
    assert!(book.select(3, 13));
    let b = book.current_mut();
    assert_eq!(b.chat.line.line(), "");
    assert_eq!(b.shell.line.line(), "");
    assert!(!b.shell.line.history_up());
    assert!(!b.chat.pinyin);
    assert!(b.chat.composer.composition().is_empty());
    b.chat.line.insert('B').unwrap();
    assert!(book.select(2, 12));
    let a = book.current();
    assert_eq!(a.chat.line.line(), "你好");
    assert_eq!(a.chat.line.cursor_byte(), 3);
    assert_eq!(a.shell.line.line(), "b");
    assert_eq!(a.shell.line.recent(0), Some("a"));
    assert_eq!(a.chat.composer.composition(), "ni hao");
    assert_eq!(a.chat.composer.selected(), 1);
    assert!(a.shell.composer.composition().is_empty());
    book.home();
    assert_eq!(book.current().chat.line.line(), "A");
}

#[test]
fn invalid_keys_and_full_book_do_not_replace_active_drafts() {
    let mut book = Sessions::<2>::new();
    assert!(book.select(7, 12));
    book.current_mut().chat.line.insert('x').unwrap();
    for (id, ws) in [(7, 99), (0, 12), (7, 0), (8, 13)] {
        assert!(!book.select(id, ws));
        assert_eq!(book.current().handle(), 7);
        assert_eq!(book.current().chat.line.line(), "x");
    }
}

#[test]
fn archived_slot_is_scrubbed_before_reuse() {
    let mut book = Sessions::<3>::new();
    assert!(book.select(1, 11));
    book.current_mut().chat.line.insert('A').unwrap();
    book.current_mut().result[0] = 33;
    book.current_mut().result_len = 1;
    assert!(book.select(2, 12));
    book.current_mut().shell.line.insert('B').unwrap();
    book.retire(1, 11);
    assert!(book.find(1, 11).is_none());
    assert!(book.select(2, 12));
    assert_eq!(book.current().shell.line.line(), "B");
    assert!(book.select(3, 13));
    assert!(!book.current().chat.has_draft());
    assert_eq!(book.current().result_len, 0);
    assert_eq!(book.current().result[0], 0);
}

#[test]
fn rejected_input_keeps_draft_out_of_history() {
    let mut book = Sessions::<2>::new();
    let editor = &mut book.current_mut().chat.line;
    for c in "echo:你好".chars() {
        editor.insert(c).unwrap();
    }
    editor.left();
    let cursor = editor.cursor_byte();
    assert_eq!(editor.pending().unwrap().as_str(), "echo:你好");
    assert_eq!(editor.line(), "echo:你好");
    assert_eq!(editor.cursor_byte(), cursor);
    assert_eq!(editor.recent(0), None);
}

#[test]
fn full_session_set_preserves_all_terminal_history() {
    let mut book = Sessions::<9>::new();
    for id in 1..=8 {
        assert!(book.select(id, id + 10));
        let editor = &mut book.current_mut().shell.line;
        for i in 0..shell::MAX_HISTORY {
            for c in format!("task show {id}{i}").chars() {
                editor.insert(c).unwrap();
            }
            editor.submit().unwrap();
        }
    }
    for id in 1..=8 {
        assert!(book.select(id, id + 10));
        let editor = &book.current().shell.line;
        assert_eq!(editor.recent(15), Some(format!("task show {id}0").as_str()));
    }
}
