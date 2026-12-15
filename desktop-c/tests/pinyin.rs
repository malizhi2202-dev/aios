use aios::input::{InputError, InputEvent, Key, Modifiers, PinyinComposer};

fn key(code: u8) -> InputEvent {
    InputEvent {
        key: Key::Ascii(code),
        pressed: true,
        modifiers: Modifiers::default(),
        unicode: Some(char::from(code)),
    }
}

fn enter() -> InputEvent {
    InputEvent {
        key: Key::Enter,
        pressed: true,
        modifiers: Modifiers::default(),
        unicode: None,
    }
}

fn backspace() -> InputEvent {
    InputEvent {
        key: Key::Backspace,
        pressed: true,
        modifiers: Modifiers::default(),
        unicode: None,
    }
}

fn escape() -> InputEvent {
    InputEvent {
        key: Key::Escape,
        pressed: true,
        modifiers: Modifiers::default(),
        unicode: None,
    }
}

fn type_text(composer: &mut PinyinComposer, text: &str) {
    for byte in text.bytes() {
        composer.feed(key(byte));
    }
}

#[test]
fn candidate_selection_commits_exact_utf8() {
    let mut composer = PinyinComposer::new();
    type_text(&mut composer, "ni hao");

    let update = composer.feed(key(b'2'));
    assert_eq!(update.candidate_count, 5);
    assert_eq!(update.selected_candidate, 1);
    assert_eq!(composer.feed(enter()).commit_candidate, Some(1));

    let mut output = [0; 32];
    let length = composer.commit(1, &mut output).unwrap();
    assert_eq!(&output[..length], "拟好".as_bytes());
    assert!(composer.feed(enter()).commit_candidate.is_none());
}

#[test]
fn backspace_and_escape_update_composition() {
    let mut composer = PinyinComposer::new();
    type_text(&mut composer, "nin");

    let update = composer.feed(backspace());
    assert_eq!(update.composition(), "ni");

    let update = composer.feed(escape());
    assert_eq!(update.composition(), "");
    assert!(update.candidates.is_empty());
}

#[test]
fn unknown_spelling_is_not_committed() {
    let mut composer = PinyinComposer::new();
    type_text(&mut composer, "zz");

    let update = composer.feed(enter());
    assert_eq!(update.composition(), "zz");
    assert!(update.candidates.is_empty());
    assert_eq!(update.commit_candidate, None);

    let mut output = [0xaa; 32];
    assert_eq!(
        composer.commit(0, &mut output),
        Err(InputError::InvalidCandidate)
    );
    assert_eq!(output, [0xaa; 32]);
}

#[test]
fn short_output_returns_error_without_partial_write() {
    let mut composer = PinyinComposer::new();
    type_text(&mut composer, "ni hao");
    let mut output = [0xaa; 2];

    assert_eq!(
        composer.commit(0, &mut output),
        Err(InputError::OutputTooSmall)
    );
    assert_eq!(output, [0xaa; 2]);
    assert_eq!(composer.feed(enter()).commit_candidate, Some(0));
}

#[test]
fn candidate_index_out_of_range_is_rejected() {
    let mut composer = PinyinComposer::new();
    type_text(&mut composer, "ni hao");
    let mut output = [0; 32];

    assert_eq!(
        composer.commit(5, &mut output),
        Err(InputError::InvalidCandidate)
    );
}

#[test]
fn joined_spelling_and_space_commit() {
    let mut ime=PinyinComposer::new();
    type_text(&mut ime,"nihao");
    assert_eq!(ime.candidates()[0],"你好");
    assert_eq!(ime.feed(key(b' ')).commit_candidate,Some(0));
    let mut out=[0;12];
    let n=ime.commit(0,&mut out).unwrap();
    assert_eq!(&out[..n],"你好".as_bytes());
}

#[test]
fn common_syllables_and_file_requests_commit_as_chinese() {
    for (pinyin, expected) in [("wo","我"),("ni","你"),("hao","好"),("shijie","世界"),
        ("chuangjian","创建"),("wenjian","文件"),("bangwochuangjianyigewenjian","帮我创建一个文件")] {
        let mut ime=PinyinComposer::new();
        type_text(&mut ime,pinyin);
        assert_eq!(ime.candidates().first(), Some(&expected),"{pinyin}");
        assert_eq!(ime.feed(key(b' ')).commit_candidate,Some(0));
        let mut bytes=[0;64];
        let n=ime.commit(0,&mut bytes).unwrap();
        assert_eq!(&bytes[..n],expected.as_bytes());
    }
}
#[test]
fn homophones_have_following_pages() {
    let mut ime=PinyinComposer::new();
    type_text(&mut ime,"shi");
    let first=ime.feed(key(b'='));
    assert_eq!(first.candidate_count,5);
    let back=ime.feed(key(b'-'));
    assert_ne!(first.candidates,back.candidates);
    assert_eq!(back.candidates.as_slice()[0],"是");
}

#[test]
fn a_joined_sentence_keeps_unconverted_syllables() {
    let mut ime=PinyinComposer::new();
    type_text(&mut ime,"wochuangjianwenjian");
    for (expected,tail) in [("我","chuangjianwenjian"),("创建文件","")]{
        let mut out=[0;32];
        assert_eq!(ime.feed(key(b' ')).commit_candidate,Some(0));
        let n=ime.commit(0,&mut out).unwrap();
        assert_eq!(&out[..n],expected.as_bytes());
        assert_eq!(ime.composition(),tail);
    }
}

fn navigate(c:&mut PinyinComposer, key:Key) {
    c.feed(InputEvent{key, pressed:true, modifiers:Modifiers::default(),unicode:None});
}

#[test]
fn navigation_reaches_and_commits_candidates_after_five() {
    let mut c=PinyinComposer::new();
    type_text(&mut c,"shi");
    navigate(&mut c,Key::PageDown);
    assert_eq!(c.candidates(), &["市","式","试","世","师"]);
    navigate(&mut c,Key::PageUp);
    assert_eq!(c.candidates()[0],"是");
    navigate(&mut c,Key::ArrowRight);
    navigate(&mut c,Key::ArrowDown);
    assert_eq!(c.candidates()[0],"匙");
    navigate(&mut c,Key::ArrowUp);
    navigate(&mut c,Key::ArrowLeft);
    assert_eq!(c.candidates()[0],"是");
    c.feed(key(b'='));
    c.feed(key(b'3'));
    let idx=c.feed(enter()).commit_candidate.unwrap();
    let mut out=[0;12];
    let n=c.commit(idx,&mut out).unwrap();
    assert_eq!(&out[..n],"试".as_bytes());
}

#[test]
fn phrase_paging_offers_initial_syllable_and_retains_remainder() {
    let mut c=PinyinComposer::new();
    type_text(&mut c,"nihao");
    c.feed(key(b'='));
    assert_eq!(c.candidates()[0],"你");
    c.feed(key(b'+'));
    assert_eq!(c.candidates()[1],"倪");
    c.feed(key(b'-'));
    c.feed(key(b'-'));
    assert_eq!(c.candidates()[0],"你好");
    navigate(&mut c,Key::PageDown);
    navigate(&mut c,Key::PageDown);
    let mut out=[0;12];
    let n=c.commit(1,&mut out).unwrap();
    assert_eq!(&out[..n],"倪".as_bytes());
    assert_eq!(c.composition(),"hao");
    assert_eq!(c.candidates()[0],"好");
}

#[test]
fn last_page_does_not_wrap_or_select_a_blank_cell() {
    let mut c=PinyinComposer::new();
    type_text(&mut c,"shi");
    for _ in 0..35 {navigate(&mut c,Key::ArrowRight);}
    assert_eq!(c.candidates().last(),Some(&"鲺"));
    let mut out=[0;8];
    assert_eq!(c.commit(4,&mut out),Err(InputError::InvalidCandidate));
    navigate(&mut c,Key::Home);
    assert_eq!(c.candidates()[0],"是");
}
