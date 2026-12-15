use aios::shell::{parse_command, Command, ParseError, ShellLineEditor, MAX_HISTORY, MAX_LINE_BYTES};

#[test]
fn editor_inserts_unicode_at_character_boundaries() {
    let mut editor = ShellLineEditor::new();
    editor.insert('你').unwrap();
    editor.insert('好').unwrap();
    editor.left();
    editor.insert('啊').unwrap();

    assert_eq!(editor.line(), "你啊好");
    assert_eq!(editor.cursor_byte(), "你啊".len());
}

#[test]
fn editor_supports_home_end_backspace_and_delete() {
    let mut editor = ShellLineEditor::new();
    for ch in "abcdef".chars() {
        editor.insert(ch).unwrap();
    }

    editor.home();
    editor.delete();
    editor.end();
    editor.backspace();
    assert_eq!(editor.line(), "bcde");

    editor.home();
    editor.backspace();
    assert_eq!(editor.line(), "bcde");
}

#[test]
fn editor_escape_clears_line_and_returns_cursor_to_start() {
    let mut editor = ShellLineEditor::new();
    for ch in "task run echo:hello".chars() {
        editor.insert(ch).unwrap();
    }
    editor.left();
    editor.clear();

    assert_eq!(editor.line(), "");
    assert_eq!(editor.cursor_byte(), 0);
}

#[test]
fn editor_rejects_line_overflow_without_truncating() {
    let mut editor = ShellLineEditor::new();
    for _ in 0..MAX_LINE_BYTES {
        editor.insert('a').unwrap();
    }
    assert!(editor.insert('b').is_err());
    assert_eq!(editor.line().len(), MAX_LINE_BYTES);
    assert_eq!(editor.line(), "a".repeat(MAX_LINE_BYTES));
}

#[test]
fn overflowed_line_cannot_be_submitted_as_a_truncated_command() {
    let mut editor = ShellLineEditor::new();
    for ch in "task run echo:".chars() {
        editor.insert(ch).unwrap();
    }
    while editor.line().len() < MAX_LINE_BYTES {
        editor.insert('a').unwrap();
    }
    assert_eq!(editor.insert('b'), Err(aios::shell::EditError::LineTooLong));
    assert_eq!(editor.submit(), Err(aios::shell::EditError::LineTooLong));
    assert_eq!(editor.line(), "");
    assert!(!editor.history_up());
    for ch in "help".chars() {
        editor.insert(ch).unwrap();
    }
    assert_eq!(editor.submit().unwrap().as_str(), "help");
}

#[test]
fn history_wraps_and_down_restores_the_unsubmitted_draft() {
    let mut editor = ShellLineEditor::new();
    for index in 0..(MAX_HISTORY + 3) {
        for ch in format!("cmd{index}").chars() {
            editor.insert(ch).unwrap();
        }
        editor.submit().unwrap();
    }

    for index in (3..MAX_HISTORY + 3).rev() {
        assert!(editor.history_up());
        assert_eq!(editor.line(), format!("cmd{index}"));
    }
    assert!(!editor.history_up());

    for _ in 0..MAX_HISTORY {
        assert!(editor.history_down());
    }
    assert_eq!(editor.line(), "");

    for ch in "draft".chars() {
        editor.insert(ch).unwrap();
    }
    assert!(editor.history_up());
    assert_eq!(editor.line(), format!("cmd{}", MAX_HISTORY + 2));
    assert!(editor.history_down());
    assert_eq!(editor.line(), "draft");
}

#[test]
fn parser_accepts_local_shell_commands() {
    assert_eq!(parse_command(b"help"), Ok(Command::Help));
    assert_eq!(parse_command(b"clear"), Ok(Command::Clear));
    assert_eq!(parse_command(b"history"), Ok(Command::History));
    assert_eq!(parse_command(b"gui"), Ok(Command::ShowGui));
    assert_eq!(parse_command(b"apps list"), Ok(Command::AppsList));
    assert_eq!(parse_command(b"tasks list"), Ok(Command::TasksList));
    assert_eq!(parse_command(b"task show 42"), Ok(Command::TaskShow(42)));
    assert_eq!(parse_command(b"task approve 42"), Ok(Command::TaskApprove(42)));
    assert_eq!(parse_command(b"task cancel 42"), Ok(Command::TaskCancel(42)));
}

#[test]
fn parser_preserves_task_request_tail_bytes() {
    assert_eq!(
        parse_command("task run echo:你好  world".as_bytes()),
        Ok(Command::TaskRun("echo:你好  world"))
    );
}

#[test]
fn parser_accepts_quoted_export_name_and_escaped_quote() {
    match parse_command(br#"task export 7 "final \"draft\".md""#).unwrap() {
        Command::TaskExport { handle, name } => {
            assert_eq!(handle, 7);
            assert_eq!(name.as_str(), "final \"draft\".md");
        }
        command => panic!("unexpected command: {command:?}"),
    }

    match parse_command(b"task export 8 'report final.md'").unwrap() {
        Command::TaskExport { handle, name } => {
            assert_eq!(handle, 8);
            assert_eq!(name.as_str(), "report final.md");
        }
        command => panic!("unexpected command: {command:?}"),
    }
}

#[test]
fn parser_rejects_invalid_utf8_unknown_and_posix_operators() {
    assert_eq!(parse_command(&[0xff]), Err(ParseError::InvalidUtf8));
    assert_eq!(parse_command(b"unknown command"), Err(ParseError::UnknownCommand));
    assert_eq!(parse_command(b"echo hi | cat"), Err(ParseError::UnknownCommand));
    assert_eq!(parse_command(b"task run echo:hi\nclear"), Err(ParseError::InvalidControl));
}

#[test]
fn parser_rejects_malformed_or_oversized_commands() {
    assert_eq!(
        parse_command(br#"task export 7 "unterminated"#),
        Err(ParseError::MalformedQuotes)
    );
    assert_eq!(parse_command(b"task show nope"), Err(ParseError::InvalidHandle));
    assert_eq!(parse_command(b"task show 0"), Err(ParseError::InvalidHandle));
    assert_eq!(parse_command(b"apps list extra"), Err(ParseError::UnexpectedArgument));
    assert_eq!(parse_command(b"task export 7 ''"), Err(ParseError::InvalidExportName));
    assert_eq!(parse_command(b"task export 7 ../outside"), Err(ParseError::InvalidExportName));
    assert_eq!(parse_command(&vec![b'a'; MAX_LINE_BYTES + 1]), Err(ParseError::LineTooLong));
}


#[test]
fn desktop_commands_accept_common_case_and_short_forms() {
    assert_eq!(parse_command(b"Help"), Ok(Command::Help));
    assert_eq!(parse_command(b"APPS"), Ok(Command::AppsList));
    assert_eq!(parse_command(b"tasks"), Ok(Command::TasksList));
    assert_eq!(parse_command(b"Task List"), Ok(Command::TasksList));
    assert_eq!(parse_command(b"TASK RUN echo:Hello"), Ok(Command::TaskRun("echo:Hello")));
    assert!(parse_command(b"task export 2 01234567890123456789012345678901").is_err());
}

#[test]
fn folders_are_never_parsed_as_files_named_jia() {
    use aios::shell::{file_request, parse_command, Command};
    for (q,expected) in [
        ("创建一个文件夹","新建文件夹"), ("请帮我新建个文件夹叫资料","资料"),
        ("创建一个名为项目的文件夹","项目"), ("mkdir Work","Work"), ("新建目录 记录","记录"),
    ] {
        let Command::MakeDir(name)=parse_command(q.as_bytes()).unwrap() else {panic!("{q}")};
        assert_eq!(name.as_str(),expected);
    }
    for q in ["pwd","执行 pwd","当前目录","查看当前工作目录","我想知道当前路径是什么？"] {
        assert_eq!(parse_command(q.as_bytes()),Ok(Command::Pwd));
    }
    for q in ["mkdir ../x","不要创建文件夹","创建文件夹的命令是什么？","把创建文件夹翻译成英文","mkdir @","mkdir .."] {
        assert!(!matches!(file_request(q),Some(Ok(_))),"{q}");
    }
}

#[test]
fn workspace_directory_boundaries_and_projection() {
    use aios::shell::workspace_path::Path;
    let root=Path::ROOT;
    let p=root.resolve("资料/项目").unwrap();
    assert_eq!(p.text(),"/资料/项目");
    assert_eq!(p.resolve("..").unwrap().text(),"/资料");
    assert_eq!(p.resolve("/").unwrap(),root);
    assert_eq!(root.resolve("..").unwrap(),root);
    assert_eq!(root.visible("/资料/项目/@"),Some("资料/"));
    assert_eq!(p.visible("/资料/项目/@"),None);
    assert_eq!(p.visible("/资料/项目/a.txt"),Some("a.txt"));
    assert_eq!(p.visible("/资料/项目2/b"),None);
    assert_eq!(p.visible("/other"),None);
    assert!(root.resolve("@").is_none());
    assert!(root.child(&"字".repeat(11)).is_none());
    assert!(root.child(&"x".repeat(31)).unwrap().child("b").is_none());
}

#[test]
fn file_requests_accept_only_bounded_leaf_names() {
    for line in ["ls","cat notes.txt","touch demo.txt","create 记录.txt Hello AIOS",
        "Can you help me create a file?", "Please create a file named Notes.txt",
        "帮我创建一个文件","新建文件 测试.txt"] {
        assert!(parse_command(line.as_bytes()).is_ok(),"{line}");
    }
    for line in ["create ../a", "touch /path", "create a file named ../report",
        "create a file and delete it", "do not create a file","cat ..","create ."] {
        assert!(parse_command(line.as_bytes()).is_err(),"{line}");
    }
}
