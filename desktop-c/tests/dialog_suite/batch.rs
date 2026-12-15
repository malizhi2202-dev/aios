// Only linked in a staging copy. Uses the existing stage/count/value serial ABI.
fn qa_text(tag: u64, bytes: &[u8]) {
    syscall(72, tag, bytes.len() as u64, 0, 0, 0);
    for chunk in bytes.chunks(16) {
        let mut data = [0u8; 16];
        data[..chunk.len()].copy_from_slice(chunk);
        syscall(72, 84, u64::from_le_bytes(data[..8].try_into().unwrap()),
            u64::from_le_bytes(data[8..].try_into().unwrap()), 0, 0);
    }
}

fn qa_click(x:i16,y:i16) {
    for b in [129,128] {
        process_event(InputEvent{key:Key::Pointer(x,y,b),pressed:true,unicode:None,modifiers:Modifiers::default()});
    }
}

#[inline(never)]
fn qa_run() {
    if !client().big_model { return; }
    for (idx, row) in include_str!("questions.txt").lines().enumerate() {
        let (group, q) = row.split_once('|').unwrap();
        if group != "next" && group != "new" {
            // Explicit single-operation fixtures. Discard only pending test drafts.
            if client().review.is_some(){local_files::decide(false);}
            let c=client();
            c.minimized=true;
            c.maximized=false;
            c.app_maximized=false;
            c.split_panel=None;
            c.open_apps=0;
            c.help=false;
            c.active_editor().clear();
        }
        if group != "next" {
            client().reset_chat("");
            client().input_mut().pinyin = false;
        }
        match group {
            "desktop"=>client().panel=Panel::Desktop,
            "terminal"=>qa_click(565,730),
            "chat"=>client().open_panel(Panel::Chat),
            g if g.starts_with("panel")=>{
                let n=(g.as_bytes()[5]-b'0') as i16;
                qa_click(490+66*if n==1{0}else{n},730);
            }
            _=>{}
        }
        syscall(72, 80, idx as u64 + 1, q.len() as u64, 0, 0);
        if group!="next" && group!="new" {
            let c=client();
            syscall(72,90,c.panel as u64 | ((c.mode==Mode::Terminal) as u64)<<8,c.open_apps as u64,0,0);
        }
        if let Some(xy)=q.strip_prefix("@click ") {
            let (x,y)=xy.split_once(' ').unwrap();
            qa_click(x.parse().unwrap(),y.parse().unwrap());
        } else if let Some(name) = q.strip_prefix('@') {
            let key = match name {
                "esc" => Key::Escape,
                "tab" => Key::Tab,
                "up" => Key::ArrowUp,
                "down" => Key::ArrowDown,
                "back" => Key::ArrowLeft,
                "next" => Key::ArrowRight,
                "space" => Key::Ascii(b' '),
                _ => Key::Ascii(name.as_bytes()[0]),
            };
            process_event(InputEvent {
                key, pressed: true, unicode: None,
                modifiers: Modifiers { control: !matches!(name,"esc"|"tab"), ..Modifiers::default() },
            });
        } else if client().review.is_none() {
            let editor = client().active_editor();
            editor.clear();
            for ch in q.chars() { editor.insert(ch).unwrap(); }
            apply_edit_event(InputEvent {
                key: Key::Enter, pressed: true, modifiers: Modifiers::default(), unicode: None,
            });
        }
        let pending = client().pending_model;
        if pending { model_ui::run(); }
        draw_screen();
        let c = client();
        if q == "@back" || q == "@next" {
            qa_text(81, c.dialog.question().as_bytes());
        } else if !pending {
            qa_text(81, &c.status[..c.status_len]);
        } else if c.pending_from_terminal || c.mode == Mode::Terminal && !c.shell_reply[..c.shell_reply_len].is_empty() {
            qa_text(81, &c.shell_reply[..c.shell_reply_len]);
        } else {
            qa_text(81, c.dialog.reply().as_bytes());
        }
        qa_text(82, &c.status[..c.status_len]);
        let state = (c.panel as u64) | ((c.mode == Mode::Terminal) as u64) << 8
            | (c.input().pinyin as u64) << 9 | (pending as u64) << 10
            | (c.review.is_some() as u64) << 11 | (c.help as u64) << 12;
        if let Some(draft)=&c.review {qa_text(91,draft.path.as_str().as_bytes());}
        let win = c.open_apps as u64 | ((c.app_maximized as u64)<<16)
            | ((c.split_panel.map_or(0, |p|p as u64))<<17)
            | ((!c.minimized as u64)<<22) | ((c.maximized as u64)<<23);
        syscall(72, 89, idx as u64 + 1, win, 0, 0);
        syscall(72, 87, c.recycled_count as u64, 0, 0, 0);
        syscall(72, 85, idx as u64 + 1, state, 0, 0);
    }
    syscall(72, 88, 1, 0, 0, 0);
}
