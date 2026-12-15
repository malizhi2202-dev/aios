//! Bounded AIOS-native interactive shell primitives.
//!
//! This module edits and parses guest commands only. It never executes a
//! command or grants a caller authority; dispatch belongs to the workbench
//! supervisor boundary.

#[path = "workspace_path.rs"]
pub mod workspace_path;

pub const MAX_LINE_BYTES: usize = 256;
pub const MAX_HISTORY: usize = 16;
pub const MAX_ARGUMENT_BYTES: usize = 96;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EditError {
    LineTooLong,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SubmittedLine {
    bytes: [u8; MAX_LINE_BYTES],
    len: u16,
}

impl SubmittedLine {
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or("")
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Fixed-capacity UTF-8 line editor with bounded in-memory history.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ShellLineEditor {
    line: [u8; MAX_LINE_BYTES],
    len: usize,
    cursor: usize,
    overflowed: bool,
    history: [[u8; MAX_LINE_BYTES]; MAX_HISTORY],
    history_len: [u16; MAX_HISTORY],
    history_count: usize,
    history_next: usize,
    history_view: Option<usize>,
    draft: [u8; MAX_LINE_BYTES],
    draft_len: u16,
}

impl ShellLineEditor {
    pub const fn new() -> Self {
        Self {
            line: [0; MAX_LINE_BYTES],
            len: 0,
            cursor: 0,
            overflowed: false,
            history: [[0; MAX_LINE_BYTES]; MAX_HISTORY],
            history_len: [0; MAX_HISTORY],
            history_count: 0,
            history_next: 0,
            history_view: None,
            draft: [0; MAX_LINE_BYTES],
            draft_len: 0,
        }
    }

    pub fn line(&self) -> &str {
        core::str::from_utf8(&self.line[..self.len]).unwrap_or("")
    }

    pub const fn cursor_byte(&self) -> usize {
        self.cursor
    }

    pub fn insert(&mut self, ch: char) -> Result<(), EditError> {
        let mut encoded = [0; 4];
        let character = ch.encode_utf8(&mut encoded).as_bytes();
        if self.overflowed || self.len + character.len() > MAX_LINE_BYTES {
            self.overflowed = true;
            return Err(EditError::LineTooLong);
        }
        self.detach_history_view();
        self.line
            .copy_within(self.cursor..self.len, self.cursor + character.len());
        self.line[self.cursor..self.cursor + character.len()].copy_from_slice(character);
        self.cursor += character.len();
        self.len += character.len();
        Ok(())
    }

    pub fn left(&mut self) {
        self.detach_history_view();
        if self.cursor != 0 {
            self.cursor = self.line()[..self.cursor]
                .char_indices()
                .next_back()
                .map(|(index, _)| index)
                .unwrap_or(0);
        }
    }

    pub fn right(&mut self) {
        self.detach_history_view();
        if self.cursor < self.len {
            self.cursor += self.line()[self.cursor..self.len]
                .chars()
                .next()
                .map(char::len_utf8)
                .unwrap_or(0);
        }
    }

    pub fn home(&mut self) {
        self.detach_history_view();
        self.cursor = 0;
    }

    pub fn end(&mut self) {
        self.detach_history_view();
        self.cursor = self.len;
    }

    pub fn backspace(&mut self) {
        self.detach_history_view();
        if self.cursor == 0 {
            return;
        }
        let previous = self.line()[..self.cursor]
            .char_indices()
            .next_back()
            .map(|(index, _)| index)
            .unwrap_or(0);
        self.remove_range(previous, self.cursor);
        self.cursor = previous;
    }

    pub fn delete(&mut self) {
        self.detach_history_view();
        if self.cursor >= self.len {
            return;
        }
        let next = self.cursor
            + self.line()[self.cursor..self.len]
                .chars()
                .next()
                .map(char::len_utf8)
                .unwrap_or(0);
        self.remove_range(self.cursor, next);
    }

    pub fn clear(&mut self) {
        self.len = 0;
        self.cursor = 0;
        self.overflowed = false;
        self.history_view = None;
        self.draft_len = 0;
    }

    /// Wipe an expired session without constructing a second editor on the guest stack.
    pub fn reset(&mut self) {
        self.clear();
        self.line.fill(0);
        self.draft.fill(0);
        self.history.fill([0;MAX_LINE_BYTES]);
        self.history_len.fill(0);
        self.history_count=0;
        self.history_next=0;
    }

    /// Retain the editable draft until its destination accepts it.
    pub fn pending(&mut self) -> Result<SubmittedLine, EditError> {
        if self.overflowed {
            self.clear();
            return Err(EditError::LineTooLong);
        }
        Ok(SubmittedLine { bytes:self.line, len:self.len as u16 })
    }

    /// Save and clear the current line, returning an owned fixed-size copy.
    pub fn submit(&mut self) -> Result<SubmittedLine, EditError> {
        let submitted=self.pending()?;
        if self.len != 0 {
            let previous = if self.history_count == 0 {
                None
            } else {
                let index = (self.history_next + MAX_HISTORY - 1) % MAX_HISTORY;
                Some(&self.history[index][..self.history_len[index] as usize])
            };
            if previous != Some(&self.line[..self.len]) {
                self.history[self.history_next][..self.len].copy_from_slice(&self.line[..self.len]);
                self.history_len[self.history_next] = self.len as u16;
                self.history_next = (self.history_next + 1) % MAX_HISTORY;
                self.history_count = (self.history_count + 1).min(MAX_HISTORY);
            }
        }
        self.clear();
        Ok(submitted)
    }

    pub fn recent(&self, age: usize) -> Option<&str> {
        if age >= self.history_count { return None; }
        let i = (self.history_next + MAX_HISTORY - 1 - age) % MAX_HISTORY;
        core::str::from_utf8(&self.history[i][..self.history_len[i] as usize]).ok()
    }

    /// Replace the current line with the next older history entry.
    pub fn history_up(&mut self) -> bool {
        if self.history_count == 0 {
            return false;
        }
        let offset = match self.history_view {
            None => {
                self.draft[..self.len].copy_from_slice(&self.line[..self.len]);
                self.draft_len = self.len as u16;
                0
            }
            Some(offset) if offset + 1 < self.history_count => offset + 1,
            Some(_) => return false,
        };
        self.history_view = Some(offset);
        self.load_history(offset);
        true
    }

    /// Replace the current line with the next newer history entry or draft.
    pub fn history_down(&mut self) -> bool {
        let Some(offset) = self.history_view else {
            return false;
        };
        if offset == 0 {
            self.line[..self.draft_len as usize]
                .copy_from_slice(&self.draft[..self.draft_len as usize]);
            self.len = self.draft_len as usize;
            self.cursor = self.len;
            self.history_view = None;
        } else {
            self.history_view = Some(offset - 1);
            self.load_history(offset - 1);
        }
        true
    }

    fn load_history(&mut self, offset: usize) {
        let index = (self.history_next + MAX_HISTORY - 1 - offset) % MAX_HISTORY;
        let len = self.history_len[index] as usize;
        self.line[..len].copy_from_slice(&self.history[index][..len]);
        self.len = len;
        self.cursor = len;
    }

    fn detach_history_view(&mut self) {
        if self.history_view.take().is_some() {
            self.draft[..self.len].copy_from_slice(&self.line[..self.len]);
            self.draft_len = self.len as u16;
        }
    }

    fn remove_range(&mut self, start: usize, end: usize) {
        self.line.copy_within(end..self.len, start);
        self.len -= end - start;
    }
}

impl Default for ShellLineEditor {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Argument {
    bytes: [u8; MAX_ARGUMENT_BYTES],
    len: u8,
}

impl Argument {
    const fn empty() -> Self {
        Self {
            bytes: [0; MAX_ARGUMENT_BYTES],
            len: 0,
        }
    }

    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or("")
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Command<'a> {
    Help,
    Clear,
    History,
    ShowGui,
    FilesList,
    Pwd,
    ChangeDir(Argument),
    MakeDir(Argument),
    Cat(Argument),
    Create { name:Argument, content:&'a str },
    AppsList,
    TasksList,
    TaskShow(u64),
    TaskRun(&'a str),
    TaskApprove(u64),
    TaskCancel(u64),
    TaskExport { handle: u64, name: Argument },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParseError {
    Empty,
    InvalidUtf8,
    InvalidControl,
    LineTooLong,
    UnknownCommand,
    MalformedQuotes,
    MissingArgument,
    InvalidHandle,
    InvalidExportName,
    ArgumentTooLong,
    UnexpectedArgument,
}

/// Parse one bounded AIOS-native command without performing side effects.
pub fn parse_command(input: &[u8]) -> Result<Command<'_>, ParseError> {
    if input.len() > MAX_LINE_BYTES {
        return Err(ParseError::LineTooLong);
    }
    let line = core::str::from_utf8(input).map_err(|_| ParseError::InvalidUtf8)?;
    if input.iter().any(|byte| *byte < 0x20 && *byte != b'\t') {
        return Err(ParseError::InvalidControl);
    }
    let mut cursor = 0;
    if let Some(result)=file_request(line.trim()){return result;}
    let mut first = read_argument(input, &mut cursor)?;
    first.bytes.make_ascii_lowercase();
    let command = first.as_str();
    match command {
        "ls" | "files" => finish(input,cursor,Command::FilesList),
        "cat" => {
            let name=read_argument(input,&mut cursor)?;
            check_name(name.as_str())?;
            finish(input,cursor,Command::Cat(name))
        }
        "help" | "?" => finish(input, cursor, Command::Help),
        "clear" => finish(input, cursor, Command::Clear),
        "history" => finish(input, cursor, Command::History),
        "gui" => finish(input, cursor, Command::ShowGui),
        "apps" => {
            if line[cursor..].trim().is_empty(){return Ok(Command::AppsList);}
            let subcommand = read_argument(input, &mut cursor)?;
            if !subcommand.as_str().eq_ignore_ascii_case("list") {
                return Err(ParseError::UnknownCommand);
            }
            finish(input, cursor, Command::AppsList)
        }
        "tasks" => {
            if line[cursor..].trim().is_empty(){return Ok(Command::TasksList);}
            let subcommand = read_argument(input, &mut cursor)?;
            if !subcommand.as_str().eq_ignore_ascii_case("list") {
                return Err(ParseError::UnknownCommand);
            }
            finish(input, cursor, Command::TasksList)
        }
        "task" => {
            if line[cursor..].trim().is_empty(){return Ok(Command::TasksList);}
            let mut operation = read_argument(input, &mut cursor)?;
            operation.bytes.make_ascii_lowercase();
            match operation.as_str() {
                "list" => finish(input,cursor,Command::TasksList),
                "run" => {
                    skip_spaces(input, &mut cursor);
                    if cursor == input.len() {
                        return Err(ParseError::MissingArgument);
                    }
                    Ok(Command::TaskRun(&line[cursor..]))
                }
                "show" | "approve" | "cancel" | "export" => {
                    let handle_argument = read_argument(input, &mut cursor)?;
                    let handle = parse_handle(handle_argument.as_str())?;
                    match operation.as_str() {
                        "show" => finish(input, cursor, Command::TaskShow(handle)),
                        "approve" => finish(input, cursor, Command::TaskApprove(handle)),
                        "cancel" => finish(input, cursor, Command::TaskCancel(handle)),
                        "export" => {
                            let name = read_argument(input, &mut cursor)?;
                            let filename = name.as_str();
                            if filename.len()>31 || filename.is_empty()
                                || filename == "."
                                || filename == ".."
                                || filename.contains('/')
                                || filename.contains('\\')
                            {
                                return Err(ParseError::InvalidExportName);
                            }
                            finish(input, cursor, Command::TaskExport { handle, name })
                        }
                        _ => Err(ParseError::UnknownCommand),
                    }
                }
                _ => Err(ParseError::UnknownCommand),
            }
        }
        _ => Err(ParseError::UnknownCommand),
    }
}

fn finish<'a>(
    input: &[u8],
    cursor: usize,
    command: Command<'a>,
) -> Result<Command<'a>, ParseError> {
    let mut cursor = cursor;
    skip_spaces(input, &mut cursor);
    if cursor == input.len() {
        Ok(command)
    } else {
        Err(ParseError::UnexpectedArgument)
    }
}

fn parse_handle(value: &str) -> Result<u64, ParseError> {
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(ParseError::InvalidHandle);
    }
    let handle = value.parse::<u64>().map_err(|_| ParseError::InvalidHandle)?;
    if handle == 0 {
        Err(ParseError::InvalidHandle)
    } else {
        Ok(handle)
    }
}

fn read_argument(input: &[u8], cursor: &mut usize) -> Result<Argument, ParseError> {
    skip_spaces(input, cursor);
    if *cursor >= input.len() {
        return Err(ParseError::MissingArgument);
    }

    let mut argument = Argument::empty();
    let mut length = 0usize;
    let quote = match input[*cursor] {
        b'\'' | b'"' => {
            let quote = input[*cursor];
            *cursor += 1;
            Some(quote)
        }
        _ => None,
    };

    if let Some(quote) = quote {
        let mut closed = false;
        while *cursor < input.len() {
            let byte = input[*cursor];
            *cursor += 1;
            if byte == quote {
                closed = true;
                break;
            }
            let decoded = if byte == b'\\' && *cursor < input.len() {
                let escaped = input[*cursor];
                if escaped == quote || escaped == b'\\' {
                    *cursor += 1;
                    escaped
                } else {
                    byte
                }
            } else {
                byte
            };
            push_argument_byte(&mut argument, &mut length, decoded)?;
        }
        if !closed {
            return Err(ParseError::MalformedQuotes);
        }
        if *cursor < input.len() && !input[*cursor].is_ascii_whitespace() {
            return Err(ParseError::MalformedQuotes);
        }
    } else {
        while *cursor < input.len() && !input[*cursor].is_ascii_whitespace() {
            let byte = input[*cursor];
            *cursor += 1;
            if byte == b'\'' || byte == b'"' {
                return Err(ParseError::MalformedQuotes);
            }
            push_argument_byte(&mut argument, &mut length, byte)?;
        }
    }
    argument.len = length as u8;
    if core::str::from_utf8(&argument.bytes[..length]).is_err() {
        return Err(ParseError::InvalidUtf8);
    }
    Ok(argument)
}

fn push_argument_byte(
    argument: &mut Argument,
    length: &mut usize,
    byte: u8,
) -> Result<(), ParseError> {
    if *length == MAX_ARGUMENT_BYTES {
        return Err(ParseError::ArgumentTooLong);
    }
    argument.bytes[*length] = byte;
    *length += 1;
    Ok(())
}

fn skip_spaces(input: &[u8], cursor: &mut usize) {
    while *cursor < input.len() && input[*cursor].is_ascii_whitespace() {
        *cursor += 1;
    }
}

fn check_name(name:&str)->Result<(),ParseError>{
    if name.is_empty() || name.len()>31 || matches!(name,"."|"..")
        || name.chars().any(|ch| !(ch.is_alphanumeric()||matches!(ch,'.'|'_'|'-'))) {
        return Err(ParseError::InvalidExportName);
    }
    Ok(())
}

fn eat<'a>(s:&'a str, prefix:&str)->Option<&'a str>{
    let (a,b)=s.split_at_checked(prefix.len())?;
    (a.eq_ignore_ascii_case(prefix) && (b.is_empty()||b.starts_with(' ')||!prefix.is_ascii()))
        .then_some(b.trim_start())
}

fn argument(s: &str) -> Result<Argument, ParseError> {
    if s.is_empty() { return Err(ParseError::MissingArgument); }
    if s.len() > MAX_ARGUMENT_BYTES { return Err(ParseError::ArgumentTooLong); }
    let mut arg = Argument::empty();
    arg.bytes[..s.len()].copy_from_slice(s.as_bytes());
    arg.len = s.len() as u8;
    Ok(arg)
}

fn directory_request(line: &str) -> Option<Result<Command<'_>, ParseError>> {
    let text = line.trim_end_matches(['。','！','!']).trim_end();
    let cmd = ["麻烦帮我","请帮我","你能不能帮我","你能帮我","能不能帮我","可以帮我","帮我","请","麻烦","我想要","我想","please"]
        .iter().find_map(|p| eat(text,p)).unwrap_or(text);
    let cmd = ["执行一下","运行一下","执行命令","执行","运行"].iter()
        .find_map(|p| eat(cmd,p)).unwrap_or(cmd).trim_start_matches(['：',':']).trim();
    let query = cmd.trim_end_matches(['？','?']).trim();
    let q = ["告诉我","显示一下","查看一下","查看","看看","看到","知道","查询","显示","看下","看","列出"]
        .iter().find_map(|p| eat(query,p)).unwrap_or(query);
    if q.eq_ignore_ascii_case("pwd") || ["当前目录","当前路径","当前工作目录","所在目录","工作目录","现在的目录","我在哪个目录","我现在在哪个目录"]
        .iter().any(|k| q.strip_prefix(k).is_some_and(|r| matches!(r.trim(),""|"是什么"|"在哪"|"在哪里"|"是多少"|"的路径"|"是什么路径"|"路径"))) {
        return Some(Ok(Command::Pwd));
    }
    if q.eq_ignore_ascii_case("ls") || q.eq_ignore_ascii_case("dir") ||
       matches!(q,"当前目录的文件"|"当前目录下的文件"|"当前目录下有什么"|"当前目录有哪些文件"|"当前目录下有哪些文件"|"目录内容"|"当前目录内容"|"所有文件"|"目录里的文件"|"文件夹内容") {
        return Some(Ok(Command::FilesList));
    }
    if let Some(name) = ["cat","读取文件","查看文件内容"].iter().find_map(|p| eat(cmd,p)) {
        if name.is_empty() && !cmd.eq_ignore_ascii_case("cat") { return None; }
        return Some(check_name(name).and_then(|_|argument(name)).map(Command::Cat))
    }
    let cd = ["cd","进入文件夹","打开文件夹","切换到目录","进入目录","切换目录","打开目录"]
        .iter().find_map(|p| eat(cmd,p));
    let dest = match cmd {
        "返回上级目录"|"上一级目录"|"回到上一级"|"返回上一级"|"上级目录" => Some(".."),
        "回到根目录"|"返回根目录"|"进入根目录"|"cd" => Some("/"),
        _ => cd,
    };
    if let Some(path)=dest {
        if path.is_empty() && !cmd.eq_ignore_ascii_case("cd") { return None; }
        return Some(argument(if path.is_empty(){"/"}else{path}).map(Command::ChangeDir));
    }
    if let Some(name) = eat(cmd,"mkdir") {
        return Some(check_name(name).and_then(|_|argument(name)).map(Command::MakeDir));
    }
    let rest = ["创建","新建","建立","建"].iter().find_map(|p|eat(cmd,p))?;
    let spec = ["一个","个"].iter().find_map(|p|eat(rest,p)).unwrap_or(rest);
    let name = if let Some(suffix) = ["文件夹","目录"].iter().find_map(|p|eat(spec,p)) {
        if ["的","怎么","如何","会不会","需要","用什么","吗？"].iter().any(|k|suffix.starts_with(k)){
            return None;
        }
        ["名为","名字叫","名称为","命名为","叫做","叫","为","：",":"].iter().find_map(|p|eat(suffix,p))
            .unwrap_or(if suffix.is_empty(){"新建文件夹"}else{suffix})
    } else {
        let named = spec.strip_suffix("文件夹").or_else(||spec.strip_suffix("目录"))?.trim_end_matches('的').trim();
        ["名为","叫做","叫"].iter().find_map(|p|eat(named,p)).unwrap_or(named)
    };
    let name = name.trim_matches(['“','”','"','「','」']).trim();
    Some(check_name(name).and_then(|_|argument(name)).map(Command::MakeDir))
}

/// Only user text is parsed. Returned plans are inert until the UI confirms.
pub fn file_request(line:&str)->Option<Result<Command<'_>,ParseError>> {
    let line=line.trim();
    if let Some(result) = directory_request(line) { return Some(result); }
    if line.contains("文件夹") && !line.is_ascii() && !line.starts_with("create ") && !line.starts_with("touch ") { return None; }
    let english=["can you please help me","could you help me","can you help me","can you please",
        "could you please","can you","could you","please help me","help me","please"]
        .iter().find_map(|p|eat(line,p)).unwrap_or(line);
    let zh=["你能不能帮我","你能帮我","可以帮我","请帮我","帮我","请"]
        .iter().find_map(|p|eat(line,p)).unwrap_or(line);
    // An explanation request cannot name a file for the confirmation dialog.
    if ["创建文件","新建文件","创建一个文件","新建一个文件"].iter()
        .filter_map(|p| zh.strip_prefix(p))
        .any(|s| ["的命令","的指令","的语法","的格式","怎么","如何","会不会","需要什么","用什么"]
            .iter().any(|v| s.trim_start().starts_with(*v))) {
        return None;
    }
    let plan=if let Some(s)=["创建一个文件","新建一个文件","创建文件","新建文件"].iter().find_map(|p|eat(zh,p)){
        s.trim_end_matches(['。','？','?']).trim_end_matches('吗')
    } else if let Some(s)=["create a new text file","create a text file","create a new file",
            "create a file","create file","make a file","make a new file"].iter().find_map(|p|eat(english.trim_end_matches(['?','!','.']),p)) {
        let rest=s.trim_end_matches(['?','.','!']).trim_end();
        let rest=if rest.eq_ignore_ascii_case("for me"){""}else{rest};
        let name=eat(rest,"named").or_else(||eat(rest,"called")).unwrap_or(rest);
        if !rest.is_empty() && name.is_empty(){return Some(Err(ParseError::MissingArgument));}
        name
    }else if let Some(s)=eat(line,"create").or_else(||eat(line,"touch")){
        if s.is_empty(){return Some(Err(ParseError::MissingArgument));}
        let (name,content)=s.split_once(' ').unwrap_or((s,""));
        return Some(create(name,content.trim_start()));
    }else{return None;};
    Some(create(if plan.is_empty(){"note.txt"}else{plan},""))
}
fn create<'a>(filename:&str,content:&'a str)->Result<Command<'a>,ParseError>{
    check_name(filename)?;
    if content.len()>96 || content.chars().any(char::is_control){return Err(ParseError::ArgumentTooLong);}
    let mut name=Argument::empty();
    name.bytes[..filename.len()].copy_from_slice(filename.as_bytes());
    name.len=filename.len() as u8;
    Ok(Command::Create{name,content})
}
