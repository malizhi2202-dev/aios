#![no_std]
#![no_main]

#[path = "../src/shell.rs"]
mod shell;
#[path = "../src/input/mod.rs"]
mod input;
#[path = "../src/audio.rs"]
mod audio;
#[path = "../src/transcription.rs"]
mod transcription;

use core::{
    arch::asm,
    fmt::{self, Write},
    ptr,
};
use input::{InputEvent, InputEventRecord, Key, Modifiers, PinyinComposer};
use shell::{Command, ShellLineEditor};
use audio::Resample48To16;
use transcription::{FixtureTranscriber, Transcriber, TranscriptError};

const UI_DRAW: u64 = 60;
const UI_WAIT_EVENT: u64 = 61;
const UI_SUBMIT_REQUEST: u64 = 62;
const UI_LIST_TASKS: u64 = 63;
const UI_APPROVE: u64 = 64;
const UI_CANCEL: u64 = 65;
const UI_EXPORT_RESULT: u64 = 66;
const UI_AUDIO_START: u64 = 67;
const UI_AUDIO_READ: u64 = 69;
const UI_AUDIO_STOP: u64 = 70;
const UI_READ_RESULT: u64 = 71;
const PACKAGE_BEGIN: u64 = 23;
const PACKAGE_WRITE: u64 = 24;
const PACKAGE_COMMIT: u64 = 25;
const PACKAGE_ENUMERATE: u64 = 28;
const PACKAGE_SOURCE_LEN: u64 = 29;
const PACKAGE_SOURCE_READ: u64 = 30;
const MAX_TASKS: usize = 8;
const MAX_RESULT: usize = 512;
#[cfg(m33_voice_fixture_test)]
const MAX_VOICE_PCM: usize = transcription::MAX_RECORDING_BYTES;
#[cfg(not(m33_voice_fixture_test))]
const MAX_VOICE_PCM: usize = 4096;

#[repr(C)]
#[derive(Clone, Copy)]
struct DrawCommand {
    opcode: u32,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    color: u32,
    text_ptr: u64,
    text_len: u32,
    reserved: u32,
}

impl DrawCommand {
    const EMPTY: Self = Self {
        opcode: 0,
        x: 0,
        y: 0,
        width: 0,
        height: 0,
        color: 0,
        text_ptr: 0,
        text_len: 0,
        reserved: 0,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TaskSummary {
    handle: u64,
    workspace: u64,
    status: u8,
    pending_approval: u8,
    result_len: u16,
}

impl TaskSummary {
    const EMPTY: Self = Self {
        handle: 0,
        workspace: 0,
        status: 6,
        pending_approval: 0,
        result_len: 0,
    };
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Mode {
    Graphic,
    Terminal,
}

#[derive(Clone, Copy, PartialEq)]
#[repr(u8)]
enum Panel { Desktop = 0, Chat = 1, Computer = 2, Files = 3, TaskManager = 4, RecycleBin = 5, Apps = 6, Settings = 7 }

impl Panel {
    const fn bit(self) -> u16 { 1u16 << (self as u8) }
    const fn taskbar_idx(self) -> Option<usize> {
        match self {
            Panel::Desktop => None,
            Panel::Chat => Some(0),
            Panel::Computer => Some(2),
            Panel::Files => Some(3),
            Panel::TaskManager => Some(4),
            Panel::RecycleBin => Some(5),
            Panel::Apps => Some(6),
            Panel::Settings => Some(7),
        }
    }
}

mod sessions;
mod dialog;
mod local_files;
#[cfg(guest_qwen)] #[path = "../src/agent_harness.rs"] mod agent_harness;
#[cfg(guest_qwen)] #[path = "../src/desktop_intent.rs"] mod desktop_intent;
#[cfg(guest_qwen)] #[path = "../src/desktop_calc.rs"] mod desktop_calc;
#[cfg(guest_qwen)] #[path = "../src/guest_info.rs"] mod guest_info;
#[cfg(guest_qwen)] #[path = "../src/aios_cap.rs"] mod aios_cap;
#[cfg(guest_qwen)] mod model_ui;

struct Client {
    cwd:shell::workspace_path::Path,
    review:Option<local_files::Review>, help:bool,
    dialog:dialog::Dialog,
    big_model:bool, pending_model:bool, pending_from_terminal:bool, cancelled:bool,
    panel: Panel,
    split_panel: Option<Panel>,
    open_apps: u16,
    jump_panel: Option<Panel>,
    app_maximized: bool,
    reply_scroll: usize,
    shell_scroll: usize,
    recycled_count: u32,
    shell_reply: [u8; 1024],
    shell_reply_len: usize,
    sessions: sessions::Sessions<{MAX_TASKS+1}>,
    rows: [TextBuffer; 8],
    inset:i32, height:i32,
    pointer: (i32,i32), down: bool, drag: bool, visible: bool,
    origin: (i32,i32), maximized: bool, minimized: bool,
    mode: Mode,
    status: [u8; 320],
    status_len: usize,
    result: [u8; MAX_RESULT],
    result_len: usize,
    recent: [TaskSummary; MAX_TASKS],
    recent_len: usize,
    tasks: [TaskSummary; MAX_TASKS],
    task_count: usize,
    voice_handle: u64,
    voice_rate: u32,
    voice_pcm: [u8; MAX_VOICE_PCM],
    voice_len: usize,
    voice_resampler: Resample48To16,
    voice_hotkey_down: bool,
}

impl Client {
    const fn new() -> Self {
        Self {
            sessions: sessions::Sessions::new(),
            cwd:shell::workspace_path::Path::ROOT,
            review:None, help:false,
            dialog:dialog::Dialog::new(),big_model:false,pending_model:false,pending_from_terminal:false,cancelled:false,panel: Panel::Desktop,
            split_panel: None,
            open_apps: 0,
            jump_panel: None,
            app_maximized: false,
            reply_scroll: 0,
            shell_scroll: 0,
            recycled_count: 0,
            shell_reply: [0; 1024],
            shell_reply_len: 0,
            rows: [TextBuffer::new(); 8],
            inset:0, height:800, pointer:(640,400), down:false, drag:false, visible:false,
            origin:(480,180), maximized:false, minimized:true,
            mode: Mode::Graphic,
            status: [0; 320],
            status_len: 0,
            result: [0; MAX_RESULT],
            result_len: 0,
            recent:[TaskSummary::EMPTY;MAX_TASKS],recent_len:0,
            tasks: [TaskSummary::EMPTY; MAX_TASKS],
            task_count: 0,
            voice_handle: 0,
            voice_rate: 0,
            voice_pcm: [0; MAX_VOICE_PCM],
            voice_len: 0,
            voice_resampler: Resample48To16::new(),
            voice_hotkey_down: false,
        }
    }

    fn set_shell_reply(&mut self, text: &str) {
        let mut n = text.len().min(self.shell_reply.len());
        while n > 0 && !text.is_char_boundary(n) {
            n -= 1;
        }
        self.shell_reply[..n].copy_from_slice(&text.as_bytes()[..n]);
        self.shell_reply_len = n;
        self.shell_scroll = 0;
    }

    fn shell_reply_str(&self) -> &str {
        core::str::from_utf8(&self.shell_reply[..self.shell_reply_len]).unwrap_or("")
    }

    fn set_status(&mut self, text: &str) {
        let length = text.len().min(self.status.len());
        let mut length = length;
        while !text.is_char_boundary(length) {
            length -= 1;
        }
        self.status[..length].copy_from_slice(&text.as_bytes()[..length]);
        self.status_len = length;
    }

    fn set_status_handle(&mut self, prefix: &str, handle: u64) {
        let mut buffer = TextBuffer::new();
        let _ = write!(buffer, "{prefix}{handle}");
        self.set_status(buffer.as_str());
    }

    fn live(&self,t:&TaskSummary)->bool {
        self.tasks[..self.task_count].iter().any(|x|x.handle==t.handle && x.workspace==t.workspace)
    }

    fn update_recent(&mut self) {
        for i in 0..self.task_count {
            let task=self.tasks[i];
            if let Some(old)=self.recent[..self.recent_len].iter_mut().find(|t|t.handle==task.handle && t.workspace==task.workspace) {
                *old=task;
                continue;
            }
            if self.recent_len==MAX_TASKS {
                let Some(index)=self.recent.iter().position(|t|!self.live(t)) else {continue;};
                let old=self.recent[index];
                self.sessions.retire(old.handle,old.workspace);
                self.recent[index..].rotate_left(1);
                self.recent_len-=1;
            }
            self.recent[self.recent_len]=task;
            self.recent_len+=1;
        }
    }

    fn handle(&self)->u64 {self.sessions.current().handle()}

    fn focused(&self, task:&TaskSummary)->bool {
        self.sessions.current().matches(task.handle,task.workspace)
    }

    fn input(&self)->&sessions::Editor {
        let current=self.sessions.current();
        if self.mode==Mode::Graphic {&current.chat} else {&current.shell}
    }

    fn input_mut(&mut self)->&mut sessions::Editor {
        let current=self.sessions.current_mut();
        if self.mode==Mode::Graphic {&mut current.chat} else {&mut current.shell}
    }

    fn active_editor(&mut self)->&mut ShellLineEditor {&mut self.input_mut().line}

}

#[derive(Clone, Copy)]
struct TextBuffer {
    bytes: [u8; 128],
    len: usize,
}

impl TextBuffer {
    const fn new() -> Self {
        Self { bytes: [0; 128], len: 0 }
    }

    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len]).unwrap_or("")
    }
}

impl Write for TextBuffer {
    fn write_str(&mut self, value: &str) -> fmt::Result {
        let remaining = self.bytes.len() - self.len;
        let mut length = value.len().min(remaining);
        while !value.is_char_boundary(length) {
            length -= 1;
        }
        self.bytes[self.len..self.len + length].copy_from_slice(&value.as_bytes()[..length]);
        self.len += length;
        Ok(())
    }
}

static mut CLIENT: Client = Client::new();
static mut EVENT: InputEventRecord = InputEventRecord {
    key_kind: 0,
    key_code: 0,
    flags: 0,
    modifiers: 0,
    unicode: 0,
    reserved: [0; 8],
};

static mut PACKAGE_CHUNK: [u8; 2048] = [0; 2048];
static mut PACKAGE_LIST: [u8; 128] = [0; 128];
#[cfg(m33_voice_fixture_test)]
static mut VOICE_FIXTURE_SEED: u8 = 0;

fn client() -> &'static mut Client {
    unsafe { &mut *ptr::addr_of_mut!(CLIENT) }
}

fn syscall(number: u64, a: u64, b: u64, c: u64, d: u64, e: u64) -> i64 {
    let mut result = number as i64;
    unsafe {
        asm!(
            "int 0x80",
            inlateout("rax") result,
            in("rdi") a,
            in("rsi") b,
            in("rdx") c,
            in("r10") d,
            in("r8") e,
            // Task file calls use the final operand for read offset or exclusive creation.
            in("r9") u64::from(number==42 && a==18),
        );
    }
    result
}

fn start_voice() {
    if client().voice_handle != 0 { return; }
    let mut rate = 0u32;
    let handle = syscall(UI_AUDIO_START, (&mut rate as *mut u32) as u64, 0, 0, 0, 0);
    let state = client();
    if handle <= 0 {
        state.set_status(if handle == -19 { "虚拟麦克风不可用" } else { "无法启动麦克风" });
        return;
    }
    if rate != 16_000 && rate != 48_000 {
        let _ = syscall(UI_AUDIO_STOP, handle as u64, 0, 0, 0, 0);
        state.set_status("暂不支持此采样率");
        return;
    }
    state.voice_handle = handle as u64;
    state.voice_rate = rate;
    state.voice_len = 0;
    state.voice_resampler = Resample48To16::new();
    state.set_status("录音中，最长 10 秒。按回车结束，Ctrl + X 取消");
}

fn cancel_voice() {
    let state = client();
    if state.voice_handle == 0 { return; }
    let _ = syscall(UI_AUDIO_STOP, state.voice_handle, 0, 0, 0, 0);
    state.voice_pcm[..state.voice_len].fill(0);
    state.voice_len = 0;
    state.voice_handle = 0;
    state.voice_rate = 0;
    state.set_status("已取消录音");
}

fn stop_voice() {
    let state = client();
    if state.voice_handle == 0 { return; }
    let result = syscall(UI_AUDIO_STOP, state.voice_handle, 0, 0, 0, 0);
    state.voice_handle = 0;
    state.voice_rate = 0;
    if result != 0 {
        state.voice_pcm[..state.voice_len].fill(0);
        state.voice_len = 0;
        state.set_status("录音设备异常，已停止采集");
        return;
    }
    #[cfg(m33_voice_fixture_test)]
    {
        // Isolated guest test only: exercise transcript review using a fixed
        // synthetic PCM vector after HDA capture. Never compiled in normal UI.
        let seed = unsafe { ptr::read_volatile(&raw const VOICE_FIXTURE_SEED) };
        if (1..=3).contains(&seed) {
            state.voice_pcm[..transcription::FIXTURE_BYTES]
                .copy_from_slice(&transcription::fixture_pcm16(seed));
            state.voice_len = transcription::FIXTURE_BYTES;
        } else if seed == 4 {
            state.voice_pcm[..transcription::FIXTURE_BYTES].fill(0x55);
            state.voice_len = transcription::FIXTURE_BYTES;
        } else if seed == 5 {
            state.voice_pcm[..transcription::FIXTURE_BYTES - 1].fill(0x55);
            state.voice_len = transcription::FIXTURE_BYTES - 1;
        }
        unsafe { ptr::write_volatile(&raw mut VOICE_FIXTURE_SEED, 0); }
    }
    let transcript = FixtureTranscriber.transcribe(&state.voice_pcm[..state.voice_len]);
    state.voice_pcm[..state.voice_len].fill(0);
    state.voice_len = 0;
    match transcript {
        Ok(candidate) => {
            state.active_editor().clear();
            if state.mode == Mode::Terminal {
                for ch in "task run ".chars() { let _ = state.active_editor().insert(ch); }
            }
            for ch in candidate.as_str().chars() { let _ = state.active_editor().insert(ch); }
            state.set_status("测试转写已填入，请检查后发送");
        }
        Err(TranscriptError::Silence) => state.set_status("未检测到声音，未提交任务"),
        Err(TranscriptError::Ambiguous) => state.set_status("无法确定录音内容，未提交任务"),
        Err(_) => state.set_status("当前仅支持测试样本，未识别此录音"),
    }
}

fn poll_voice() -> bool {
    if client().voice_handle == 0 { return false; }
    let mut chunk = [0u8; 2048];
    let handle = client().voice_handle;
    let result = syscall(UI_AUDIO_READ, handle, chunk.as_mut_ptr() as u64, chunk.len() as u64, 0, 0);
    if result < 0 {
        cancel_voice();
        client().set_status("采集失败或录音过长，未提交任务");
        return true;
    }
    if result == 0 {
        for _ in 0..1024 { unsafe { asm!("pause", options(nomem, nostack, preserves_flags)); } }
        return false;
    }
    let count = result as usize;
    if count > chunk.len() || count & 1 != 0 {
        cancel_voice();
        client().set_status("麦克风数据无效，未提交任务");
        return true;
    }
    let state = client();
    if state.voice_rate == 16_000 {
        if count > MAX_VOICE_PCM - state.voice_len {
            stop_voice();
            return true;
        }
        state.voice_pcm[state.voice_len..state.voice_len + count].copy_from_slice(&chunk[..count]);
        state.voice_len += count;
    } else {
        let mut input = [0i16; 1024];
        for (index, bytes) in chunk[..count].chunks_exact(2).enumerate() {
            input[index] = i16::from_le_bytes([bytes[0], bytes[1]]);
        }
        let mut output = [0i16; 342];
        let produced = match state.voice_resampler.process(&input[..count / 2], &mut output) {
            Ok(samples) => samples,
            Err(_) => {
                cancel_voice();
                client().set_status("音频转换失败，未提交任务");
                return true;
            }
        };
        if produced * 2 > MAX_VOICE_PCM - state.voice_len {
            stop_voice();
            return true;
        }
        for &sample in &output[..produced] {
            let bytes = sample.to_le_bytes();
            state.voice_pcm[state.voice_len..state.voice_len + 2].copy_from_slice(&bytes);
            state.voice_len += 2;
        }
    }
    if state.voice_len >= MAX_VOICE_PCM - 2048 {
        stop_voice();
        return true;
    }
    false
}

fn install_test_apps_if_empty() -> bool {
    let list = ptr::addr_of_mut!(PACKAGE_LIST) as u64;
    if syscall(PACKAGE_ENUMERATE, list, 128, 0, 0, 0) > 0 {
        return true;
    }

    for index in 0..2u64 {
        let length = syscall(PACKAGE_SOURCE_LEN, index, 0, 0, 0, 0);
        if length <= 0 {
            return false;
        }
        let app_id: &[u8] = if index == 0 {
            b"org.example.alpha\0"
        } else {
            b"org.example.beta\0"
        };
        let token = syscall(
            PACKAGE_BEGIN,
            app_id.as_ptr() as u64,
            length as u64,
            0,
            0,
            0,
        );
        if token <= 0 {
            return false;
        }

        let mut offset = 0u64;
        while offset < length as u64 {
            let chunk = (length as u64 - offset).min(2048);
            let buffer = ptr::addr_of_mut!(PACKAGE_CHUNK) as u64;
            if syscall(PACKAGE_SOURCE_READ, index, offset, buffer, 0, chunk) != chunk as i64
                || syscall(PACKAGE_WRITE, token as u64, offset, buffer, 0, chunk) != 0
            {
                return false;
            }
            offset += chunk;
        }
        if syscall(PACKAGE_COMMIT, token as u64, 0, 0, 0, 0) <= 0 {
            return false;
        }
    }

    syscall(PACKAGE_ENUMERATE, list, 128, 0, 0, 0) == 2
}

mod desktop;
use desktop::draw_screen;

fn refresh_tasks() -> usize {
    let state = client();
    let pointer = state.tasks.as_mut_ptr() as u64;
    let count = syscall(UI_LIST_TASKS, pointer, MAX_TASKS as u64, 0, 0, 0);
    if count < 0 {
        state.task_count = 0;
        state.set_status("无法读取任务列表");
        0
    } else {
        state.task_count = (count as usize).min(MAX_TASKS);
        state.update_recent();
        state.task_count
    }
}

fn read_result(handle: u64) -> bool {
    let state = client();
    let pointer = state.result.as_mut_ptr() as u64;
    let length = syscall(UI_READ_RESULT, handle, pointer, MAX_RESULT as u64, 0, 0);
    if length < 0 {
        state.result_len = 0;
        state.set_status("无法读取任务结果");
        false
    } else {
        state.result_len = (length as usize).min(MAX_RESULT);
        let session=state.sessions.current_mut();
        session.result[..state.result_len].copy_from_slice(&state.result[..state.result_len]);
        session.result_len=state.result_len;
        if state.mode==Mode::Terminal {
            let mut message=TextBuffer::new();
            let text=core::str::from_utf8(&state.result[..state.result_len]).unwrap_or("二进制结果");
            let _=write!(message,"#{handle}   {text}");
            state.set_status(message.as_str());
        }
        true
    }
}

fn submit_request(request: &[u8]) {
    if request.is_empty() {
        client().set_status("请先输入任务");
        return;
    }
    let handle = syscall(UI_SUBMIT_REQUEST, request.as_ptr() as u64, request.len() as u64, 0, 0, 0);
    if handle <= 0 {
        client().set_status("任务未提交。试试 task run echo:hello 或先完成当前任务");
        return;
    }
    let state=client();
    if state.mode==Mode::Graphic { state.active_editor().clear(); }
    state.result_len=0;
    state.sessions.home();
    state.set_status_handle("已提交任务 ",handle as u64);
    observe_task(handle as u64,Some(request));
}

fn observe_task(handle:u64, request:Option<&[u8]>) {
    for _ in 0..32 {
        let count = refresh_tasks();
        let state = client();
        let Some(summary) = state.tasks[..count].iter().copied().find(|entry| entry.handle == handle as u64) else {
            state.set_status("当前工作区没有此任务");
            break;
        };
        if !state.focused(&summary) {
            let Some(request)=request else {return;};
            if !state.sessions.select(summary.handle,summary.workspace) {
                state.set_status("无法打开任务会话");
                return;
            }
            // The supervisor has assigned the new task to its workspace.
            let editor=&mut state.sessions.current_mut().chat.line;
            if let Ok(text)=core::str::from_utf8(request) {
                for c in text.chars() {let _=editor.insert(c);}
                let _=editor.submit();
            }
        }
        match summary.status {
            5 => {
                state.set_status_handle("已完成任务 ", handle as u64);
                read_result(handle as u64);
                break;
            }
            2 => {
                state.set_status("Ctrl + A   批准执行      Ctrl + X   取消任务");
                break;
            }
            3 | 4 => {
                state.set_status("请检查任务恢复状态");
                break;
            }
            6 => {
                state.set_status("任务已取消");
                break;
            }
            _ => {
                let _ = syscall(33, 0, 0, 0, 0, 0);
            }
        }
    }
}

fn approve_task_handle(handle: u64) {
    let result = syscall(UI_APPROVE, handle, 0, 0, 0, 0);
    if result == 0 {
        client().set_status("审批已通过");
        observe_task(handle,None);
    } else {
        client().set_status("当前审批不可用或已过期");
    }
}

fn cancel_task_handle(handle: u64) {
    let result = syscall(UI_CANCEL, handle, 0, 0, 0, 0);
    if result == 0 {
        refresh_tasks();
        client().set_status("已取消任务");
    } else {
        client().set_status("该任务当前无法取消");
    }
}

fn export_task_handle(handle: u64, name: &str) {
    let result = syscall(UI_EXPORT_RESULT, handle, name.as_ptr() as u64, name.len() as u64, 0, 0);
    if result >= 0 {
        client().set_status("已导出到任务工作区");
    } else if result == -1001 {
        client().set_status("写入状态未确认，请先检查工作区文件");
    } else {
        client().set_status("导出失败，请检查任务状态或文件配额");
    }
}

fn focused_task_with_status(status: u8) -> Option<u64> {
    let count = refresh_tasks();
    let state = client();
    state.tasks[..count].iter().find(|task| state.focused(task) && task.status == status).map(|task| task.handle)
}

fn open_recent(t: TaskSummary) {
    let state=client();
    if state.live(&t) {return show_task(t.handle);}
    if state.sessions.find(t.handle,t.workspace).is_none() || !state.sessions.select(t.handle,t.workspace) {
        state.set_status("历史会话不可用");
        return;
    }
    state.panel=Panel::Chat;
    let saved=state.sessions.current();
    state.result_len=saved.result_len;
    state.result[..saved.result_len].copy_from_slice(&saved.result[..saved.result_len]);
    state.set_status("历史记录，仅供查看。发送消息将创建新任务。");
}

fn show_task(handle: u64) {
    client().panel = Panel::Chat;
    let count = refresh_tasks();
    let state = client();
    let Some(summary) = state.tasks[..count].iter().copied().find(|entry| entry.handle == handle) else {
        state.set_status("任务已失效或不可访问");
        return;
    };
    if !state.sessions.select(handle,summary.workspace) {
        state.set_status("无法打开任务会话");
        return;
    }
    state.result_len = 0;
    state.set_status_handle("任务 ", handle);
    if summary.status == 5 {
        read_result(handle);
    }
}

fn run_shell_command(command: Command<'_>) {
    match command {
        Command::Help => {client().help=true;client().set_status("");}
        Command::Create{name,content}=>local_files::review(name.as_str(),content,false),
        Command::MakeDir(name)=>local_files::review(name.as_str(),"",true),
        Command::Pwd=>local_files::pwd(),
        Command::ChangeDir(name)=>local_files::cd(name.as_str()),
        Command::Cat(name)=>local_files::show(name.as_str()),
        Command::FilesList=>local_files::names(),
        Command::Clear => {
            let state = client();
            state.result_len = 0;
            state.set_status("");
        }
        Command::History => {
            let mut output=TextBuffer::new();
            for i in 1..5 {
                if let Some(line)=client().sessions.current().shell.line.recent(i){
                    let _=write!(output,"{line}  ");
                }
            }
            client().set_status(if output.len==0{"暂无历史，按上下键浏览命令"}else{output.as_str()});
        }
        Command::ShowGui => { client().mode = Mode::Graphic; client().minimized=true; client().set_status("已返回图形界面"); },
        Command::AppsList => {
            let list = ptr::addr_of_mut!(PACKAGE_LIST) as u64;
            let result = syscall(PACKAGE_ENUMERATE, list, 128, 0, 0, 0);
            if result >= 0 {
                let mut buffer = TextBuffer::new();
                let _ = write!(buffer, "{} apps   ",result);
                let bytes=unsafe{core::slice::from_raw_parts(list as *const u8,128)};
                for row in bytes[16..].chunks_exact(48).take(result as usize){
                    let name=row[..32].split(|b|*b==0).next().unwrap_or_default();
                    let _=write!(buffer,"{}  ",core::str::from_utf8(name).unwrap_or("?"));
                }
                client().set_status(buffer.as_str());
            } else {
                client().set_status("Installed app list is unavailable");
            }
        }
        Command::TasksList => {
            let count = refresh_tasks();
            let mut buffer = TextBuffer::new();
            if count==0 {let _=buffer.write_str("暂无任务，试试 task run echo:hello");}
            for t in &client().tasks[..count]{
                let _=write!(buffer,"#{} {}  ",t.handle,desktop::task_status(t.status));
            }
            client().set_status(buffer.as_str());
        }
        Command::TaskShow(handle) => show_task(handle),
        Command::TaskRun(request) => submit_request(request.as_bytes()),
        Command::TaskApprove(handle) => approve_task_handle(handle),
        Command::TaskCancel(handle) => cancel_task_handle(handle),
        Command::TaskExport { handle, name } => export_task_handle(handle, name.as_str()),
    }
}

fn toggle_pinyin() {switch_language(client());}
fn switch_language(state:&mut Client) {
    let input=state.input_mut();
    input.pinyin=!input.pinyin;
    input.composer=PinyinComposer::new();
    let enabled=input.pinyin;
    state.set_status(if enabled {"已切换到拼音输入"} else {"已切换到英文输入"});
}

fn apply_composer_event(event:InputEvent) {
    let state=client();
    let input=state.input_mut();
    let update=input.composer.feed(event);
    let number=matches!(event.key,Key::Ascii(b'1'..=b'5')) &&
        event.unicode.and_then(|c|c.to_digit(10)).is_some_and(|n|n>0 && n<=update.candidate_count as u32);
    if let Some(candidate)=update.commit_candidate.or_else(||number.then_some(update.selected_candidate)) {
        let mut bytes=[0u8;32];
        if let Ok(len)=input.composer.commit(candidate,&mut bytes) {
            for c in core::str::from_utf8(&bytes[..len]).unwrap_or("").chars() {
                if input.line.insert(c).is_err() {
                    state.set_status("输入过长，请按 Esc 清空");
                    break;
                }
            }
        }
    }
}

fn apply_edit_event(event: InputEvent) {
    if !event.pressed { return; }
    if matches!(event.key, Key::Enter) && client().voice_handle != 0 {
        stop_voice();
        return;
    }
    let state = client();
    if event.key==Key::Enter && state.input().pinyin && !state.input().composer.composition().is_empty() &&
        state.input().composer.candidates().is_empty() {
        let input=state.input_mut();
        for c in input.composer.composition().chars() {let _=input.line.insert(c);}
        input.composer=PinyinComposer::new();
    }
    if state.input().pinyin && (!state.input().composer.composition().is_empty() ||
        event.unicode.is_some_and(|c|c.is_ascii_alphabetic())) {
        return apply_composer_event(event);
    }

    match event.key {
        Key::Backspace => state.active_editor().backspace(),
        Key::Delete => state.active_editor().delete(),
        Key::ArrowLeft => state.active_editor().left(),
        Key::ArrowRight => state.active_editor().right(),
        Key::Home => state.active_editor().home(),
        Key::End => state.active_editor().end(),
        Key::PageUp => {
            if state.mode == Mode::Terminal {
                state.shell_scroll = state.shell_scroll.saturating_add(4);
            } else {
                state.reply_scroll = state.reply_scroll.saturating_add(4);
            }
        }
        Key::PageDown => {
            if state.mode == Mode::Terminal {
                state.shell_scroll = state.shell_scroll.saturating_sub(4);
            } else {
                state.reply_scroll = state.reply_scroll.saturating_sub(4);
            }
        }
        Key::ArrowUp => { state.active_editor().history_up(); }
        Key::ArrowDown => { state.active_editor().history_down(); }
        Key::Escape => state.active_editor().clear(),
        Key::Enter if state.mode == Mode::Graphic => {
            match state.active_editor().pending() {
                Ok(line) => {
                    let text=line.as_str().trim();
                    if let Some(plan)=shell::file_request(text) {
                        state.active_editor().clear();
                        state.sessions.home();
                        state.jump_panel=None;
                        state.reply_scroll=0;
                        match plan {
                            Ok(cmd)=>run_shell_command(cmd),
                            Err(_)=>client().set_status("名称无效，限 31 字节且不能含路径"),
                        }
                        let c=client();
                        if c.review.is_none(){
                            c.open_panel(Panel::Chat);
                            c.dialog.begin(text);
                            let answer=core::str::from_utf8(&c.status[..c.status_len]).unwrap_or("");
                            c.dialog.answer(answer);
                        }
                    } else if text.is_empty() || ["echo:","approve:","回显：","审批："].iter().any(|p|text.starts_with(p)) {
                        submit_request(text.as_bytes());
                    }else{
                        if state.big_model && text.len()>128 {
                            return state.set_status("问题超过 128 字节，请缩短后发送");
                        }
                        state.active_editor().clear();
                        if state.handle()!=0 {state.dialog=dialog::Dialog::new();}
                        state.sessions.home();
                        state.result_len=0;
                        state.reply_scroll=0;
                        if state.big_model{
                            state.dialog.begin(text);
                            state.pending_from_terminal=false;
                            state.pending_model=true;
                            return;
                        }
                        let query=text.trim_end_matches(['!', '！','。','?','？']);
                        state.dialog.generate(query);
                        state.panel = Panel::Chat;
                        state.set_status("来宾内推理   ·   仅限工作台帮助   ·   不执行任务");
                    }
                },
                Err(_) => state.set_status("Line too long; cleared; retry"),
            }
        }
        Key::Enter => {
            state.help=false;
            match state.active_editor().submit() {
                Ok(line) => match shell::parse_command(line.as_bytes()) {
                    Ok(command) => {
                        state.set_shell_reply("");
                        run_shell_command(command);
                    }
                    Err(shell::ParseError::UnknownCommand) => {
                        let text = line.as_str().trim();
                        if state.big_model && !text.is_empty() && text.len() <= 128 {
                            state.dialog.begin(text);
                            state.pending_from_terminal = true;
                            state.pending_model = true;
                            state.set_shell_reply("AIOS Harness 思考与调度中...");
                        } else {
                            state.set_status("未识别命令。试试 help、tasks、apps 或直接输入自然语言对话");
                        }
                    }
                    Err(e) => state.set_status(match e {
                        shell::ParseError::InvalidHandle=>"请用 tasks 查看编号，再输入 task show 2",
                        shell::ParseError::InvalidExportName=>"文件名限 31 字节，不能包含路径",
                        shell::ParseError::MissingArgument if line.is_empty()=>"",
                        shell::ParseError::MissingArgument=>"缺少参数，试试 task run echo:hello 或 task show 2",
                        shell::ParseError::ArgumentTooLong=>"内容限 96 字节",
                        _=>"未识别命令。试试 help、tasks、apps 或直接输入自然语言对话",
                    }),
                },
                Err(_) => state.set_status("Line too long; cleared; retry"),
            }
        }
        _ => {
            if let Some(character) = event.unicode {
                if state.active_editor().insert(character).is_err() {
                    state.set_status("Line too long; press Esc to clear");
                }
            }
        }
    }
}

fn decode_event(record: InputEventRecord) -> InputEvent {
    let extended = record.flags & 2 != 0;
    let key = match record.key_kind {
        4 => Key::Pointer(i16::from_le_bytes([record.reserved[0],record.reserved[1]]),
            i16::from_le_bytes([record.reserved[2],record.reserved[3]]),record.key_code),
        1 => Key::Ascii(record.key_code),
        2 => match record.key_code {
            1 => Key::Escape,
            2 => Key::Backspace,
            3 => Key::Tab,
            4 => Key::Enter,
            5 => Key::Shift,
            6 => Key::Control,
            7 => Key::Alt,
            8 => Key::CapsLock,
            9 => Key::ArrowUp,
            10 => Key::ArrowDown,
            11 => Key::ArrowLeft,
            12 => Key::ArrowRight,
            13 => Key::Home,
            14 => Key::End,
            15 => Key::PageUp,
            16 => Key::PageDown,
            18 => Key::Delete,
            scan_code => Key::Unknown { scan_code, extended },
        },
        _ => Key::Unknown { scan_code: record.key_code, extended },
    };
    InputEvent {
        key,
        pressed: record.flags & 1 != 0,
        modifiers: Modifiers {
            shift: record.modifiers & 1 != 0,
            control: record.modifiers & 2 != 0,
            alt: record.modifiers & 4 != 0,
            caps_lock: record.modifiers & 8 != 0,
        },
        unicode: record.decoded_unicode(),
    }
}

impl Client {
    fn window(&self) -> (i32,i32,i32,i32) {
        if self.maximized {(28,58,1224-self.inset,646)} else {(self.origin.0,self.origin.1,424,370)}
    }
    fn open_panel(&mut self, panel: Panel) {
        if self.voice_handle != 0 { return; }
        if panel != Panel::Desktop {
            self.open_apps |= panel.bit();
            if self.split_panel == Some(panel) {
                self.split_panel = None;
            }
        }
        self.panel = panel;
        self.mode = Mode::Graphic;
        if self.maximized || self.origin.0 < 803-self.inset {self.minimized = true;}
        self.rows.fill(TextBuffer::new());
        let mut data = [0u8; 264];
        let addr = data.as_mut_ptr() as u64;
        let count = match panel {
            Panel::Desktop | Panel::Chat | Panel::Computer | Panel::RecycleBin | Panel::Settings => return,
            Panel::TaskManager => {
                refresh_tasks();
                return;
            }
            Panel::Files if self.handle()==0 => local_files::list(self.cwd,&mut data),
            Panel::Files => syscall(73, self.handle(), addr, data.len() as u64, 0, 0),
            Panel::Apps => syscall(PACKAGE_ENUMERATE, addr, 128, 0, 0, 0),
        };
        if count <= 0 {
            let message = match (panel, count) {
                (Panel::Files, -22 | -2) => "请先选择已完成的任务",
                (Panel::Files, 0) => "工作区暂无文件",
                (Panel::Apps, 0) => "尚未安装应用",
                _ => "列表不可用",
            };
            let _ = self.rows[0].write_str(message);
        } else if panel == Panel::Files {
            for (row, entry) in self.rows.iter_mut().zip(data.chunks_exact(33)).take(count as usize) {
                let path = &entry[1..][..usize::from(entry[0]).min(32)];
                let _ = row.write_str(core::str::from_utf8(path).unwrap_or("Invalid path"));
            }
        } else {
            for (row, entry) in self.rows.iter_mut().zip(data[16..128].chunks_exact(48)).take(count as usize) {
                let name = entry[..32].split(|b| *b == 0).next().unwrap_or_default();
                let version = |i: usize| u16::from_le_bytes([entry[i], entry[i+1]]);
                let _ = write!(row, "{}  v{}.{}.{}", core::str::from_utf8(name).unwrap_or("?"),
                    version(32), version(34), version(36));
            }
        }
    }

    fn pointer_event(&mut self, dx:i16, dy:i16, buttons:u8) -> Option<u64> {
        self.visible=true;
        let (px,py)=self.pointer;
        let absolute=buttons&128!=0;
        let x=(if absolute {0}else{px}+dx as i32).clamp(0,1279-self.inset);
        let y=(if absolute {0}else{py}+dy as i32).clamp(0,self.height-1);
        self.pointer=(x,y);
        let was_down=self.down;
        self.down=buttons&1!=0;
        if !self.down { self.drag=false; return None; }
        if self.voice_handle!=0 {return None;}
        if self.drag {
            self.origin=((self.origin.0+x-px).clamp(0,856-self.inset),(self.origin.1+y-py).clamp(50,337));
            return None;
        }
        if was_down || self.ime_key().is_some() { return None; }
        let (a,b,w,h)=self.window();
        if y<50 && (1010-self.inset..1170-self.inset).contains(&x) {
            switch_language(self);
        } else if y>=self.dock_top() {
            // Windows-style full-width bottom taskbar:
            // [Desktop 12..88] [Global AI Input 96..462 (Send 420..460)] [8 App Buttons 470..1014]
            let sw = 1280 - self.inset;
            let bar_w = sw - 24;
            let bar_x = 12;
            let rel_x = x - bar_x;
            if rel_x < 0 || rel_x >= bar_w || y >= self.dock_top() + 56 {
                return None;
            }
            if rel_x < 78 {
                self.minimized = true;
                self.mode = Mode::Graphic;
                self.panel = Panel::Desktop;
            } else if rel_x < 454 {
                self.mode = Mode::Graphic;
                if rel_x >= 408 {
                    apply_edit_event(InputEvent {
                        key: Key::Enter,
                        pressed: true,
                        modifiers: Modifiers::default(),
                        unicode: None,
                    });
                }
            } else {
                let apps_x = rel_x - 462;
                let step = ((bar_w - 466) / 8).max(56);
                if apps_x >= 0 {
                    match apps_x / step {
                        0 => self.open_panel(Panel::Chat),
                        1 => { self.minimized = false; self.mode = Mode::Terminal; }
                        2 => self.open_panel(Panel::Computer),
                        3 => self.open_panel(Panel::Files),
                        4 => self.open_panel(Panel::TaskManager),
                        5 => self.open_panel(Panel::RecycleBin),
                        6 => self.open_panel(Panel::Apps),
                        _ => self.open_panel(Panel::Settings),
                    }
                }
            }
        } else if !self.minimized && (a..a+w).contains(&x) && (b..b+h).contains(&y) {
            self.mode=Mode::Terminal;
            if y<b+63 {
                if x>=a+w-56 { self.minimized=true; self.maximized=false; self.mode=Mode::Graphic; }
                else if x>=a+w-96 { self.maximized=!self.maximized; }
                else if x>=a+w-136 { self.minimized=true; self.mode=Mode::Graphic; }
                else { self.drag=!self.maximized; }
            } else if x >= a + w - 42 && (b + 120..b + 160).contains(&y) {
                self.shell_scroll = self.shell_scroll.saturating_add(3);
            } else if x >= a + w - 42 && (b + 166..b + 206).contains(&y) {
                self.shell_scroll = self.shell_scroll.saturating_sub(3);
            }
        } else {
            self.mode=Mode::Graphic;
            if self.panel == Panel::TaskManager && (a..a+w).contains(&x) {
                // Handled in main_click
            }
        }
        None
    }
}

fn process_event(event: InputEvent) {
    if client().review.is_some() {
        if let Key::Pointer(dx,dy,buttons)=event.key{
            let s=client();
            let edge=!s.down && buttons&1!=0;
            let (x,y)=if buttons&128!=0{(0,0)}else{s.pointer};
            s.pointer=((x+dx as i32).clamp(0,1279-s.inset),(y+dy as i32).clamp(0,s.height-1));
            s.down=buttons&1!=0;
            let x=s.pointer.0-(640-s.inset/2);
            if edge && (438..482).contains(&s.pointer.1) {
                if (22..180).contains(&x){local_files::decide(true);}
                else if (-180..0).contains(&x){local_files::decide(false);}
            }
        }else if event.pressed {
            match event.key {
                Key::Ascii(b'a'|b'A') if event.modifiers.control=>local_files::decide(true),
                Key::Ascii(b'x'|b'X') if event.modifiers.control=>local_files::decide(false),
                Key::Escape=>local_files::decide(false),
                _=>{}
            }
        }
        return;
    }
    if let Key::Pointer(dx,dy,buttons)=event.key {
        let click = !client().down && buttons & 1 != 0;
        let s=client();
        let (a,b,w,h)=s.window();
        let visible=!s.minimized;
        if let Some(handle)=client().pointer_event(dx,dy,buttons) { show_task(handle); }
        let state=client();
        let (x,y)=state.pointer;
        if state.voice_handle!=0 {
            let left=state.content().0;
            if click && state.mode==Mode::Graphic && (left+94..left+212).contains(&x) && (613..653).contains(&y) {stop_voice();}
            return;
        }
        if click && let Some(key)=state.ime_key(){
            let unicode=if let Key::Ascii(b)=key{Some(b as char)}else{None};
            apply_composer_event(InputEvent{key,pressed:true,unicode,modifiers:Modifiers::default()});
            return;
        }
        let covered=visible && (a..a+w).contains(&x) && (b..b+h).contains(&y);
        if click && !covered { desktop::main_click(x,y); }
        return;
    }
    if !event.pressed {
        if matches!(event.key, Key::Ascii(b'v' | b'V')) {
            client().voice_hotkey_down = false;
        }
        return;
    }
    if client().voice_handle!=0 {
        if event.key==Key::Enter {return stop_voice();}
        if !event.modifiers.control || !matches!(event.key,Key::Ascii(b'v'|b'V'|b'x'|b'X')) {return;}
    }
    if event.key==Key::Tab {toggle_pinyin();return;}
    if event.modifiers.control && matches!(event.key, Key::Ascii(b'n'|b'N')) && client().mode==Mode::Graphic {
        return client().reset_chat("");
    }
    if event.modifiers.control && client().mode == Mode::Graphic {
        match event.key {
            Key::ArrowLeft|Key::ArrowRight if client().handle()==0 && client().panel==Panel::Chat =>{
                client().reply_scroll = 0;
                return client().dialog.browse(event.key==Key::ArrowLeft);
            }
            Key::Ascii(b'f' | b'F') => return client().open_panel(Panel::Files),
            Key::Ascii(b'p' | b'P') => return client().open_panel(Panel::Apps),
            _ => {}
        }
    }
    if event.key == Key::Escape && client().mode == Mode::Graphic && client().active_editor().line().is_empty() && client().panel != Panel::Desktop {
        client().panel = Panel::Desktop;
        return;
    }
    if event.modifiers.control {
        #[cfg(m33_voice_fixture_test)]
        if let Key::Ascii(seed @ b'1'..=b'5') = event.key {
            unsafe { ptr::write_volatile(&raw mut VOICE_FIXTURE_SEED, seed - b'0'); }
            client().set_status("Synthetic voice fixture selected for isolated guest test");
            return;
        }
        if matches!(event.key, Key::Ascii(b'v' | b'V')) {
            if client().voice_hotkey_down { return; }
            client().voice_hotkey_down = true;
            if client().voice_handle == 0 { start_voice(); } else { stop_voice(); }
            return;
        }
        if matches!(event.key, Key::Ascii(b'x' | b'X')) && client().voice_handle != 0 {
            cancel_voice();
            return;
        }
        if matches!(event.key, Key::Ascii(b't' | b'T')) {
            let state = client();
            state.help=false;state.minimized=false; state.maximized=false; state.origin=(826-state.inset,329);
            state.mode = if state.mode == Mode::Graphic { Mode::Terminal } else { Mode::Graphic };
            state.set_status(if state.mode == Mode::Terminal { "终端已就绪" } else { "已切换到对话" });
            return;
        }
        if matches!(event.key, Key::Ascii(b' ')) {
            toggle_pinyin();
            return;
        }
        if client().mode == Mode::Graphic {
            match event.key {
                Key::ArrowUp | Key::ArrowDown => {
                    refresh_tasks();
                    let state=client();
                    let n=state.recent_len;
                    if n > 0 {
                        let i=state.recent[..n].iter().position(|t| state.focused(t));
                        let next = i.map_or(0, |i| (i + if event.key == Key::ArrowUp { n-1 } else { 1 }) % n);
                        open_recent(state.recent[next]);
                    }
                    return;
                }
                Key::Ascii(b'a' | b'A') => {
                    if let Some(handle) = focused_task_with_status(2) { approve_task_handle(handle); }
                    else { client().set_status("请先选择待审批任务"); }
                    return;
                }
                Key::Ascii(b'x' | b'X') => {
                    if let Some(handle) = focused_task_with_status(2) { cancel_task_handle(handle); }
                    else { client().set_status("请先选择待审批任务"); }
                    return;
                }
                Key::Ascii(b'e' | b'E') => {
                    if let Some(handle) = focused_task_with_status(5) { export_task_handle(handle, "result.txt"); }
                    else { client().set_status("请先选择已完成的任务"); }
                    return;
                }
                _ => {}
            }
        }
    }
    apply_edit_event(event);
}

fn wait_event() -> InputEvent {
    let event = ptr::addr_of_mut!(EVENT);
    unsafe { ptr::write_volatile(event, InputEventRecord::default()); }
    let _ = syscall(UI_WAIT_EVENT, event as u64, 0, 0, 0, 0);
    unsafe { decode_event(ptr::read_volatile(event)) }
}

#[unsafe(no_mangle)]
pub extern "C" fn _start() -> ! {
    let geometry=syscall(UI_DRAW,0,u64::MAX,0,0,0);
    if geometry>0 {
        let state=client();
        state.inset=(1280-(geometry>>32) as i32).clamp(0,256);
        state.height=(geometry as i32).clamp(768,800);
        state.origin.0-=state.inset;
        state.pointer=((1280-state.inset)/2,state.height/2);
    }
    if install_test_apps_if_empty() {
        #[cfg(m33_voice_fixture_test)]
        client().set_status("TEST FIXTURE MODE  |  Ctrl+2 selects English sample");
        #[cfg(not(m33_voice_fixture_test))]
        client().set_status("");
    } else {
        client().set_status("Package install failed; requests will be denied");
    }
    #[cfg(guest_qwen)]
    {
        client().big_model=syscall(72,0,0,0,0,0)==1;
        if client().big_model{client().set_status("Qwen3 4B   ·   来宾 CPU 已就绪");}
        #[cfg(qwen_smoke)]
        model_ui::smoke();
    }
    let mut redraw = true;
    loop {
        if redraw { draw_screen(); }
        if poll_voice() {
            redraw = true;
            continue;
        }
        let event = wait_event();
        let repeated_voice_key = event.pressed && event.modifiers.control
            && matches!(event.key, Key::Ascii(b'v' | b'V')) && client().voice_hotkey_down;
        redraw = event.needs_redraw() && !repeated_voice_key;
        let motion=matches!(event.key,Key::Pointer(_,_,buttons) if buttons&1==0) && !client().down;
        let old=client().hover_zone();
        process_event(event);
        #[cfg(guest_qwen)]
        if client().pending_model {model_ui::run();redraw=true;continue;}
        if motion && old==client().hover_zone() {
            desktop::draw_cursor(client());
            redraw=false;
        }
    }
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo<'_>) -> ! {
    #[cfg(guest_qwen)]
    syscall(72,99,info.location().map_or(0,|loc|loc.line()) as u64,0,0,0);
    let _=info;
    loop { unsafe { asm!("pause", options(nomem, nostack, preserves_flags)); } }
}
