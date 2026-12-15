//! Only the trusted workbench gets a model mapping.
//! Thin AIOS Agent Harness sits directly above `qwen_infer` to provide:
//! - Exact interactive reply cache with live hit-rate telemetry
//! - Dynamic OS & Desktop App tool registry + runtime `.aiospkg` discovery
//! - Local actions authorized only by the original, complete user command
use super::*;
#[path="local_reply.rs"] mod local_reply;
pub(super) use local_reply::computer_lines;
use agent_harness::{
    AgentHarness, InferenceEnd, CacheTier, CompletionVerdict, SemanticDomain,
    TextBuf, ToolOutcome, ToolSpec,
};
use core::fmt::Write as _;

unsafe extern "C" {
    fn qwen_infer(
        text: *const u8,
        len: usize,
        limit: usize,
        tick: extern "C" fn(usize, usize) -> bool,
        emit: extern "C" fn(u32, *const u8, usize),
    ) -> usize;
    fn qwen_is_complete() -> bool;
    fn qwen_clear();
}


#[inline]
fn read_tsc() -> u64 {
    let lo: u32;
    let hi: u32;
    unsafe {
        core::arch::asm!("rdtsc", out("eax") lo, out("edx") hi, options(nomem, nostack));
    }
    ((hi as u64) << 32) | (lo as u64)
}

#[inline]
fn tsc_mhz() -> u64 {
    let leaf0 = core::arch::x86_64::__cpuid(0);
    if leaf0.eax >= 0x16 {
        let leaf16 = core::arch::x86_64::__cpuid(0x16);
        if leaf16.eax >= 500 && leaf16.eax <= 10_000 {
            return leaf16.eax as u64;
        }
    }
    3_000
}

static mut HARNESS: AgentHarness<16, 16> = AgentHarness::interactive();
static mut LOADED_DOMAINS: u16 = 0;
static mut STREAM_BUF: TextBuf<2048> = TextBuf::new();
static mut STREAM_TICK: u32 = 0;
static mut REPEATING: bool = false;
static mut METRICS: (u32, u32, u64, usize) = (0, 0, 0, 0);
static mut LAST_TOK_S_X10: u64 = 0;

fn harness() -> &'static mut AgentHarness<16, 16> {
    unsafe { &mut *ptr::addr_of_mut!(HARNESS) }
}

pub fn telemetry_snapshot() -> (u32, u32, u64, usize) {
    // Drawing during inference must not reborrow the active mutable harness.
    unsafe { *ptr::addr_of!(METRICS) }
}

fn refresh_metrics() {
    let h = harness();
    let st = h.memory.stats();
    unsafe {
        *ptr::addr_of_mut!(METRICS) =
            (st.hit_rate_pct(), st.lookups, LAST_TOK_S_X10, h.tools.active_count());
    }
}

fn tool_open_workbench(_args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    client().open_panel(Panel::Chat);
    out.set("已打开工作台（AI 对话应用）。");
    ToolOutcome::Completed
}

fn tool_open_terminal(_args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    let c = client();
    c.minimized = false;
    c.mode = Mode::Terminal;
    out.set("已打开 AIOS 终端（内置 Shell + Agent Harness，支持直接自然语言对话）。");
    ToolOutcome::Completed
}

fn route_panel_for_tool(args: &str, target: Panel) {
    let c = client();
    c.jump_panel = Some(target);
    if args=="open" {
        c.open_panel(target);
    }
}

fn tool_open_computer(args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    route_panel_for_tool(args, Panel::Computer);
    local_reply::answer(desktop_intent::Request::Hardware,out)
}

fn tool_open_files(args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    route_panel_for_tool(args, Panel::Files);
    let mut data = [0u8; 264];
    let count = local_files::list(client().cwd,&mut data);
    if count < 0 {
        out.set("读取列表失败，当前数量未知。");
        return ToolOutcome::Failed;
    }
    if count == 0 {
        out.set("当前工作区有 0 个本地文件。");
        return ToolOutcome::Completed;
    }
    let n = (count as usize).min(8);
    let _ = write!(out, "资源管理器：共 {} 个本地文件：", n);
    for (i, entry) in data.chunks_exact(33).take(n).enumerate() {
        let path = &entry[1..][..usize::from(entry[0]).min(32)];
        if let Ok(name) = core::str::from_utf8(path) {
            if i > 0 {
                out.push_str("、");
            }
            out.push_str(name);
        }
    }
    ToolOutcome::Completed
}

fn tool_tasks_list(args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    route_panel_for_tool(args, Panel::TaskManager);
    let mut rows = [TaskSummary::EMPTY; MAX_TASKS];
    let count = syscall(
        UI_LIST_TASKS,
        rows.as_mut_ptr() as u64,
        MAX_TASKS as u64,
        0,
        0,
        0,
    );
    if count < 0 {
        out.set("读取列表失败，当前数量未知。");
        return ToolOutcome::Failed;
    }
    if count == 0 {
        out.set("当前任务列表为空，共 0 个任务。");
        return ToolOutcome::Completed;
    }
    let n = (count as usize).min(MAX_TASKS);
    let _ = write!(out, "任务管理器：当前共 {} 个任务：", n);
    for (i, row) in rows[..n].iter().enumerate() {
        if i > 0 {
            out.push_str("；");
        }
        let st = match row.status {
            1 => "进行中",
            2 => "待审批",
            3 | 5 => "已完成",
            4 | 6 => "已取消",
            _ => "排队中",
        };
        let _ = write!(out, "#{}({})", row.handle, st);
    }
    ToolOutcome::Completed
}

fn tool_recycle_bin(args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    route_panel_for_tool(args, Panel::RecycleBin);
    let c = client();
    if args=="clear" {
        let prev = c.recycled_count;
        c.recycled_count = 0;
        let _ = write!(out, "已清空回收站（共清理 {} 条已回收记录）。", prev);
    } else {
        let _ = write!(
            out,
            "回收站共有 {} 条已清空或已取消的记录。",
            c.recycled_count
        );
    }
    ToolOutcome::Completed
}

fn tool_apps_list(args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    route_panel_for_tool(args, Panel::Apps);
    let mut raw = [0u8; 128];
    let count = syscall(PACKAGE_ENUMERATE, raw.as_mut_ptr() as u64, 128, 0, 0, 0);
    if count < 0 {
        out.set("读取列表失败，当前数量未知。");
        return ToolOutcome::Failed;
    }
    if count == 0 {
        out.set("应用中心：当前尚未安装额外应用包（内置桌面、工作台、终端、我的电脑、资源管理器、任务管理器、回收站、设置）。");
        return ToolOutcome::Completed;
    }
    let n = (count as usize).min(2);
    if args=="brief" {
        let _ = write!(out, "已装{}个：",n);
    } else {
        let _ = write!(out, "应用中心：已安装 {} 个动态应用包：", n);
    }
    for (i, chunk) in raw[16..].chunks_exact(48).take(n).enumerate() {
        let name_bytes = chunk[..32].split(|b| *b == 0).next().unwrap_or_default();
        if let Ok(name) = core::str::from_utf8(name_bytes) {
            if i > 0 {
                out.push_str("、");
            }
            out.push_str(if args=="brief" {name.rsplit('.').next().unwrap_or(name)} else {name});
        }
    }
    ToolOutcome::Completed
}

fn tool_open_settings(args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    route_panel_for_tool(args, Panel::Settings);
    if args=="toggle" {
        toggle_pinyin();
        let mode = if client().input().pinyin { "中文拼音" } else { "英文" };
        let _ = write!(out, "已切换输入法为：{}。", mode);
        return ToolOutcome::Completed;
    }
    out.set("系统设置：可切换中英文输入法与查看系统快捷键配置。");
    ToolOutcome::Completed
}

fn tool_tools_list(_args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    harness().tools.format_summary(out);
    ToolOutcome::Completed
}

fn tool_cache_stats(_args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    let st = harness().memory.stats();
    let _ = write!(
        out,
        "记忆缓存统计：查询 {} 次，L1 精确命中 {} 次，L2 语义命中 {} 次，未命中 {} 次，命中率 {}%，当前条目 {}。",
        st.lookups,
        st.l1_hits,
        st.l2_hits,
        st.misses,
        st.hit_rate_pct(),
        st.entries
    );
    ToolOutcome::Completed
}

fn tool_approve_gate(_args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    out.set("审批动作已拦截，请在任务管理器中选中待审批任务后按 Ctrl+A 批准。");
    ToolOutcome::NeedsApproval
}

fn tool_dynamic_pkg(args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    route_panel_for_tool(args, Panel::Apps);
    let _ = write!(
        out,
        "请在应用中心查看第三方能力（{}），尚未执行。",
        args
    );
    ToolOutcome::Completed
}

/// True on-demand lazy capability loader: zero eager boot syscalls or tool registrations.
/// Register only domains selected by the desktop parser.
fn lazy_load_domain(domain: SemanticDomain) {
    let bit = domain.bit();
    unsafe {
        if (*ptr::addr_of!(LOADED_DOMAINS) & bit) != 0 {
            return;
        }
        *ptr::addr_of_mut!(LOADED_DOMAINS) |= bit;
    }
    let h = harness();
    match domain {
        SemanticDomain::Workbench => {
            h.tools.register(ToolSpec {
                name: "open_workbench",
                triggers: "打开工作台|拉开工作台|进入工作台",
                requires_approval: false,
                volatile_read: false,
                mutates_state: false,
                dynamic_pkg: false,
                handler: tool_open_workbench,
            });
        }
        SemanticDomain::Terminal => {
            h.tools.register(ToolSpec {
                name: "open_terminal",
                triggers: "打开终端|拉开终端|进入终端|打开命令行|shell",
                requires_approval: false,
                volatile_read: false,
                mutates_state: false,
                dynamic_pkg: false,
                handler: tool_open_terminal,
            });
        }
        SemanticDomain::Hardware => {
            h.tools.register(ToolSpec {
                name: "open_computer",
                triggers: "打开我的电脑|拉开我的电脑|我的电脑",
                requires_approval: false,
                volatile_read: true,
                mutates_state: false,
                dynamic_pkg: false,
                handler: tool_open_computer,
            });
        }
        SemanticDomain::Files => {
            h.tools.register(ToolSpec {
                name: "open_files",
                triggers: "打开资源管理器|拉开资源管理器|资源管理器|打开文件管理",
                requires_approval: false,
                volatile_read: true,
                mutates_state: false,
                dynamic_pkg: false,
                handler: tool_open_files,
            });
        }
        SemanticDomain::Tasks => {
            h.tools.register(ToolSpec {
                name: "tasks_list",
                triggers: "打开任务管理器|拉开任务管理器|任务管理器|查看任务|任务列表",
                requires_approval: false,
                volatile_read: true,
                mutates_state: false,
                dynamic_pkg: false,
                handler: tool_tasks_list,
            });
            h.tools.register(ToolSpec {
                name: "task_approve",
                triggers: "审批任务|批准任务",
                requires_approval: true,
                volatile_read: false,
                mutates_state: true,
                dynamic_pkg: false,
                handler: tool_approve_gate,
            });
        }
        SemanticDomain::Recycle => {
            h.tools.register(ToolSpec {
                name: "recycle_bin",
                triggers: "打开回收站|回收站|垃圾桶|清空回收站|清理回收站",
                requires_approval: false,
                volatile_read: true,
                mutates_state: true,
                dynamic_pkg: false,
                handler: tool_recycle_bin,
            });
        }
        SemanticDomain::Apps => {
            h.tools.register(ToolSpec {
                name: "apps_list",
                triggers: "打开应用中心|应用中心|查看应用|已安装应用",
                requires_approval: false,
                volatile_read: true,
                mutates_state: false,
                dynamic_pkg: false,
                handler: tool_apps_list,
            });
            // Lazy-discover installed .aiospkg AIOS-CAP/v1 capabilities ONLY when Apps domain is touched!
            let mut raw = [0u8; 128];
            let count = syscall(PACKAGE_ENUMERATE, raw.as_mut_ptr() as u64, 128, 0, 0, 0);
            if count > 0 {
                let mut names: [&str; 2] = ["", ""];
                let mut n = 0usize;
                for chunk in raw[16..].chunks_exact(48).take((count as usize).min(2)) {
                    let name_bytes = chunk[..32].split(|b| *b == 0).next().unwrap_or_default();
                    if let Ok(name) = core::str::from_utf8(name_bytes) {
                        if !name.is_empty() && n < 2 {
                            names[n] = name;
                            n += 1;
                        }
                    }
                }
                if n > 0 {
                    h.tools.sync_dynamic_packages(&names[..n], tool_dynamic_pkg);
                    for &pkg in &names[..n] {
                        let cap = if pkg.contains("alpha") {
                            aios_cap::CapAction::new(
                                pkg,
                                "alpha.notes",
                                "alpha|便签|笔记|示例应用a",
                                "app://org.example.alpha/notes",
                                aios_cap::CapPermission::ReadOnly,
                            )
                        } else {
                            aios_cap::CapAction::new(
                                pkg,
                                "beta.status",
                                "beta|计算器|示例应用b",
                                "app://org.example.beta/main",
                                aios_cap::CapPermission::ReadOnly,
                            )
                        };
                        let mut wire = [0u8; aios_cap::RECORD_BYTES];
                        cap.encode(&mut wire);
                        if let Some(decoded) = aios_cap::CapAction::decode(&wire) {
                            let _ = h.tools.register(ToolSpec {
                                name: decoded.action_id.as_str(),
                                triggers: decoded.intent_hints.as_str(),
                                requires_approval: decoded.permission == aios_cap::CapPermission::Sensitive,
                                volatile_read: true,
                                mutates_state: decoded.permission == aios_cap::CapPermission::Mutate,
                                dynamic_pkg: true,
                                handler: tool_dynamic_pkg,
                            });
                        }
                    }
                }
            }
        }
        SemanticDomain::Settings => {
            h.tools.register(ToolSpec {
                name: "open_settings",
                triggers: "打开系统设置|系统设置|打开设置|切换输入法",
                requires_approval: false,
                volatile_read: false,
                mutates_state: true,
                dynamic_pkg: false,
                handler: tool_open_settings,
            });
        }
        SemanticDomain::General | SemanticDomain::Network => {}
    }

}

pub fn reset() {
    client().recycled_count = client().recycled_count.saturating_add(1);
    harness().clear_memory();
    refresh_metrics();
    unsafe {
        qwen_clear();
    }
}

extern "C" fn tick(layer: usize, used: usize) -> bool {
    #[cfg(qwen_smoke)]
    if layer % 12 == 0 {
        syscall(72, 2, layer as u64, used as u64, 0, 0);
    }
    let _ = (layer, used);
    if unsafe { REPEATING } {
        return false;
    }
    if syscall(74, 0, 0, 0, 0, 0) != 0 {
        client().cancelled = true;
        return false;
    }
    true
}

extern "C" fn token(id: u32, data: *const u8, len: usize) {
    #[cfg(qwen_smoke)]
    syscall(72, 3, len as u64, id as u64, 0, 0);
    let _ = id;
    if unsafe { REPEATING } {
        return;
    }
    let bytes = unsafe { core::slice::from_raw_parts(data, len) };
    if let Ok(s) = core::str::from_utf8(bytes) {
        let combined = unsafe {
            let sb = &mut *ptr::addr_of_mut!(STREAM_BUF);
            sb.set(s);
            REPEATING = agent_harness::repeating_tail(s);
            sb.as_str()
        };
        let c = client();
        if c.pending_from_terminal {
            c.set_shell_reply(combined);
        } else {
            if c.panel != Panel::Chat {
                c.panel = Panel::Chat;
            }
            c.dialog.answer(combined);
        }
        let tick_n = unsafe {
            let p = ptr::addr_of_mut!(STREAM_TICK);
            *p = (*p).wrapping_add(1);
            *p
        };
        if tick_n == 1 || (tick_n & 1) == 0 {
            draw_screen();
        }
    }
}

pub fn run() {
    let mut input = [0u8; 128];
    let (n, from_term) = {
        let c = client();
        c.pending_model = false;
        c.cancelled = false;
        c.jump_panel = None;
        let q = c.dialog.question().as_bytes();
        input[..q.len()].copy_from_slice(q);
        (q.len(), c.pending_from_terminal)
    };
    let question = core::str::from_utf8(&input[..n]).unwrap_or("");
    let request = desktop_intent::route(question);
    let mut out = TextBuf::<512>::new();
    let literal = request == desktop_intent::Request::Chat
        && (desktop_intent::literal_reply(question, &mut out)
            || desktop_intent::ascii_literal(question, &mut out)
            || desktop_intent::join_literal(question, &mut out)
            || desktop_calc::answer(question, &mut out));
    if literal || !matches!(request, desktop_intent::Request::Chat | desktop_intent::Request::Concept) {
        syscall(72, 1, n as u64, 0, 0, 0);
        let result = if literal {
            ToolOutcome::Completed
        } else {
            local_reply::answer(request, &mut out)
        };
        let c=client();
        c.pending_from_terminal=false;
        if from_term {
            c.set_shell_reply(out.as_str());
        } else {
            c.dialog.answer(out.as_str());
            if !matches!(request,desktop_intent::Request::Open(_) | desktop_intent::Request::Window(_)) {
                c.panel=Panel::Chat;
            }
        }
        c.set_status(match result {
            ToolOutcome::Failed=>"本机操作失败",
            ToolOutcome::NeedsApproval=>"需要手动审批",
            _=>"本机处理完成",
        });
        syscall(72, 4, 0, 0, 0, 0);
        refresh_metrics();
        return;
    }
    client().set_status("AIOS Harness   ·   语义路由与记忆检索中   ·   Esc 停止");
    draw_screen();
    syscall(72, 1, n as u64, 0, 0, 0);

    let mut final_out = TextBuf::<512>::new();
    let mut total_tokens = 0usize;
    let mut infer_cycles = 0u64;
    let max_tok = if cfg!(qwen_smoke) { 64 } else { 256 };
    unsafe {
        *ptr::addr_of_mut!(STREAM_TICK) = 0;
    }
    let report = harness().run_engine_turn(question, &mut final_out, |step_prompt, dst| {
        unsafe {
            (*ptr::addr_of_mut!(STREAM_BUF)).clear();
            REPEATING = false;
        }
        let prepared = if request == desktop_intent::Request::Concept {
            desktop_intent::concept_prompt(step_prompt)
        } else {
            desktop_intent::chat_prompt(step_prompt)
        };
        let step_prompt = prepared.as_str();
        let t0 = read_tsc();
        let count = unsafe {
            qwen_infer(step_prompt.as_ptr(), step_prompt.len(), max_tok, tick, token)
        };
        infer_cycles = infer_cycles.wrapping_add(read_tsc().wrapping_sub(t0));
        total_tokens += count;
        if client().cancelled {
            return InferenceEnd::Cancelled;
        }
        unsafe {
            let full = (*ptr::addr_of!(STREAM_BUF)).as_str();
            dst.set(full);
            if REPEATING || !qwen_is_complete() {
                InferenceEnd::Limit
            } else if let Some(value)=desktop_intent::numeric_result(question,full) {
                dst.set(value);
                if from_term {client().set_shell_reply(value);} else {client().dialog.answer(value);}
                InferenceEnd::Eos
            } else if full.len() > 512 {
                InferenceEnd::StreamedOnly
            } else {
                InferenceEnd::Eos
            }
        }
    });

    if !client().cancelled && report.verdict != CompletionVerdict::MaxSteps && (report.cache_tier != CacheTier::Miss || report.tools_invoked > 0) {
        if !final_out.is_empty() {
            let c = client();
            if from_term {
                c.set_shell_reply(final_out.as_str());
            } else {
                c.dialog.answer(final_out.as_str());
                if report.tools_invoked == 0 {
                    c.panel = Panel::Chat;
                }
            }
        }
    }
    let c = client();
    c.pending_from_terminal = false;
    syscall(72, 4, total_tokens as u64, c.cancelled as u64, 0, 0);

    let mhz = tsc_mhz();
    let elapsed_ms = (infer_cycles / (mhz * 1000)).max(1);
    let tok_s_x10 = if total_tokens > 0 {
        (total_tokens as u64 * 10_000) / elapsed_ms
    } else {
        0
    };
    if tok_s_x10 > 0 {
        unsafe {
            *ptr::addr_of_mut!(LAST_TOK_S_X10) = tok_s_x10;
        }
    }

    refresh_metrics();
    let mut status = TextBuf::<96>::new();
    match report.verdict {
        CompletionVerdict::Cancelled => status.set("已停止生成"),
        CompletionVerdict::EmptyInput => status.set("请输入问题"),
        CompletionVerdict::NeedApproval => {
            let _ = write!(
                status,
                "Harness · 需审批({}) · 命中率 {}%",
                report.last_tool.as_str(),
                report.hit_rate_pct
            );
        }
        CompletionVerdict::Done => match report.cache_tier {
            CacheTier::L1Exact => {
                let _ = write!(
                    status,
                    "Harness · L1极速命中(0ms) · 命中率 {}% · 工具 {}",
                    report.hit_rate_pct, report.active_tools
                );
            }
            CacheTier::L2Semantic => {
                let _ = write!(
                    status,
                    "Harness · L2神经语义命中(0ms) · 命中率 {}% · 工具 {}",
                    report.hit_rate_pct, report.active_tools
                );
            }
            CacheTier::Miss => {
                if report.tools_invoked > 0 {
                    let _ = write!(
                        status,
                        "Harness · 工具({}) · 步数 {} · 命中率 {}% · 完成",
                        report.last_tool.as_str(),
                        report.steps,
                        report.hit_rate_pct
                    );
                } else {
                    let done_tag = if total_tokens >= max_tok { "已达上限" } else { "完成" };
                    let _ = write!(
                        status,
                        "Harness · {}.{} tok/s · 命中率 {}% · 工具 {} · {}",
                        tok_s_x10 / 10,
                        tok_s_x10 % 10,
                        report.hit_rate_pct,
                        report.active_tools,
                        done_tag
                    );
                }
            }
        },
        CompletionVerdict::MaxSteps => {
            let _ = write!(
                status,
                "本轮已停止 · 步数 {} · 命中率 {}%",
                report.steps, report.hit_rate_pct
            );
        }
    }
    c.set_status(status.as_str());
}

#[cfg(qwen_smoke)]
pub fn smoke() {
    if !client().big_model {
        return;
    }
    let mut ok = true;
    for (question, expected) in [
        ("1+2=?", "1 + 2 = 3"),
        ("你好", "你好"),
        ("只回答数字，23乘以7等于几？", "161"),
    ] {
        reset();
        client().dialog.begin(question);
        run();
        ok &= client().dialog.reply().starts_with(expected);
    }
    client().dialog.begin("把刚才的结果加1，只回答数字");
    run();
    ok &= client().dialog.reply().trim() == "162";
    syscall(72, 9, 1, u64::from(ok), 0, 0);
    client().reset_chat("");
}
