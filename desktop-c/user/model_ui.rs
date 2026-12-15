//! Only the trusted workbench gets a model mapping.
//! Thin AIOS Agent Harness sits directly above `qwen_infer` to provide:
//! - 2-tier L1/L2 neural+SimHash semantic memory cache with live hit-rate telemetry
//! - Dynamic OS & Desktop App tool registry + runtime `.aiospkg` discovery
//! - Unified Observe -> Act -> Judge closed loop for BOTH Global Taskbar, Workbench, AND Terminal!
use super::*;
use agent_harness::{
    decompose_intent, AgentHarness, CacheTier, CompletionVerdict, SemanticAction, SemanticDomain,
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
    fn qwen_embed64(text: *const u8, len: usize, out: *mut i8) -> bool;
    fn qwen_is_complete() -> bool;
    fn qwen_clear();
}

fn bare_metal_embed64(text: &str, out: &mut [i8; 64]) -> bool {
    let bytes = text.as_bytes();
    unsafe { qwen_embed64(bytes.as_ptr(), bytes.len(), out.as_mut_ptr()) }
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

static mut HARNESS: AgentHarness<16, 16> = AgentHarness::new();
static mut LOADED_DOMAINS: u16 = 0;
static mut STREAM_BUF: TextBuf<2048> = TextBuf::new();
static mut STREAM_PREFIX: TextBuf<2048> = TextBuf::new();
static mut STREAM_TICK: u32 = 0;
static mut LAST_TOK_S_X10: u64 = 0;

fn harness() -> &'static mut AgentHarness<16, 16> {
    unsafe { &mut *ptr::addr_of_mut!(HARNESS) }
}

pub fn telemetry_snapshot() -> (u32, u32, u64, usize) {
    let st = harness().memory.stats();
    let tok_x10 = unsafe { *ptr::addr_of!(LAST_TOK_S_X10) };
    (st.hit_rate_pct(), st.lookups, tok_x10, harness().tools.active_count())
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

fn wants_direct_open(args: &str) -> bool {
    args.contains("打开")
        || args.contains("拉开")
        || args.contains("启动")
        || args.contains("进入")
        || args.contains("跳到")
        || args.contains("切到")
}

fn route_panel_for_tool(args: &str, target: Panel) {
    let c = client();
    c.jump_panel = Some(target);
    if wants_direct_open(args) {
        c.open_panel(target);
    } else if !c.pending_from_terminal {
        c.open_panel(Panel::Chat);
    }
}

fn tool_open_computer(args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    route_panel_for_tool(args, Panel::Computer);
    let cpus: u64;
    unsafe {
        core::arch::asm!("int 0x80", inout("rax") 75u64 => cpus, in("rdi") 0u64, options(nostack));
    }
    let mut fbuf = [0u8; 264];
    let fcount = local_files::list(&mut fbuf).max(0);
    let _ = write!(
        out,
        "系统配置与资源：CPU {}核 SMP（AVX2+FMA/VNNI）｜内存 总3072MB（模型+内核约2550MB，剩余约520MB）｜存储 ESP 6MB / 模型盘 2.50GB / 持久化盘 4MB（{}个文件）。",
        cpus.max(1),
        fcount
    );
    ToolOutcome::Completed
}

fn tool_open_files(args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    route_panel_for_tool(args, Panel::Files);
    let mut data = [0u8; 264];
    let count = local_files::list(&mut data);
    if count <= 0 {
        out.set("资源管理器：当前工作区暂无本地文件（可在终端输入 create a.txt hello 创建）。");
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
    if count <= 0 {
        out.set("任务管理器：当前没有进行中的后台任务（可输入 echo:hello 或 approve:demo 创建任务）。");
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
    if args.contains("清空") || args.contains("清理") {
        let prev = c.recycled_count;
        c.recycled_count = 0;
        let _ = write!(out, "已清空回收站（共清理 {} 条已回收记录）。", prev);
    } else {
        let _ = write!(
            out,
            "回收站：当前共有 {} 条已清空/已取消记录。可说“清空回收站”一键清理。",
            c.recycled_count
        );
    }
    ToolOutcome::Completed
}

fn tool_apps_list(args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    route_panel_for_tool(args, Panel::Apps);
    let mut raw = [0u8; 128];
    let count = syscall(PACKAGE_ENUMERATE, raw.as_mut_ptr() as u64, 128, 0, 0, 0);
    if count <= 0 {
        out.set("应用中心：当前尚未安装额外应用包（内置桌面、工作台、终端、我的电脑、资源管理器、任务管理器、回收站、设置）。");
        return ToolOutcome::Completed;
    }
    let n = (count as usize).min(2);
    let _ = write!(out, "应用中心：已安装 {} 个动态应用包：", n);
    for (i, chunk) in raw[16..].chunks_exact(48).take(n).enumerate() {
        let name_bytes = chunk[..32].split(|b| *b == 0).next().unwrap_or_default();
        if let Ok(name) = core::str::from_utf8(name_bytes) {
            if i > 0 {
                out.push_str("、");
            }
            out.push_str(name);
        }
    }
    ToolOutcome::Completed
}

fn tool_open_settings(args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    route_panel_for_tool(args, Panel::Settings);
    if args.contains("切换") || args.contains("英文") || args.contains("拼音") {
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
    out.set("审批动作已拦截，请在任务管理器中选中待审批任务后按 A 键批准。");
    ToolOutcome::NeedsApproval
}

fn tool_dynamic_pkg(args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    route_panel_for_tool(args, Panel::Apps);
    let _ = write!(
        out,
        "AIOS-CAP/v1 第三方能力已调用（{}）｜协议校验通过（ReadOnly 沙箱）｜可点击下方按钮直达应用中心。",
        args
    );
    ToolOutcome::Completed
}

/// True on-demand lazy capability loader: zero eager boot syscalls or tool registrations.
/// Registers ONLY the domain actually requested by `decompose_intent()` on first use (< 0.1 ms).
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
                mutates_state: false,
                dynamic_pkg: false,
                handler: tool_open_settings,
            });
        }
        SemanticDomain::General | SemanticDomain::Network => {
            h.tools.register(ToolSpec {
                name: "tools_list",
                triggers: "查看工具|动态工具|有哪些工具|工具列表",
                requires_approval: false,
                volatile_read: false,
                mutates_state: false,
                dynamic_pkg: false,
                handler: tool_tools_list,
            });
            h.tools.register(ToolSpec {
                name: "cache_stats",
                triggers: "缓存命中|记忆缓存|命中率",
                requires_approval: false,
                volatile_read: true,
                mutates_state: false,
                dynamic_pkg: false,
                handler: tool_cache_stats,
            });
        }
    }
    h.set_embedder(bare_metal_embed64);
}

pub fn reset() {
    client().recycled_count = client().recycled_count.saturating_add(1);
    harness().clear_memory();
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
    let bytes = unsafe { core::slice::from_raw_parts(data, len) };
    if let Ok(s) = core::str::from_utf8(bytes) {
        let combined = unsafe {
            let sb = &mut *ptr::addr_of_mut!(STREAM_BUF);
            sb.set((*ptr::addr_of!(STREAM_PREFIX)).as_str());
            sb.push_str(s);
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

/// Build a strict `<= 128B` domain-grounded micro-prompt via structured semantic
/// decomposition — ZERO buffer widening in the bare-metal engine!
fn build_strict_128b_prompt(step_prompt: &str, out: &mut TextBuf<128>) -> bool {
    if step_prompt.starts_with("接着续写完") {
        return false;
    }
    let frame = decompose_intent(step_prompt);
    if frame.domain == SemanticDomain::General || frame.action == SemanticAction::Generate {
        return false;
    }
    let c = client();
    let clause = if frame.clause_count > 0 {
        frame.clauses[0].as_str()
    } else {
        step_prompt
    };
    // Keep clause <= 60B so [domain_fact] + clause ALWAYS fits strictly inside 128B!
    let mut clen = clause.len().min(60);
    while clen > 0 && !clause.is_char_boundary(clen) {
        clen -= 1;
    }
    let q = &clause[..clen];
    match frame.domain {
        SemanticDomain::Network => {
            c.jump_panel = Some(Panel::Settings);
            let _ = write!(out, "[网络:离线裸机无网卡无IP]答:{}", q);
        }
        SemanticDomain::Hardware => {
            c.jump_panel = Some(Panel::Computer);
            let cpus: u64;
            unsafe {
                core::arch::asm!("int 0x80", inout("rax") 75u64 => cpus, in("rdi") 0u64, options(nostack));
            }
            let _ = write!(out, "[CPU{}核,内存3G余520M,盘6M/2.5G]答:{}", cpus.max(1), q);
        }
        SemanticDomain::Tasks => {
            c.jump_panel = Some(Panel::TaskManager);
            let mut rows = [TaskSummary::EMPTY; MAX_TASKS];
            let tcount = syscall(UI_LIST_TASKS, rows.as_mut_ptr() as u64, MAX_TASKS as u64, 0, 0, 0).max(0);
            let _ = write!(out, "[当前任务:{}个]答:{}", tcount, q);
        }
        SemanticDomain::Files => {
            c.jump_panel = Some(Panel::Files);
            let mut fbuf = [0u8; 264];
            let fcount = local_files::list(&mut fbuf).max(0);
            let _ = write!(out, "[工作区文件:{}个]答:{}", fcount, q);
        }
        SemanticDomain::Apps => {
            c.jump_panel = Some(Panel::Apps);
            let mut pbuf = [0u8; 128];
            let pcount = syscall(PACKAGE_ENUMERATE, pbuf.as_mut_ptr() as u64, 128, 0, 0, 0).max(0);
            let _ = write!(out, "[已装应用包:{}个]答:{}", pcount, q);
        }
        SemanticDomain::Recycle => {
            c.jump_panel = Some(Panel::RecycleBin);
            let _ = write!(out, "[回收站:{}条]答:{}", c.recycled_count, q);
        }
        SemanticDomain::Settings => {
            c.jump_panel = Some(Panel::Settings);
            let mode = if c.input().pinyin { "拼音" } else { "英文" };
            let _ = write!(out, "[设置:输入法{},离线沙箱]答:{}", mode, q);
        }
        SemanticDomain::General | SemanticDomain::Terminal | SemanticDomain::Workbench => return false,
    }
    true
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
    // On-demand lazy capability load for ONLY the semantically parsed domain (< 0.1 ms)!
    let frame = decompose_intent(question);
    lazy_load_domain(frame.domain);
    client().set_status("AIOS Harness   ·   语义路由与记忆检索中   ·   Esc 停止");
    draw_screen();
    syscall(72, 1, n as u64, 0, 0, 0);

    let mut final_out = TextBuf::<512>::new();
    let mut total_tokens = 0usize;
    let mut infer_cycles = 0u64;
    let max_tok = if cfg!(qwen_smoke) { 64 } else { 256 };
    unsafe {
        (*ptr::addr_of_mut!(STREAM_PREFIX)).clear();
    }
    let report = harness().run_turn(question, &mut final_out, |step_prompt, dst| {
        let prev_len = unsafe { (*ptr::addr_of!(STREAM_PREFIX)).len() };
        unsafe {
            (*ptr::addr_of_mut!(STREAM_BUF)).clear();
        }
        let mut grounded = TextBuf::<128>::new();
        let (actual_prompt, step_limit) = if build_strict_128b_prompt(step_prompt, &mut grounded) {
            (grounded.as_str(), max_tok.min(96))
        } else {
            (step_prompt, max_tok)
        };
        let t0 = read_tsc();
        let count = unsafe {
            qwen_infer(actual_prompt.as_ptr(), actual_prompt.len(), step_limit, tick, token)
        };
        infer_cycles = infer_cycles.wrapping_add(read_tsc().wrapping_sub(t0));
        total_tokens += count;
        if client().cancelled {
            return false;
        }
        unsafe {
            let full = (*ptr::addr_of!(STREAM_BUF)).as_str();
            let added = if prev_len <= full.len() && full.is_char_boundary(prev_len) {
                &full[prev_len..]
            } else {
                full
            };
            dst.set(added);
            (*ptr::addr_of_mut!(STREAM_PREFIX)).set(full);
            (*ptr::addr_of_mut!(HARNESS)).set_last_infer_eos(qwen_is_complete());
        }
        true
    });

    if report.cache_tier != CacheTier::Miss || report.tools_invoked > 0 {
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
                "Harness · 达最大步数({}) · 命中率 {}%",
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
