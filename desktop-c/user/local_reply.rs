//! Desktop queries and explicit actions run independently of model history.
use super::*;
use desktop_intent::Request;
use guest_info as info;

fn read(id: u64) -> Option<u64> {
    u64::try_from(syscall(info::READ, id, 0, 0, 0, 0)).ok()
}

fn describe(request: Request, out: &mut impl core::fmt::Write) -> Option<()> {
    use Request::*;
    match request {
        Network => match read(info::NIC_COUNT)? {
            0 => write!(out,"{}",desktop_intent::offline_reply(client().dialog.question())),
            n => {
                let id=read(info::FIRST_NIC)?;
                write!(out,"检测到 {n} 个 PCI 网络控制器，首个设备 {:04x}:{:04x}。工作台无法读取 IP、网关、DNS、MAC 或链路状态。",id&65535,id>>16)
            }
        },
        Host => write!(out,"AIOS 无法读取宿主机信息。"),
        Cpu => write!(out,"CPU 在线 {}核（逻辑核心）。",u64::try_from(syscall(75,0,0,0,0,0)).ok()?),
        Arch => write!(out,"处理器架构为 x86_64（64 位）。"),
        Ram => {
            let bytes=read(info::RAM_BYTES)?;
            let mb=bytes>>20;
            let hundredths=(bytes*100+(1<<29))>>30;
            if mb==0 {return None;}
            write!(out,"UEFI 可见内存 {mb} MiB（约 {}.{:02} GiB），未统计实时可用量。",hundredths/100,hundredths%100)
        }
        Storage => {
            write!(out,"UEFI 检测到 {} 块磁盘。",read(info::DISK_COUNT)?).ok()?;
            if let (Some(boot),Some(data))=(read(info::BOOT_BYTES),read(info::DATA_BYTES)) {
                if boot>0 && data>0 {
                    write!(out,"启动盘 {} MiB，数据盘 {} MiB。",boot>>20,data>>20).ok()?;
                }
            }
            {let bytes=read(info::MODEL_BYTES)?;write!(out,"模型盘 {} MiB（约 {}.{:02} GB）。",bytes>>20,bytes/1_000_000_000,(bytes%1_000_000_000+5_000_000)/10_000_000)}
        }
        Screen => {
            let size=read(info::SCREEN)?;
            write!(out,"当前显示分辨率 {}×{} 像素。",size>>32,size as u32)
        }
        Audio => write!(out,"启动时检测到 {} 个 PCI 音频控制器。",read(info::AUDIO_COUNT)?),
        Usb => write!(out,"启动时检测到 {} 个 PCI USB 控制器。",read(info::USB_COUNT)?),
        Mouse => write!(out,"当前鼠标使用{}定位。",if read(info::ABSOLUTE_MOUSE)?==1 {"绝对"}else{"相对"}),
        SecureBoot => write!(out,"UEFI 安全启动已{}。",if read(info::SECURE_BOOT)?==1 {"开启"}else{"关闭"}),
        Platform => {
            let v=core::arch::x86_64::__cpuid(0x40000000);
            if (v.ebx,v.ecx,v.edx)!=(0x61774d56,0x4d566572,0x65726177) {return None;}
            write!(out,"运行于 VMware 虚拟机。")
        }
        Avx => {
            let supported=core::arch::x86_64::__cpuid_count(7,0).ebx & 32 != 0;
            write!(out,"来宾 CPU {} AVX2。",if supported {"支持"}else{"未报告支持"})
        }
        Input => write!(out,"当前输入法为{}。",if client().input().pinyin {"中文拼音"} else {"英文"}),
        Text(t) => write!(out,"{t}"),
        _=>return None,
    }.ok()
}

pub(crate) fn computer_lines() -> [TextBuffer; 4] {
    let mut rows = [TextBuffer::new(); 4];
    for (index, req) in [Request::Cpu, Request::Ram, Request::Storage]
        .into_iter()
        .enumerate()
    {
        if describe(req, &mut rows[index]).is_none() {
            let _ = write!(rows[index], "数据不可用");
        }
    }
    let _ = match read(info::NIC_COUNT) {
        Some(0) => write!(rows[3], "网络离线，未检测到 PCI 网卡。"),
        Some(n) => write!(rows[3], "PCI 网络控制器 {n} 个，链路状态未知。"),
        None => write!(rows[3], "网卡状态未知。"),
    };
    rows
}

fn dispatch(domain: SemanticDomain, args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    use SemanticDomain::*;
    let name = match domain {
        Workbench => "open_workbench",
        Terminal => "open_terminal",
        Hardware => "open_computer",
        Files => "open_files",
        Tasks if args == "approve" => "task_approve",
        Tasks => "tasks_list",
        Recycle => "recycle_bin",
        Apps => "apps_list",
        Settings => "open_settings",
        General | Network => return ToolOutcome::Failed,
    };
    lazy_load_domain(domain);
    harness().execute_selected(name, args, out)
}

fn window(action: desktop_intent::WindowAction, out: &mut TextBuf<512>) -> ToolOutcome {
    use desktop_intent::WindowAction::*;
    use SemanticDomain as D;
    let c=client();
    let terminal=c.mode==Mode::Terminal;
    match action {
        Desktop => { c.minimized=true; c.mode=Mode::Graphic; c.panel=Panel::Desktop; }
        Close(Some(D::Terminal)) => { c.minimized=true; c.maximized=false; c.mode=Mode::Graphic; }
        Close(None) | Minimize if terminal => { c.minimized=true; c.maximized=false; c.mode=Mode::Graphic; }
        Maximize | Restore if terminal => c.maximized=action==Maximize,
        Close(domain) => {
            let p=match domain {
                None=>c.panel,
                Some(D::Workbench)=>Panel::Chat, Some(D::Hardware)=>Panel::Computer,
                Some(D::Files)=>Panel::Files, Some(D::Tasks)=>Panel::TaskManager,
                Some(D::Recycle)=>Panel::RecycleBin, Some(D::Apps)=>Panel::Apps,
                Some(D::Settings)=>Panel::Settings, _=>return ToolOutcome::Failed
            };
            c.close_panel(p);
        }
        Minimize=>c.panel=Panel::Desktop,
        Maximize | Restore if c.panel!=Panel::Desktop=>c.app_maximized=action==Maximize,
        Split(on) if !terminal && c.panel!=Panel::Desktop=>{
            if c.split_panel.is_some()!=on {c.toggle_split();}
        }
        _=>{out.set("请先打开图形窗口");return ToolOutcome::Failed;}
    }
    out.set("已处理窗口操作。");
    ToolOutcome::Completed
}

pub(super) fn answer(req: Request, out: &mut TextBuf<512>) -> ToolOutcome {
    use Request::*;
    match req {
        Window(action) => return window(action,out),
        Open(plan) => {
            for &target in plan.steps() {
                let result = dispatch(target, "open", out);
                if result != ToolOutcome::Completed {
                    return result;
                }
            }
        }
        Approve => return dispatch(SemanticDomain::Tasks, "approve", out),
        ClearRecycle => return dispatch(SemanticDomain::Recycle, "clear", out),
        ToggleInput => return dispatch(SemanticDomain::Settings, "toggle", out),
        Recycle => return tool_recycle_bin("", out),
        Files => return tool_open_files("", out),
        Tasks => return tool_tasks_list("", out),
        Apps => {
            let args = if desktop_intent::brief_query(client().dialog.question()) {
                "brief"
            } else {
                ""
            };
            return tool_apps_list(args, out);
        }
        Cache if desktop_intent::brief_query(client().dialog.question()) => {
            let stats = harness().memory.stats();
            let _ = write!(out, "查询{}次，命中率{}%。", stats.lookups, stats.hit_rate_pct());
        }
        Ram if desktop_intent::brief_query(client().dialog.question()) => match read(info::RAM_BYTES) {
            Some(n) if n > 0 => {
                let _ = write!(out, "UEFI 可见 {} MiB。", n >> 20);
            }
            _ => out.set("可见内存未知。"),
        },
        Storage if desktop_intent::brief_query(client().dialog.question()) => {
            let q = client().dialog.question();
            let (label, key) = if q.contains("启动") || q.contains("ESP") || q.contains("esp") {
                ("启动盘", info::BOOT_BYTES)
            } else if q.contains("持久") || q.contains("数据盘") {
                ("数据盘", info::DATA_BYTES)
            } else if q.contains("模型") {
                ("模型盘", info::MODEL_BYTES)
            } else {
                ("磁盘", info::DISK_COUNT)
            };
            match read(key) {
                Some(n) if key == info::DISK_COUNT => {
                    let _ = write!(out, "检测到 {n} 块磁盘。");
                }
                Some(n) if n > 0 => {
                    let _ = write!(out, "{label} {} MiB。", n >> 20);
                }
                _ => out.set("磁盘信息未知。"),
            }
        }
        Tools => {
            lazy_load_domain(SemanticDomain::Apps);
            return tool_tools_list("", out);
        }
        Cache => return tool_cache_stats("", out),
        Hardware => {
            for row in computer_lines() {
                out.push_str(row.as_str());
            }
        }
        _ => {
            if describe(req, out).is_none() {
                out.set("工作台无法读取这项来宾数据，当前状态未知。");
            }
        }
    }
    ToolOutcome::Completed
}
