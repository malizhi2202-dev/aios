use super::*;

const WHITE: u32 = 0xffffff;
const INK: u32 = 0x152c43;
const MUTED: u32 = 0x617589;
const TEAL: u32 = 0x007b70;
const MINT: u32 = 0xdff4ef;
const SOFT: u32 = 0xf1f5f9;
const RULE: u32 = 0xe2e9ef;
const NIGHT: u32 = 0x101e32;
const LIGHT: u32 = 0x75e4ca;

struct Frame {
    commands: [DrawCommand; 32],
    storage: [[u8; 128]; 32],
    n: usize,
    failed: bool,
}

impl Frame {
    fn flush(&mut self, last: bool) {
        if self.failed || self.n == 0 {
            return;
        }
        self.failed =
            syscall(UI_DRAW, self.commands.as_ptr() as u64, self.n as u64, if last { 2 } else { 1 }, 0, 0) != 0;
        self.n = 0;
    }

    fn add(&mut self, mut cmd: DrawCommand, text: &str) {
        if self.n == 32 {
            self.flush(false);
        }
        if self.failed {
            return;
        }
        if !text.is_empty() {
            let bytes = &mut self.storage[self.n];
            bytes[..text.len()].copy_from_slice(text.as_bytes());
            cmd.text_ptr = bytes.as_ptr() as u64;
            cmd.text_len = text.len() as u32;
        }
        self.commands[self.n] = cmd;
        self.n += 1;
    }

    fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, r: u32, color: u32) {
        self.add(
            DrawCommand {
                opcode: 3,
                x,
                y,
                width: w as u32,
                height: h as u32,
                color: color | (r << 24),
                ..DrawCommand::EMPTY
            },
            "",
        );
    }

    fn text(&mut self, x: i32, y: i32, font: u32, color: u32, value: &str) {
        if value.is_empty() {
            return;
        }
        self.add(
            DrawCommand { opcode: 4, x, y, color: color | (font << 24), ..DrawCommand::EMPTY },
            tail(value, 128),
        );
    }

    fn icon(&mut self, x: i32, y: i32, color: u32, value: &str) {
        self.text(x, y, 5, color, value);
    }

    fn button(&mut self, s: &Client, x: i32, y: i32, w: i32, h: i32) {
        let color = if !s.hover(x, y, w, h) {
            TEAL
        } else if s.down {
            0x00594f
        } else {
            0x009588
        };
        self.rect(x, y, w, h, 11, color);
    }

    fn editor(&mut self, x: i32, y: i32, width: i32, editor: &ShellLineEditor, shell: bool, focus: bool) {
        let line = editor.line();
        let cursor = editor.cursor_byte();
        let mut start = cursor;
        let mut dx = 0;
        for (i, c) in line[..cursor].char_indices().rev() {
            let w = advance(c, shell);
            if dx + w > width || cursor - i > 124 {
                break;
            }
            dx += w;
            start = i;
        }
        let mut end = cursor;
        let mut total = dx;
        for c in line[cursor..].chars() {
            total += advance(c, shell);
            if total > width || end - start + c.len_utf8() > 128 {
                break;
            }
            end += c.len_utf8();
        }
        self.text(x, y, if shell { 4 } else { 1 }, if shell { WHITE } else { INK }, &line[start..end]);
        if focus {
            self.rect(
                x + dx - 1,
                y + 3,
                if shell && cursor == line.len() { 8 } else { 2 },
                18,
                0,
                if shell { LIGHT } else { TEAL },
            );
        }
    }

    fn base(&mut self, s: &Client) {
        let sw = 1280 - s.inset;
        let end = sw - 30;
        self.add(DrawCommand { opcode: 5, width: 1280, height: 800, ..DrawCommand::EMPTY }, "");
        self.icon(24, 16, LIGHT, "◈");
        self.text(54, 11, 2, WHITE, "AIOS");
        self.rect(120, 19, 1, 15, 0, 0x798fa8);
        self.text(138, 14, 1, WHITE, "AI 原生桌面");
        self.icon(end - 240, 16, WHITE, "⌨");
        self.text(end - 212, 15, 0, WHITE, if s.input().pinyin { "中文 · 拼音" } else { "英文 · 直接输入" });
        self.rect(end - 91, 23, 7, 7, 4, LIGHT);
        self.text(end - 74, 15, 0, WHITE, "系统运行中");

        // Windows-style full-width bottom taskbar:
        // [Desktop] [Global AI Harness Input + Send] [8 Pinned Apps]
        let top = s.dock_top();
        let bar_x = 12;
        let bar_w = sw - 24;
        self.rect(bar_x, top, bar_w, 56, 16, 0x10253b);

        // 1. Start / Desktop button
        let desk_active = s.mode == Mode::Graphic && s.panel == Panel::Desktop;
        self.rect(
            bar_x + 6,
            top + 7,
            72,
            42,
            12,
            if desk_active { 0x204653 } else if s.hover(bar_x + 6, top + 7, 72, 42) { 0x233c52 } else { 0x17324a },
        );
        self.icon(bar_x + 15, top + 18, if desk_active { LIGHT } else { WHITE }, "◈");
        self.text(bar_x + 38, top + 16, 0, if desk_active { LIGHT } else { WHITE }, "桌面");

        // 2. Embedded Global AIOS Harness Input Bar
        let in_x = bar_x + 84;
        let in_w = 370;
        let active_in = s.mode == Mode::Graphic;
        self.rect(in_x, top + 7, in_w, 42, 12, if active_in { 0x2f6b69 } else { 0x22384e });
        self.rect(in_x + 1, top + 8, in_w - 2, 40, 11, 0xf7fafc);
        if s.sessions.current().chat.line.line().is_empty() {
            self.text(
                in_x + 12,
                top + 17,
                0,
                MUTED,
                if s.input().pinyin { "问 AIOS / 打开应用 (拼音)" } else { "Ask AIOS / Open App (EN)" },
            );
        }
        self.editor(in_x + 10, top + 16, in_w - 58, &s.sessions.current().chat.line, false, active_in);
        self.button(s, in_x + in_w - 44, top + 11, 38, 34);
        self.icon(in_x + in_w - 31, top + 18, WHITE, "↑");

        // 3. 8 Pinned App Buttons on Taskbar
        let apps_x = bar_x + 462;
        let step = ((bar_w - 466) / 8).max(56);
        let active_idx: Option<usize> = if s.mode == Mode::Terminal {
            Some(1)
        } else {
            match s.panel {
                Panel::Desktop => None,
                Panel::Chat => Some(0),
                Panel::Computer => Some(2),
                Panel::Files => Some(3),
                Panel::TaskManager => Some(4),
                Panel::RecycleBin => Some(5),
                Panel::Apps => Some(6),
                Panel::Settings => Some(7),
            }
        };
        for (i, label) in ["工作台", "终端", "电脑", "文件", "任务", "回收", "应用", "设置"].iter().enumerate() {
            let x = apps_x + i as i32 * step;
            let w = step - 4;
            let is_act = active_idx == Some(i);
            let is_running = match i {
                0 => (s.open_apps & Panel::Chat.bit()) != 0,
                1 => !s.minimized,
                2 => (s.open_apps & Panel::Computer.bit()) != 0,
                3 => (s.open_apps & Panel::Files.bit()) != 0,
                4 => (s.open_apps & Panel::TaskManager.bit()) != 0,
                5 => (s.open_apps & Panel::RecycleBin.bit()) != 0,
                6 => (s.open_apps & Panel::Apps.bit()) != 0,
                _ => (s.open_apps & Panel::Settings.bit()) != 0,
            };
            let color = if is_act {
                self.rect(x, top + 7, w, 42, 11, 0x204653);
                LIGHT
            } else {
                if s.hover(x, top + 7, w, 42) {
                    self.rect(x, top + 7, w, 42, 11, 0x233c52);
                }
                WHITE
            };
            self.text(x + 8, top + 17, 0, color, label);
            if is_running {
                self.rect(x + 12, top + 45, (w - 24).max(16), 3, 2, LIGHT);
            }
        }
    }

    fn sidebar(&mut self, s: &Client) {
        let sw = 1280 - s.inset;
        // Draw desktop icons on the left when on Desktop OR single windowed app (hide in split/maximized for clean wide layout!)
        if s.panel == Panel::Desktop || (!s.app_maximized && s.split_panel.is_none()) {
            const ICONS: [(&str, &str); 8] = [
                ("▣", "我的电脑"),
                ("▤", "资源管理器"),
                ("▧", "任务管理器"),
                ("▢", "回收站"),
                ("◈", "工作台"),
                ("▣", "终端"),
                ("▦", "应用中心"),
                ("⚙", "系统设置"),
            ];
            for (i, (sym, name)) in ICONS.iter().enumerate() {
                let col = (i % 2) as i32;
                let row = (i / 2) as i32;
                let ix = 24 + col * 114;
                let iy = 70 + row * 108;
                let hot = s.hover(ix, iy, 102, 92);
                self.rect(ix, iy, 102, 92, 14, if hot { 0x22435e } else { 0x132b42 });
                self.rect(ix + 29, iy + 12, 44, 44, 12, 0x1e4a57);
                self.icon(ix + 41, iy + 24, LIGHT, sym);
                self.text(ix + 14, iy + 64, 0, WHITE, name);
            }
        }
        if s.panel == Panel::Desktop {
            return;
        }
        let (wx, wy, ww, wh) = s.app_rect(sw);
        self.rect(wx, wy + 3, ww, wh, 18, 0x14374f);
        self.rect(wx, wy, ww, wh, 18, WHITE);
        // Optional second simultaneous side-by-side app window!
        if let Some(sp) = s.split_panel.filter(|_| !s.app_maximized) {
            let (sx, sy, sw2, sh) = s.split_rect(sw);
            self.rect(sx, sy + 3, sw2, sh, 18, 0x14374f);
            self.rect(sx, sy, sw2, sh, 18, 0xf6fafb);
            let stitle = match sp {
                Panel::Chat => "分屏 · 工作台",
                Panel::Computer => "分屏 · 我的电脑",
                Panel::Files => "分屏 · 资源管理器",
                Panel::TaskManager => "分屏 · 任务管理器",
                Panel::RecycleBin => "分屏 · 回收站",
                Panel::Apps => "分屏 · 应用中心",
                Panel::Settings => "分屏 · 系统设置",
                Panel::Desktop => "分屏",
            };
            self.text(sx + 20, 74, 1, TEAL, stitle);
            self.rect(sx + sw2 - 48, 70, 32, 32, 9, SOFT);
            self.text(sx + sw2 - 38, 76, 1, 0xbc452e, "X");
            self.rect(sx + 20, 114, sw2 - 40, 1, 0, RULE);
            match sp {
                Panel::Computer => {
                    let cpus: u64;
                    unsafe { core::arch::asm!("int 0x80", inout("rax") 75u64 => cpus, in("rdi") 0u64, options(nostack)); }
                    let mut l1 = TextBuffer::new();
                    let _ = write!(l1, "CPU: {} 核 SMP (AVX2+FMA)", cpus.max(1));
                    self.text(sx + 20, 136, 0, INK, l1.as_str());
                    self.text(sx + 20, 168, 0, INK, "内存: 3072 MB (剩余 ~520 MB)");
                    self.text(sx + 20, 200, 0, INK, "存储: ESP 6M / 模型 2.5G / 数据 4M");
                    self.text(sx + 20, 232, 0, TEAL, "网络: 离线裸机安全沙箱");
                }
                Panel::TaskManager => {
                    let mut l1 = TextBuffer::new();
                    let _ = write!(l1, "实时任务数: {}", s.task_count);
                    self.text(sx + 20, 136, 0, TEAL, l1.as_str());
                    for (i, t) in s.tasks[..s.task_count].iter().take(6).enumerate() {
                        let mut row = TextBuffer::new();
                        let _ = write!(row, "#{:02} {}", t.handle, head(s.title(t), 18));
                        self.text(sx + 20, 172 + i as i32 * 36, 0, INK, row.as_str());
                    }
                }
                Panel::Chat => {
                    self.text(sx + 20, 136, 0, TEAL, head(s.dialog.question(), 22));
                    self.text(sx + 20, 172, 0, INK, head(s.dialog.reply(), 24));
                }
                Panel::RecycleBin => {
                    let mut l1 = TextBuffer::new();
                    let _ = write!(l1, "已回收记录: {} 条", s.recycled_count);
                    self.text(sx + 20, 136, 0, INK, l1.as_str());
                }
                Panel::Settings => {
                    self.text(sx + 20, 136, 0, INK, if s.input().pinyin { "输入法: 中文拼音" } else { "输入法: 英文" });
                    self.text(sx + 20, 168, 0, MUTED, "点击此分屏窗口可切回主屏");
                }
                _ => {
                    for (i, row) in s.rows.iter().enumerate().filter(|(_, r)| r.len > 0).take(6) {
                        self.text(sx + 20, 136 + i as i32 * 36, 0, INK, head(row.as_str(), 22));
                    }
                }
            }
            self.text(sx + 20, 654, 0, MUTED, "点击窗口切换到主屏 · 点击 X 关闭分屏");
        }
    }

    fn main(&mut self, s: &Client, status: &str) {
        let sw = 1280 - s.inset;
        if s.panel == Panel::Desktop {
            // Right-side clean AIOS Harness live status card on Desktop
            let cx = sw - 380;
            self.rect(cx, 72, 348, 224, 18, 0x10253b);
            self.icon(cx + 22, 94, LIGHT, "◈");
            self.text(cx + 50, 92, 2, WHITE, "AIOS Agent Harness");
            self.rect(cx + 22, 130, 304, 1, 0, 0x26435e);
            #[cfg(guest_qwen)]
            {
                let (hr, lookups, tok_x10, tools) = model_ui::telemetry_snapshot();
                let mut l1 = TextBuffer::new();
                let _ = write!(l1, "动态工具: {} 个   ·   缓存命中率: {}%", tools, hr);
                self.text(cx + 22, 148, 0, LIGHT, l1.as_str());
                let mut l2 = TextBuffer::new();
                let _ = write!(l2, "记忆查询: {} 次   ·   最近速率: {}.{} tok/s", lookups, tok_x10 / 10, tok_x10 % 10);
                self.text(cx + 22, 178, 0, WHITE, l2.as_str());
            }
            self.text(cx + 22, 212, 0, 0xb4c7d8, "点击左侧图标，或在底部任务栏直接输入：");
            self.text(cx + 22, 238, 0, LIGHT, "“打开我的电脑” / “查看任务” / “打开终端”");
            if !status.is_empty() {
                self.text(cx + 22, 266, 0, 0xd8eceb, head(status, 38));
            }
            return;
        }

        let (wx, _wy, ww, _wh) = s.app_rect(sw);
        let (a, b) = (wx + 24, wx + ww - 24);
        let mid = (a + b) / 2;
        let selected = s.recent[..s.recent_len].iter().find(|t| s.focused(t));
        let title = if s.split_panel.is_some() && !s.app_maximized {
            match s.panel {
                Panel::Desktop => "桌面",
                Panel::Chat => "工作台",
                Panel::Computer => "我的电脑",
                Panel::Files => "文件",
                Panel::TaskManager => "任务",
                Panel::RecycleBin => "回收站",
                Panel::Apps => "应用",
                Panel::Settings => "设置",
            }
        } else {
            match s.panel {
                Panel::Desktop => "桌面",
                Panel::Chat if selected.is_some() => "工作台 · 任务对话",
                Panel::Chat => "工作台 · AIOS Harness",
                Panel::Computer => "我的电脑 · 系统硬件",
                Panel::Files => "资源管理器 · 工作区文件",
                Panel::TaskManager => "任务管理器 · Harness 监控",
                Panel::RecycleBin => "回收站",
                Panel::Apps => "应用中心 · 动态包",
                Panel::Settings => "系统设置",
            }
        };
        self.text(a, 74, 2, INK, title);
        // Windows-style Title Bar Controls: Split `分`, Minimize `─`, Maximize/Restore `□`/`▢`, Close `X`
        let split_hot = s.hover(b - 156, 70, 34, 34);
        self.rect(b - 156, 70, 34, 34, 10, if s.split_panel.is_some() || split_hot { 0xd8eceb } else { SOFT });
        self.text(b - 147, 77, 0, if s.split_panel.is_some() || split_hot { TEAL } else { MUTED }, "分");

        let min_hot = s.hover(b - 116, 70, 34, 34);
        self.rect(b - 116, 70, 34, 34, 10, if min_hot { 0xd8eceb } else { SOFT });
        self.icon(b - 107, 79, if min_hot { TEAL } else { MUTED }, "─");

        let max_hot = s.hover(b - 76, 70, 34, 34);
        self.rect(b - 76, 70, 34, 34, 10, if max_hot { 0xd8eceb } else { SOFT });
        self.icon(b - 67, 79, if max_hot { TEAL } else { MUTED }, if s.app_maximized { "▢" } else { "□" });

        let close_hot = s.hover(b - 36, 70, 34, 34);
        self.rect(b - 36, 70, 34, 34, 10, if close_hot { 0xfde2e2 } else { SOFT });
        self.text(b - 25, 76, 1, if close_hot { 0xbc452e } else { MUTED }, "X");
        self.rect(a, 114, b - a, 1, 0, RULE);

        if s.panel == Panel::Computer {
            let cpus: u64;
            unsafe {
                core::arch::asm!("int 0x80", inout("rax") 75u64 => cpus, in("rdi") 0u64, options(nostack));
            }
            let mut cpu_line = TextBuffer::new();
            let _ = write!(cpu_line, "处理器：{} 核裸机 SMP（AVX2 + FMA / AVX-512 VNNI 自动分级）", cpus.max(1));
            for (i, line) in [
                cpu_line.as_str(),
                "内存：3072 MB 物理内存（模型+内核 ~2550 MB · 剩余可用 ~520 MB）",
                "本地模型：Qwen3-4B Q4_K_M（2.50 GB，启动 SHA-256 校验通过）",
                "存储卷：ESP 启动盘 (6 MB) · 模型只读盘 (2.5 GB) · 持久化盘 (4 MB)",
                "内核特性：零 XSAVE SMP 快路径 · AR5 事务审批 · 11 种混合精度内核",
            ].iter().enumerate() {
                let y = 142 + i as i32 * 56;
                self.rect(a, y, b - a, 46, 12, SOFT);
                self.icon(a + 16, y + 14, TEAL, "▣");
                self.text(a + 48, y + 13, 1, INK, line);
            }
            return;
        }

        if s.panel == Panel::TaskManager {
            #[cfg(guest_qwen)]
            {
                let (hr, lookups, tok_x10, tools) = model_ui::telemetry_snapshot();
                self.rect(a, 132, b - a, 62, 12, MINT);
                let mut perf = TextBuffer::new();
                let _ = write!(
                    perf,
                    "Harness 性能监控  ·  {}.{} tok/s  ·  缓存命中率 {}% ({}次)  ·  动态工具 {} 个",
                    tok_x10 / 10, tok_x10 % 10, hr, lookups, tools
                );
                self.text(a + 18, 152, 1, TEAL, perf.as_str());
            }
            self.text(a, 212, 1, INK, "实时任务列表（点击可选中，Ctrl+A 审批 / Ctrl+X 取消）");
            if s.task_count == 0 {
                self.rect(a, 250, b - a, 60, 12, SOFT);
                self.text(a + 20, 270, 1, MUTED, "当前无任务。可在底部输入框发 echo:hello 或 approve:demo 创建任务。");
            }
            for (i, t) in s.tasks[..s.task_count].iter().take(7).enumerate() {
                let y = 248 + i as i32 * 52;
                let (color, bg) = match t.status {
                    2 => (0x995716, 0xffeed5),
                    5 => (TEAL, 0xd7f1ea),
                    _ => (MUTED, 0xe7edf4),
                };
                self.rect(a, y, b - a, 44, 11, if s.focused(t) { 0xd8eceb } else { SOFT });
                let mut row = TextBuffer::new();
                let _ = write!(row, "#{:02}   {}", t.handle, head(s.title(t), 36));
                self.text(a + 18, y + 12, 1, INK, row.as_str());
                self.rect(b - 96, y + 8, 82, 28, 10, bg);
                self.text(b - 78, y + 12, 0, color, task_status(t.status));
            }
            return;
        }

        if s.panel == Panel::RecycleBin {
            self.rect(a, 148, b - a, 92, 14, SOFT);
            let mut info = TextBuffer::new();
            let _ = write!(info, "回收站中共有 {} 条已清空对话/已归档临时记录。", s.recycled_count);
            self.text(a + 22, 174, 1, INK, info.as_str());
            self.text(a + 22, 206, 0, MUTED, "你也可以在底部输入框或终端直接说“清空回收站”。");
            self.button(s, a, 264, 150, 42);
            self.text(a + 30, 274, 1, WHITE, "清空回收站");
            return;
        }

        if s.panel != Panel::Chat {
            if s.panel == Panel::Settings {
                self.text(a, 145, 1, INK, "输入偏好");
                self.rect(a, 184, b - a, 60, 12, SOFT);
                self.icon(a + 18, 204, TEAL, "⌨");
                self.text(a + 54, 202, 1, INK, "中文拼音");
                self.text(b - 192, 203, 0, MUTED, "Tab / 点击切换");
                self.rect(b - 66, 201, 46, 26, 13, if s.input().pinyin { TEAL } else { 0x91a5b8 });
                self.rect(b - if s.input().pinyin { 43 } else { 63 }, 204, 20, 20, 10, WHITE);
                self.text(a, 276, 1, INK, "快捷键");
                for (i, (name, key)) in [
                    ("上下滚动长文本", "PageUp / PageDown"),
                    ("打开/切换终端", "Ctrl + T"),
                    ("打开资源管理器 / 应用", "Ctrl + F / Ctrl + P"),
                    ("新对话（清空私有记忆）", "Ctrl + N"),
                    ("批准或取消任务", "Ctrl + A / Ctrl + X"),
                ]
                .iter()
                .enumerate()
                {
                    let y = 320 + i as i32 * 44;
                    self.text(a, y, 0, MUTED, name);
                    self.text(b - 180, y, 0, INK, key);
                }
                return;
            }
            let files = s.panel == Panel::Files;
            let mut subtitle = TextBuffer::new();
            if let Some(t) = selected.filter(|_| files) {
                let _ = write!(subtitle, "任务 {}   /   工作区 {}     ·     只读", t.handle, t.workspace);
            } else {
                let _ = subtitle.write_str(if files {
                    "本地工作区    ·    在底部输入框说“创建文件”可新建"
                } else {
                    "已安装应用包（已自动动态注册为 Harness 可调用工具）"
                });
            }
            self.text(a, 136, 0, MUTED, subtitle.as_str());
            for (i, row) in s.rows.iter().enumerate().filter(|(_, r)| r.len > 0) {
                let y = 178 + i as i32 * 56;
                self.rect(a, y, b - a, 48, 12, SOFT);
                self.icon(a + 16, y + 14, TEAL, if files { "▤" } else { "▦" });
                self.text(a + 52, y + 13, 1, INK, head(row.as_str(), 44));
            }
            return;
        }

        // Panel::Chat (工作台 App Window) — Full-height scrollable Harness view!
        self.text(b - 258, 78, 1, TEAL, "＋ 新对话");
        if let Some(t) = selected {
            let request = s.title(t);
            let w = (request.chars().map(|c| if c.is_ascii() { 10 } else { 16 }).sum::<i32>() + 38)
                .clamp(112, b - a - 50);
            self.rect(b - w, 134, w, 48, 15, MINT);
            self.text(b - w + 18, 146, 1, INK, head(request, 38));
            self.icon(a, 206, TEAL, "◈");
            self.text(a + 30, 204, 1, TEAL, "AIOS");
            let mut info = TextBuffer::new();
            let _ = write!(info, "任务 {}    /    工作区 {}    ·    {}", t.handle, t.workspace, task_status(t.status));
            self.text(a, 244, 1, INK, info.as_str());
            self.rect(a, 286, b - a, 150, 14, SOFT);
            let result = core::str::from_utf8(&s.result[..s.result_len]).unwrap_or("Non-UTF-8 result");
            self.text(a + 22, 306, 1, INK, match t.status { 2 => "需要你的批准才能继续执行", 5 => "任务结果", 6 => "任务已取消", _ => "任务状态" });
            if t.status == 2 && s.live(t) {
                self.button(s, a + 22, 376, 122, 40);
                self.text(a + 51, 384, 1, WHITE, "批准执行");
                self.text(a + 170, 384, 1, MUTED, "取消任务");
            } else {
                self.text(a + 22, 344, 1, TEAL, tail(result, 48));
            }
        } else if !s.dialog.question().is_empty() {
            let question = head(s.dialog.question(), 40);
            let width = (question.chars().map(|c| if c.is_ascii() { 10 } else { 17 }).sum::<i32>() + 40).clamp(100, b - a - 40);
            self.rect(b - width, 130, width, 46, 14, MINT);
            self.text(b - width + 18, 142, 1, INK, question);
            self.icon(a, 196, TEAL, "◈");
            self.text(a + 30, 194, 1, TEAL, if s.big_model { "Qwen3 4B · AIOS Harness" } else { "AIOS · 本地模型" });

            let reply = s.dialog.reply();
            let text_w = b - a - 48;
            let mut rest = reply;
            let mut spans = [(0usize, 0usize); 48];
            let mut total_lines = 0usize;
            let mut off = 0usize;
            while !rest.is_empty() && total_lines < spans.len() {
                let mut width = 0;
                let mut end = 0;
                for c in rest.chars() {
                    width += if c.is_ascii() { 11 } else { 18 };
                    if width > text_w { break; }
                    end += c.len_utf8();
                    if c == '\n' || end >= 120 { break; }
                }
                if end == 0 {
                    end = rest.chars().next().map_or(0, char::len_utf8);
                }
                spans[total_lines] = (off, off + end);
                total_lines += 1;
                off += end;
                rest = &rest[end..];
            }
            const VISIBLE: usize = 16;
            let max_scroll = total_lines.saturating_sub(VISIBLE);
            let scroll_up = s.reply_scroll.min(max_scroll);
            let start_line = max_scroll - scroll_up;
            let end_line = (start_line + VISIBLE).min(total_lines);
            for (row, &(s0, s1)) in spans[start_line..end_line].iter().enumerate() {
                self.text(a, 232 + row as i32 * 24, 1, INK, reply[s0..s1].trim_end());
            }
            if let Some(jp) = s.jump_panel {
                let label = match jp {
                    Panel::Computer => "前往：我的电脑",
                    Panel::Files => "前往：资源管理器",
                    Panel::TaskManager => "前往：任务管理器",
                    Panel::RecycleBin => "前往：回收站",
                    Panel::Apps => "前往：应用中心",
                    Panel::Settings => "前往：系统设置",
                    _ => "前往对应应用",
                };
                self.button(s, a, 570, 224, 38);
                self.text(a + 22, 579, 1, WHITE, label);
            }
            // On-screen Up/Down Scroll Controls when content exceeds 16 lines (or always clickable!)
            if total_lines > VISIBLE {
                let sx = b - 34;
                self.rect(sx, 232, 30, 32, 8, if s.hover(sx, 232, 30, 32) { 0xd8eceb } else { SOFT });
                self.text(sx + 7, 238, 0, TEAL, "上");
                self.rect(sx, 578, 30, 32, 8, if s.hover(sx, 578, 30, 32) { 0xd8eceb } else { SOFT });
                self.text(sx + 7, 584, 0, TEAL, "下");
                let mut pg = TextBuffer::new();
                let _ = write!(pg, "{}-{}/{}行  PageUp/Down滚动", start_line + 1, end_line, total_lines);
                self.text(a, 622, 0, MUTED, pg.as_str());
            } else {
                self.text(a, 622, 0, MUTED, "Ctrl+左右键翻看最近 6 轮 · 底部任务栏随时继续输入");
            }
        } else {
            self.text(mid - 28, 190, 6, TEAL, "✦");
            self.text(mid - 110, 260, 3, INK, "工作台已就绪");
            self.text(mid - 160, 308, 1, MUTED, "请在底部任务栏输入框直接发问或调用应用");
        }
        if !status.is_empty() {
            self.text(a, 654, 0, TEAL, head(status, 68));
        }
    }
    fn shell(&mut self, s: &Client, status: &str) {
        if s.minimized {
            return;
        }
        let (x, y, w, h) = s.window();
        let active = s.mode == Mode::Terminal;
        self.rect(x, y + 3, w, h, 18, 0x0c3446);
        self.rect(x, y, w, h, 18, if active { LIGHT } else { 0x35485c });
        self.rect(x + 1, y + 1, w - 2, h - 2, 17, NIGHT);
        self.icon(x + 24, y + 21, LIGHT, "▣");
        self.text(x + 55, y + 19, 1, WHITE, "终端   /   AIOS Shell");
        self.icon(x + w - 122, y + 21, 0xb3c7d9, "─");
        self.icon(x + w - 84, y + 21, 0xb3c7d9, if s.maximized { "▢" } else { "□" });
        self.text(x + w - 44, y + 18, 1, 0xf28b82, "X");
        self.rect(x + 22, y + 60, w - 44, 1, 0, 0x304257);
        if active && s.help {
            for (i,(cmd,meaning)) in [
                ("tasks","查看任务编号"),("ls","本地文件"),("create a.txt Hello","创建并确认"),
                ("cat a.txt","读取文件"),("task run echo:hello","提交任务"),("task run approve:hi","发起审批"),("task show 2","按编号查看"),
                ("task approve 2","批准待审任务"),("task cancel 2","取消待审任务"),
                ("task export 2 a.txt","导出结果"),("apps","查看应用")
            ].iter().enumerate(){
                let yy=y+64+i as i32*19;
                self.text(x+22,yy,4,LIGHT,cmd);
                self.text(x+283,yy,0,0xc6d7df,meaning);
            }
            self.text(x+25,y+276,4,LIGHT,"aios >");
            self.editor(x+98,y+276,w-128,&s.sessions.current().shell.line,true,true);
            self.text(x+25,y+h-42,0,0xacc5d4,"用 tasks 查编号，示例中的 2 换成实际编号");
            return;
        }
        self.text(x + 25, y + 72, 4, LIGHT, "AIOS Shell · 内置 Agent Harness（可直接输入自然语言对话）");
        self.text(x + 25, y + 98, 0, 0xb4c7d8, "help 命令帮助  ·  直接发问/打开应用  ·  PageUp/Down 滚动");
        if let Some(last) = s.sessions.current().shell.line.recent(0) {
            self.text(x + 25, y + 124, 4, LIGHT, "aios >");
            self.text(x + 98, y + 124, 4, WHITE, tail(last, 36));
        }
        let body = if !s.shell_reply_str().is_empty() { s.shell_reply_str() } else { status };
        if !body.is_empty() {
            let mut rest = body;
            let mut spans = [(0usize, 0usize); 32];
            let mut total = 0usize;
            let mut off = 0usize;
            while !rest.is_empty() && total < spans.len() {
                let mut n = 0;
                let mut width = 0;
                for ch in rest.chars() {
                    width += if ch.is_ascii() { 10 } else { 16 };
                    if width > w - 72 || n + ch.len_utf8() > 120 { break; }
                    n += ch.len_utf8();
                    if ch == '\n' { break; }
                }
                if n == 0 { n = rest.chars().next().map_or(0, char::len_utf8); }
                spans[total] = (off, off + n);
                total += 1;
                off += n;
                rest = &rest[n..];
            }
            const SH_VIS: usize = 5;
            let max_s = total.saturating_sub(SH_VIS);
            let start = max_s - s.shell_scroll.min(max_s);
            let end = (start + SH_VIS).min(total);
            for (row, &(s0, s1)) in spans[start..end].iter().enumerate() {
                self.text(x + 25, y + 152 + row as i32 * 22, 4, 0xd4ebe5, body[s0..s1].trim_end());
            }
            if total > SH_VIS {
                self.rect(x + w - 40, y + 120, 26, 30, 6, 0x204653);
                self.text(x + w - 35, y + 126, 0, LIGHT, "上");
                self.rect(x + w - 40, y + 166, 26, 30, 6, 0x204653);
                self.text(x + w - 35, y + 172, 0, LIGHT, "下");
            }
        }
        self.text(x + 25, y + 276, 4, LIGHT, "aios >");
        self.editor(x + 98, y + 276, w - 128, &s.sessions.current().shell.line, true, active);
        self.text(x + 25, y + h - 42, 0, 0x8da8be, "Ctrl + T 切换焦点  ·  Tab 切换中英文");
    }
}

pub(super) fn draw_screen() {
    // The single-threaded workbench owns one frame builder, outside its 16 KiB stack.
    static mut FRAME: Frame =
        Frame { commands: [DrawCommand::EMPTY; 32], storage: [[0; 128]; 32], n: 0, failed: false };
    let f = unsafe { &mut *ptr::addr_of_mut!(FRAME) };
    f.failed = false;
    f.n = 0;
    let s = client();
    let status = core::str::from_utf8(&s.status[..s.status_len]).unwrap_or("");
    f.base(s);
    f.sidebar(s);
    f.main(s, status);
    f.shell(s, status);
    if let Some((x,y))=s.ime_origin() {
        let c=&s.input().composer;
        let page=c.page()+1;
        let total=c.page_count();
        f.rect(x,y+2,392,84,12,0xb6d4d3);
        f.rect(x,y,392,84,12,0xeaf6f5);
        f.text(x+13,y+8,1,INK,head(c.composition(),19));
        if total>0 {
            for (left,label,enabled) in [(234,"上页",page>1),(334,"下页",page<total)] {
                f.rect(x+left,y+5,50,31,8,if enabled{TEAL}else{0xd9e8e8});
                f.text(x+left+11,y+9,0,if enabled{WHITE}else{MUTED},label);
            }
            let mut number=TextBuffer::new();
            let _=write!(number,"{page}/{total}");
            f.text(x+309-number.len as i32*4,y+9,0,INK,number.as_str());
            let step=376/c.candidates().len() as i32;
            for (i,word) in c.candidates().iter().enumerate() {
                let left=x+8+i as i32*step;
                let selected=i==c.selected() as usize;
                f.rect(left,y+41,step-3,35,8,if selected{TEAL}else{WHITE});
                let label=["1","2","3","4","5"][i];
                f.text(left+8,y+48,0,if selected{MINT}else{MUTED},label);
                f.text(left+25,y+46,1,if selected{WHITE}else{INK},word);
            }
        }else{
            f.text(x+13,y+45,1,MUTED,"无候选，退格修改拼音或回车输入原文");
        }
    }
    if let Some(file)=&s.review {
        let x=640-s.inset/2;
        f.rect(x-218,246,436,266,19,0x17394f);
        f.rect(x-216,244,432,262,18,WHITE);
        f.text(x-180,268,2,INK,"创建文件");
        f.text(x-180,311,1,TEAL,file.path.as_str());
        f.text(x-180,352,1,INK,if file.content.len==0{"空文件"}else{head(file.content.as_str(),22)});
        f.text(x-180,398,0,MUTED,"保存到本地工作区，不覆盖同名文件");
        f.rect(x-180,438,180,44,11,SOFT);
        f.rect(x+22,438,158,44,11,TEAL);
        f.text(x-144,448,1,INK,"取消    Esc");
        f.text(x+40,448,1,WHITE,"创建   Ctrl + A");
    }
    f.flush(true);
    draw_cursor(s);
}

pub(super) fn draw_cursor(s:&Client) {
    if s.visible {
        let (x,y)=s.pointer;
        syscall(UI_DRAW,0,0,x as u64,y as u64,0x43555253);
    }
}

pub(super) fn task_status(status: u8) -> &'static str {
    match status {
        0 => "已就绪",
        1 => "运行中",
        2 => "待审批",
        3 => "待恢复",
        4 => "已暂停",
        5 => "已完成",
        6 => "已取消",
        _ => "未识别",
    }
}

fn advance(c: char, shell: bool) -> i32 {
    let ascii = include_bytes!("../src/desktop-type.widths");
    if !c.is_ascii() {
        16
    } else if shell {
        9
    } else {
        ascii[(c as usize).clamp(32, 126) - 32] as i32
    }
}

fn head(s: &str, n: usize) -> &str {
    let mut units = 0;
    for (i, c) in s.char_indices() {
        units += if c.is_ascii() { 1 } else { 2 };
        if units > n {
            return &s[..i];
        }
    }
    s
}

fn tail(s: &str, n: usize) -> &str {
    let mut start = s.len().saturating_sub(n);
    while !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

impl Client {
    fn title(&self, task: &TaskSummary) -> &str {
        self.sessions
            .find(task.handle, task.workspace)
            .and_then(|session| session.chat.line.recent(0))
            .unwrap_or("本地任务")
    }
    fn first_task(&self) -> usize {
        self.tasks[..self.task_count].iter().position(|t| self.focused(t)).unwrap_or(0).saturating_sub(3)
    }
    fn ime_origin(&self)->Option<(i32,i32)> {
        if self.input().composer.composition().is_empty(){return None;}
        Some(if self.mode==Mode::Terminal {
            (self.window().0+16,self.window().1+185)
        }else{(96,self.dock_top()-90)})
    }

    // Hit-test the same foreground popup for both the chat and the shell.
    pub(super) fn ime_key(&self)->Option<Key> {
        let (left,top)=self.ime_origin()?;
        let (x,y)=(self.pointer.0-left,self.pointer.1-top);
        if !(0..392).contains(&x) || !(0..84).contains(&y){return None;}
        let count=self.input().composer.candidates().len() as i32;
        if (5..36).contains(&y) && count>0 {
            if (234..284).contains(&x){return Some(Key::PageUp);}
            if (334..384).contains(&x){return Some(Key::PageDown);}
        }
        if count>0 && (41..76).contains(&y) && x>=8 {
            let step=376/count;
            let index=(x-8)/step;
            if index<count && (x-8)%step<step-3{return Some(Key::Ascii(b'1'+index as u8));}
        }
        // Consume clicks on the popup background without sending underlying actions.
        Some(Key::Unknown{scan_code:0,extended:false})
    }
    pub(super) fn hover_zone(&self)->i32 {
        if !self.visible {return 0;}
        let (x,y)=self.pointer;
        let sw = 1280 - self.inset;
        if self.panel != Panel::Desktop && (66..108).contains(&y) {
            let (wx, _, ww, _) = self.app_rect(sw);
            let b = wx + ww - 24;
            if (b - 156..b - 122).contains(&x) { return 20; }
            if (b - 116..b - 82).contains(&x) { return 21; }
            if (b - 76..b - 42).contains(&x) { return 22; }
            if (b - 36..b - 2).contains(&x) { return 23; }
        }
        let (a,b)=self.content();
        if y>=self.dock_top() {return 10+(x-self.dock()).div_euclid(112);}
        if self.hover(47,120,148,42){return 1;}
        if self.hover(b-105,613,88,40){return 2;}
        if self.hover(a+22,411,122,40){return 3;}
        if self.hover(b-144,411,122,40){return 4;}
        if self.hover(a+18,345,b-a-36,60){return 5;}
        if self.hover(a+18,419,b-a-36,60){return 6;}
        0
    }
    fn hover(&self, x: i32, y: i32, w: i32, h: i32) -> bool {
        self.visible && (x..x + w).contains(&self.pointer.0) && (y..y + h).contains(&self.pointer.1)
    }
    pub(super) fn app_rect(&self, sw: i32) -> (i32, i32, i32, i32) {
        if self.app_maximized {
            (16, 53, sw - 32, 643)
        } else if self.split_panel.is_some() {
            let half = (sw - 42) / 2;
            (16, 56, half, 638)
        } else {
            (258, 56, sw - 278, 638)
        }
    }
    pub(super) fn split_rect(&self, sw: i32) -> (i32, i32, i32, i32) {
        let half = (sw - 42) / 2;
        (16 + half + 10, 56, half, 638)
    }
    pub(super) fn dock_top(&self) -> i32 {
        706 + (self.height - 768) / 2
    }
    pub(super) fn dock(&self) -> i32 {
        349 - self.inset / 2
    }
    pub(super) fn content(&self) -> (i32, i32) {
        (if self.inset == 0 { 241 } else { 56 }, 774 - self.inset)
    }
    pub(super) fn reset_chat(&mut self, example: &str) {
        if self.voice_handle != 0 {
            return;
        }
        self.panel = Panel::Chat;
        self.mode = Mode::Graphic;
        self.sessions.home();
        #[cfg(guest_qwen)]
        if self.big_model {model_ui::reset();}
        self.dialog=dialog::Dialog::new();
        self.result_len = 0;
        let chat = &mut self.sessions.current_mut().chat;
        if !example.is_empty() {
            if chat.has_draft() {
                self.set_status("当前有草稿，按 Esc 清空后可使用示例");
                return;
            }
            for c in example.chars() {
                let _ = chat.line.insert(c);
            }
        }
        self.set_status("");
    }
}

pub(super) fn main_click(x: i32, y: i32) {
    let s = client();
    if s.mode != Mode::Graphic || y >= s.dock_top() {
        return;
    }
    let sw = 1280 - s.inset;
    // Desktop Icons are clickable on Desktop OR single windowed app (not split/maximized)!
    if s.panel == Panel::Desktop || (!s.app_maximized && s.split_panel.is_none()) {
        for i in 0..8usize {
            let col = (i % 2) as i32;
            let row = (i / 2) as i32;
            let ix = 24 + col * 114;
            let iy = 70 + row * 108;
            if (ix..ix + 102).contains(&x) && (iy..iy + 92).contains(&y) {
                match i {
                    0 => s.open_panel(Panel::Computer),
                    1 => s.open_panel(Panel::Files),
                    2 => s.open_panel(Panel::TaskManager),
                    3 => s.open_panel(Panel::RecycleBin),
                    4 => s.open_panel(Panel::Chat),
                    5 => { s.minimized = false; s.mode = Mode::Terminal; }
                    6 => s.open_panel(Panel::Apps),
                    _ => s.open_panel(Panel::Settings),
                }
                return;
            }
        }
        if s.panel == Panel::Desktop {
            return;
        }
    }

    // Click inside pinned side-by-side split window: X closes split, body swaps to main!
    if let Some(sp) = s.split_panel.filter(|_| !s.app_maximized) {
        let (sx, sy, sw2, sh) = s.split_rect(sw);
        if (sx..sx + sw2).contains(&x) && (sy..sy + sh).contains(&y) {
            if (66..108).contains(&y) && (sx + sw2 - 52..sx + sw2 - 12).contains(&x) {
                s.open_apps &= !sp.bit();
                s.split_panel = None;
            } else {
                let prev = s.panel;
                s.open_panel(sp);
                if prev != Panel::Desktop {
                    s.split_panel = Some(prev);
                }
            }
            return;
        }
    }

    let (wx, _wy, ww, _wh) = s.app_rect(sw);
    let (a, b) = (wx + 24, wx + ww - 24);
    // Title Bar Controls: Split `分`, Minimize `─`, Maximize/Restore `□`/`▢`, Close `X`
    if (66..108).contains(&y) {
        if (b - 158..b - 120).contains(&x) {
            if s.split_panel.is_some() {
                s.split_panel = None;
            } else {
                s.app_maximized = false;
                let cur = s.panel;
                s.split_panel = Some(cur);
                let next = if cur == Panel::Chat { Panel::Computer } else { Panel::Chat };
                s.open_panel(next);
            }
            return;
        }
        if (b - 118..b - 80).contains(&x) {
            s.panel = Panel::Desktop;
            return;
        }
        if (b - 78..b - 40).contains(&x) {
            s.app_maximized = !s.app_maximized;
            return;
        }
        if (b - 38..b).contains(&x) {
            s.open_apps &= !s.panel.bit();
            s.app_maximized = false;
            if let Some(sp) = s.split_panel.take() {
                s.panel = sp;
            } else {
                s.panel = Panel::Desktop;
            }
            return;
        }
    }
    if !(a..b).contains(&x) {
        return;
    }
    if s.panel == Panel::Settings && (184..244).contains(&y) {
        toggle_pinyin();
        return;
    }
    if s.panel == Panel::RecycleBin && (a..a + 150).contains(&x) && (264..306).contains(&y) {
        s.recycled_count = 0;
        s.set_status("回收站已清空");
        return;
    }
    if s.panel == Panel::TaskManager && (248..612).contains(&y) {
        let idx = ((y - 248) / 52) as usize;
        if let Some(t) = s.tasks[..s.task_count].get(idx).copied() {
            show_task(t.handle);
        }
        return;
    }
    if s.panel != Panel::Chat {
        return;
    }
    if (b - 266..b - 164).contains(&x) && (70..108).contains(&y) {
        s.reset_chat("");
        return;
    }
    if let Some(jp) = s.jump_panel {
        if (a..a + 224).contains(&x) && (570..608).contains(&y) {
            s.open_panel(jp);
            return;
        }
    }
    // Workbench vertical scroll buttons ▲ / ▼
    if (b - 36..b).contains(&x) && (228..268).contains(&y) {
        s.reply_scroll = s.reply_scroll.saturating_add(4);
        return;
    }
    if (b - 36..b).contains(&x) && (574..614).contains(&y) {
        s.reply_scroll = s.reply_scroll.saturating_sub(4);
        return;
    }
    if (376..416).contains(&y) && s.tasks[..s.task_count].iter().any(|t| s.focused(t) && t.status == 2) {
        let id = s.handle();
        if (a + 22..a + 144).contains(&x) {
            approve_task_handle(id);
        }
        if (a + 158..a + 248).contains(&x) {
            cancel_task_handle(id);
        }
    }
}
