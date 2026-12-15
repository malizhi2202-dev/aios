//! Parse the user's original text before consulting any cache or model.
//! Only a complete command can authorize an action. Embedded examples, tool
//! syntax in model answers and quoted instructions never have that authority.
use crate::agent_harness::{SemanticDomain as Domain, TextBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    targets: [Domain; 8],
    len: usize,
}
impl Plan {
    pub fn steps(&self) -> &[Domain] {
        &self.targets[..self.len]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowAction {
    Close(Option<Domain>),
    Desktop,
    Minimize,
    Maximize,
    Restore,
    Split(bool),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Request {
    Window(WindowAction),
    Chat,
    Concept,
    Open(Plan),
    ClearRecycle,
    ToggleInput,
    Approve,
    Network,
    Host,
    Hardware,
    Cpu,
    Arch,
    Avx,
    Ram,
    Storage,
    Screen,
    Usb,
    Audio,
    Mouse,
    SecureBoot,
    Platform,
    Input,
    Apps,
    Files,
    Tasks,
    Recycle,
    Tools,
    Cache,
    Text(&'static str),
}

fn strip_one<'a>(s: &'a str, choices: &[&str]) -> &'a str {
    choices
        .iter()
        .find_map(|v| s.strip_prefix(v))
        .unwrap_or(s)
        .trim_start()
}

fn target(s: &str) -> Option<Domain> {
    use Domain::*;
    Some(match s {
        "我的电脑" | "电脑" | "computer" => Hardware,
        "终端" | "命令行" | "terminal" | "shell" => Terminal,
        "工作台" | "对话窗口" | "workbench" => Workbench,
        "资源管理器" | "资源管理" | "文件资源管理器" | "文件管理器" | "文件管理" | "文件" | "files" => Files,
        "任务管理器" | "任务管理" | "进程管理器" | "任务列表" | "任务" | "tasks" => Tasks,
        "应用中心" | "应用" | "apps" => Apps,
        "回收站" | "垃圾桶" | "trash" => Recycle,
        "系统设置" | "设置中心" | "设置" | "settings" => Settings,
        _ => return None,
    })
}

// “对话窗口” is the complete name of the chat app. Prefer exact app
// names before accepting an optional generic window suffix.
fn window_target(name: &str) -> Option<Domain> {
    target(name).or_else(|| target(name.strip_suffix("窗口")?.trim_end()))
}

fn window_action(cmd: &str) -> Option<WindowAction> {
    use WindowAction::*;
    Some(match cmd {
        "回到桌面" | "返回桌面" | "显示桌面" | "切到桌面" => Desktop,
        "最小化" | "最小化窗口" | "最小化当前窗口" => Minimize,
        "最大化" | "最大化窗口" | "最大化当前窗口" => Maximize,
        "还原窗口" | "恢复窗口" | "取消最大化" => Restore,
        "分屏" | "开启分屏" | "打开分屏" => Split(true),
        "关闭分屏" | "取消分屏" | "退出分屏" => Split(false),
        "关闭窗口" | "关闭当前窗口" | "关掉当前窗口" | "关闭当前应用" => Close(None),
        _ => {
            let name = strip_one(cmd, &["关闭","关掉","退出","close "]);
            if name==cmd {return None;}
            Close(Some(window_target(name.trim())?))
        }
    })
}

fn open_plan(command: &str) -> Option<Plan> {
    let mut plan = Plan {
        targets: [Domain::General; 8],
        len: 0,
    };
    let command = command.strip_suffix("，停在最后一个").unwrap_or(command);
    let mut rest;
    // A leading statement of purpose can introduce an ordered list.
    if let Some((purpose, items)) = command.split_once("，按顺序打开") {
        if !["我要检查", "我想查看", "需要检查"]
            .iter()
            .any(|p| purpose.starts_with(p))
            || !purpose.ends_with("窗口")
            || purpose.contains(['不', '别', '勿', '“', '”', '？', '?'])
        {
            return None;
        }
        rest = items;
    } else {
        let first = strip_one(command, &["按顺序", "依次", "先"]);
        rest = strip_one(first, &["打开", "拉开", "进入", "启动", "切换到", "切到", "跳到", "调出", "唤起", "我想看到", "我想看看", "我想看", "让我看一下", "让我看看", "给我看看", "显示", "open "]);
        if rest == first {
            return None;
        }
    }
    rest = rest.trim_start_matches([':', '：']);
    while !rest.is_empty() {
        let part = rest.split_once(['，', ',', '、', '→', '和', '；', ';']);
        let name = part.map_or(rest, |(n, _)| n).trim();
        let name = strip_one(name, &["然后", "随后", "最后", "接着", "再"]);
        let name = strip_one(name, &["打开", "拉开", "进入", "启动", "切换到", "切到", "跳到", "调出", "唤起", "我想看到", "我想看看", "我想看", "让我看看", "显示", "open "]);
        let name = strip_one(name, &["一下", "下", "这个"]);
        let name = name.trim_end_matches(['吧','。']).trim();
        *plan.targets.get_mut(plan.len)? = window_target(name)?;
        plan.len += 1;
        match part {
            None => break,
            Some((_, next)) if !next.trim().is_empty() => rest = next.trim(),
            _ => return None,
        }
    }
    (plan.len != 0).then_some(plan)
}

fn lowercase(raw: &str) -> TextBuf<128> {
    let mut buf = TextBuf::new();
    for c in raw.trim().chars() {
        buf.push_str(c.to_ascii_lowercase().encode_utf8(&mut [0; 4]));
    }
    buf
}

fn any(s: &str, keys: &[&str]) -> bool {
    keys.iter().any(|k| s.contains(k))
}

/// Only use these replies after the guest has reported zero PCI NICs.
pub fn offline_reply(raw: &str) -> &'static str {
    let buf = lowercase(raw);
    let s = buf.as_str();
    let has = |keys: &[&str]| any(s, keys);
    if has(&["只答有或没有", "只回答有或没有"]) {
        return "没有";
    }
    if has(&["没有就答无", "没有就说无"]) {
        return "无";
    }
    if has(&["未分配"]) {
        return "未分配";
    }
    if s.is_ascii() && s.contains(' ') {
        return "Offline. No PCI network adapter, IP, gateway or DNS.";
    }
    if has(&["网络配置", "网卡配置", "ipconfig", "ifconfig", "网配"])
        || (s.contains("ip") && has(&["网关", "dns", "网卡"]))
    {
        "网卡未检测到，IP、网关和DNS均无。"
    } else if has(&["dns", "域名解析", "域名服务器"]) {
        "未检测到网卡，无可用 DNS。"
    } else if has(&["dhcp", "租约"]) {
        "未检测到网卡，无 DHCP 租约。"
    } else if has(&["网关", "路由", "gateway", "route"]) {
        "未检测到网卡，无默认网关或路由。"
    } else if has(&["掩码", "子网", "网段", "netmask", "subnet"]) {
        "未检测到网卡，无子网配置。"
    } else if has(&["mac", "物理地址", "网卡硬件地址"]) {
        "未检测到网卡，无可用 MAC 地址。"
    } else if has(&["速率", "速度", "网速", "带宽", "链路"]) {
        "未检测到网卡，无法测量网速。"
    } else if has(&[
        "ip",
        "公网地址",
        "本机地址",
        "局域网地址",
        "内网地址",
        "v6 地址",
        "v4 地址",
        "外网出口地址",
        "网际协议",
    ]) {
        "未检测到网卡，无可用 IP 地址。"
    } else {
        "AIOS 离线，未检测到 PCI 网卡。"
    }
}

fn network(s: &str) -> bool {
    any(
        s,
        &[
            "连接信息",
            "是否离线",
            "连网",
            "上行速率",
            "下行速率",
            "上行带宽",
            "下行带宽",
            "本机地址",
            "宽带地址",
            "内网",
            "公网",
            "有线连接",
            "有线网",
            "解析域名",
            "v6地址",
            "v4地址",
            "无线还是有线",
            "有线还是无线",
            "网络",
            "网卡",
            "网关",
            "联网",
            "上网",
            "宽带",
            "网速",
            "网段",
            "网线",
            "局域网",
            "外网",
            "以太网",
            "子网",
            "掩码",
            "默认路由",
            "路由表",
            "域名解析",
            "域名服务器",
            "路由器",
            "无线网",
            "连接状态",
            "网口",
            "连接互联网",
            "访问互联网",
            "从互联网",
            "在线还是离线",
            "在线吗",
            "离线吗",
            "能上网",
            "网配",
            "链路",
            "下载速度",
            "物理地址",
            "网络适配器",
            "适配器名称",
            "网际协议",
            "主机地址",
            "网址",
            "网卡驱动",
            "wi-fi",
        ],
    ) || s.split(|c: char| !c.is_ascii_alphanumeric()).any(|word| {
        matches!(
            word,
            "ip" | "ipv4"
                | "ipv6"
                | "ipconfig"
                | "ifconfig"
                | "inet"
                | "mac"
                | "nic"
                | "wifi"
                | "dns"
                | "dhcp"
                | "wlan"
                | "ethernet"
                | "network"
                | "netmask"
                | "gateway"
                | "subnet"
                | "route"
                | "adapter"
                | "lan"
                | "wan"
                | "networking"
        )
    }) || any(
        s,
        &[
            "link speed",
            "download rate",
            "internet access",
            "internet connection",
            "connected to the internet",
        ],
    )
}

fn help(s: &str) -> Option<&'static str> {
    let has = |keys: &[&str]| any(s, keys);
    let shortcut = has(&[
        "快捷",
        "回看键",
        "什么键",
        "哪个按键",
        "的键",
        "组合键",
        "按键",
        "选词",
        "选择键",
        "按什么",
        "哪个键",
        "热键",
        "确认键",
        "切换键",
        "怎么切换",
        "如何切换",
        "怎么停止",
        "如何停止",
        "哪个按",
        "怎么打开",
        "如何打开",
    ]);
    if has(&["同名", "覆盖策略", "文件覆盖", "覆盖已有"]) {
        return Some("不覆盖同名文件，请换名。");
    }
    if has(&["生成", "输出", "回答", "回复"])
        && has(&["停下来", "怎么停", "如何停", "打断", "中止", "让它停"])
    {
        return Some("按 Esc 或输入新问题即可停止生成。");
    }
    if shortcut {
        let answer = if has(&["拼音候选", "候选词", "选词"]) {
            "按 1–5 选词，空格或回车确认。"
        } else if has(&["中英文", "输入法", "输入语言", "拼音"]) {
            "Tab 或 Ctrl+空格切换中英文输入。"
        } else if has(&["语音", "录音"]) {
            "Ctrl+V 录音，回车结束。"
        } else if has(&["新对话", "新开会话", "新建会话"]) {
            "Ctrl+N 新建对话。"
        } else if has(&["上一轮", "历史问答", "对话历史"]) {
            "Ctrl+左 上一轮，Ctrl+右 下一轮。"
        } else if has(&["停止回答", "中断生成", "停止生成", "打断", "停止输出"]) {
            "按 Esc 或输入新问题即可停止生成。"
        } else if has(&["历史", "上一条", "上次输"]) {
            "上箭头查看上一条，下箭头返回。"
        } else if has(&["命令行", "终端"]) {
            "Ctrl+T 在终端与图形界面之间切换。"
        } else if has(&["返回桌面", "回桌面"]) {
            "图形界面输入框为空时，按 Esc 返回桌面。"
        } else if has(&["取消", "拒绝", "终止"]) {
            "Ctrl+X 取消写入或选中任务。"
        } else if has(&["批准", "同意", "确认键", "写入确认", "确认创建"]) {
            "Ctrl+A 确认写入或批准任务。"
        } else if s.contains("导出") {
            "Ctrl+E 导出已完成的任务结果。"
        } else if s.contains("文件") {
            "Ctrl+F 打开资源管理器。"
        } else if s.contains("应用") {
            "Ctrl+P 打开应用中心。"
        } else {
            return None;
        };
        return Some(answer);
    }
    if has(&[
        "命令",
        "指令",
        "语法",
        "格式",
        "提交方式",
        "怎么",
        "如何",
        "怎样",
        "用法",
    ]) {
        let answer = if has(&["回显", "echo任务"]) {
            "工作台输入 echo:hello"
        } else if has(&["审批", "批准"]) {
            "工作台输入 approve:demo"
        } else if has(&["任务详情", "按编号", "任务详细"]) {
            "终端输入 task show 编号"
        } else if has(&["列任务", "任务清单", "任务列表", "查询任务", "查看任务"]) {
            "终端输入 tasks"
        } else if has(&["列应用", "列出已安装", "应用列表", "查看应用"]) {
            "终端输入 apps"
        } else if has(&["列文件", "列目录", "文件列表", "查看目录"]) {
            "终端输入 ls 或 files。"
        } else if has(&["读文件", "显示文本文件", "读取文件"]) {
            "终端输入 cat 文件名。"
        } else if has(&["创建文本文件", "新建文件", "创建文件"]) {
            "create 文件名 内容"
        } else if has(&["退出终端", "返回图形", "返回桌面", "回到图形", "回到桌面"]) {
            "输入 gui 返回图形桌面。"
        } else {
            return None;
        };
        return Some(answer);
    }
    None
}

/// Shorten a fact by selecting its relevant fields, never by clipping bytes.
pub fn brief_query(q: &str) -> bool {
    any(
        q,
        &[
            "限一行",
            "一句话",
            "简答",
            "只要结果",
            "只返回结果",
            "只说结果",
            "不超过",
            "只告诉",
            "字以内",
            "字内",
            "简短",
            "简洁",
            "简略",
        ],
    )
}

/// Never truncate a question to make room for a length hint.
pub fn concept_prompt(raw: &str) -> TextBuf<128> {
    let mut out = TextBuf::new();
    // Unqualified systems acronyms need context. An explicit performance
    // or architecture question must retain its own sense of the term.
    let normalized = lowercase(raw);
    let s = normalized.as_str();
    let os_term = s
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| matches!(w, "ipc" | "pid" | "fd" | "tty" | "vfs" | "syscall"));
    let context = "操作系统中，";
    if os_term
        && !any(
            s,
            &[
                "cpu",
                "处理器",
                "硬件",
                "性能",
                "架构",
                "指令",
                "控制",
                "领域",
                "区别",
                "含义有哪些",
                "多种",
                "其他",
                "工控",
                "工业",
                "周期",
                "相机",
                "摄像",
                "医学",
            ],
        )
        && raw.len() + context.len() <= 128
    {
        out.push_str(context);
    }
    let hint = "请用一句话简答。";
    if raw.len() + out.len() + hint.len() <= 128
        && !any(
            raw,
            &[
                "详细",
                "举例",
                "分步",
                "列出",
                "分点",
                "长文",
                "段落",
                "限",
                "一句",
                "两句",
                "字",
                "英文",
                "简答",
                "不要简",
            ],
        )
    {
        out.push_str(hint);
    }
    out.push_str(raw);
    out
}

/// Prefer a direct answer for short factual questions. Do not override
/// requests for detail, a particular genre, or non-trivial output structure.
/// The original question is kept intact, including on the 128-byte boundary.
pub fn chat_prompt(raw: &str) -> TextBuf<128> {
    let mut prompt = TextBuf::new();
    let strict = any(
        raw,
        &[
            "只答",
            "只写",
            "只要",
            "只给",
            "只返回",
            "只输出",
            "只需",
            "只说",
            "只告诉",
            "仅数字",
            "仅字母",
            "仅输出",
            "不解释",
            "不加",
            "不要解释",
            "不需要解释",
            "不要写计算过程",
            "不要添加",
            "仅返回",
        ],
    );
    let detailed = any(
        raw,
        &[
            "详细",
            "举例",
            "分步",
            "列出",
            "分点",
            "长文",
            "段落",
            "故事",
            "写一",
            "作文",
            "代码",
            "写诗",
            "写首",
            "展开",
            "为什么",
            "分析",
            "讲解",
            "请解释",
            "步骤",
            "怎么做",
            "如何",
            "不要简",
            "不要只",
            "请说明",
            "过程",
            "推导",
            "证明",
            "原理",
            "理由",
            "示例",
            "教程",
            "方案",
            "计划",
            "原因",
            "总结",
            "介绍",
            "对话",
            "讨论",
            "描述",
            "比较一下",
            "推荐",
        ],
    );
    let hint = if !detailed
        && any(
            raw,
            &[
                "我叫什么",
                "我的姓名",
                "我家的",
                "我的年龄",
                "我的生日",
                "我的住址",
                "我住在哪",
                "我的学校",
                "我的位置",
                "我在哪",
                "我的电话",
                "我的手机号",
                "我的邮箱",
            ],
        ) {
        "信息不足只答未知。"
    } else if raw.is_ascii() {
        if raw.contains("one digit") || raw.contains("only") {
            " Output only the answer."
        } else if raw.ends_with('?') && raw.len() < 48 {
            " Answer briefly."
        } else {
            ""
        }
    } else if raw.ends_with(" 中文") && raw.trim_end_matches(" 中文").is_ascii() {
        let mut translated = TextBuf::new();
        translated.push_str("只给中文译文：");
        let word = raw.trim_end_matches(" 中文");
        if word.len() + translated.len() <= 128 {
            translated.push_str(word);
            return translated;
        }
        ""
    } else if any(raw, &["翻译成", "翻成", "译成", "译为", "英文怎么说"]) {
        ""
    } else if strict && !raw.contains("不要只") {
        "只给答案，不解释。"
    } else if !detailed
        && (raw.contains("谁") || raw.contains("几点") || (raw.contains("多少") && raw.contains("时间")))
    {
        "请用一句话回答。"
    } else if !detailed && (raw.ends_with(['？', '?', '吗', '呢']) || raw.chars().count() <= 14) {
        // Keep the question first, especially in follow-ups. A leading style
        // instruction can displace the user's premise or a prior quantity.
        "请简短直接回答。"
    } else if !detailed && (raw.contains(['？', '?']) || raw.starts_with("请给出")) {
        "请用一句话回答。"
    } else {
        ""
    };
    let direct = hint == "请简短直接回答。";
    let hint = if !hint.is_empty() && !raw.is_ascii() && raw.len() + hint.len() > 128 {
        if direct && any(raw, &["分之", "比例", "百分", "占比"]) {
            // A multi-step quantity problem benefits from the original context.
            prompt.push_str(raw);
            return prompt;
        }
        if raw.len() + 12 <= 128 {
            "请简答。"
        } else {
            "简答"
        }
    } else {
        hint
    };
    let append = strict || raw.is_ascii() || hint == "请简短直接回答。";
    if !append && raw.len() + hint.len() <= 128 {
        prompt.push_str(hint);
    }
    prompt.push_str(raw);
    if append && raw.len() + hint.len() <= 128 {
        prompt.push_str(hint);
    }
    prompt
}

/// If a complete answer ends with an unambiguous scalar result, honor
/// numeric-only requests without guessing from arbitrary digits in prose.
pub fn numeric_result<'a>(question: &str, response: &'a str) -> Option<&'a str> {
    if !any(
        question,
        &[
            "只写数字",
            "只需结果",
            "仅数字",
            "只给数字",
            "只回答数字",
            "只输出一个整数",
            "只写结果",
            "as one digit",
        ],
    ) {
        return None;
    }
    let last = response.trim().lines().last()?;
    let value = last
        .rsplit(['=', '：', ':'])
        .next()?
        .trim()
        .trim_end_matches(['。', '.'])
        .trim_matches('*')
        .trim();
    let magnitude = value.strip_prefix('-').unwrap_or(value);
    let (whole, decimals) = magnitude.split_once('.').unwrap_or((magnitude, ""));
    if whole.is_empty() || !whole.bytes().chain(decimals.bytes()).all(|c| c.is_ascii_digit()) {
        return None;
    }
    (value != response).then_some(value)
}

/// Treat an explicitly supplied ASCII string as data even if it happens
/// to be the name of a device or a command.
pub fn ascii_literal(raw: &str, out: &mut TextBuf<512>) -> bool {
    use core::fmt::Write;
    let q = raw.trim().trim_end_matches(['。', '!', '！']);
    let q = q.strip_prefix("请").unwrap_or(q);
    if let Some(tail) = q.strip_prefix("去掉").or_else(|| q.strip_prefix("删除")) {
        if let Some(body) = tail
            .strip_suffix("中的横线")
            .or_else(|| tail.strip_suffix("中的连字符"))
        {
            if !body.contains('-') || !body.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-') {
                return false;
            }
            for ch in body.chars().filter(|c| *c != '-') {
                let _ = out.write_char(ch);
            }
            return !out.is_empty();
        }
    }
    let Some(tail) = q.strip_prefix("只输出").or_else(|| q.strip_prefix("仅输出")) else {
        return false;
    };
    let Some((upper, data)) = [("小写字符串", false), ("大写字符串", true)]
        .iter()
        .find_map(|(prefix, upper)| tail.strip_prefix(prefix).map(|data| (*upper, data)))
    else {
        return false;
    };
    let (value, suffix) = data.split_once(['，', ',']).unwrap_or((data, ""));
    let value = value.trim();
    if !(suffix.is_empty() || suffix.starts_with("不要解释") || suffix == "不解释")
        || value.is_empty()
        || !value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    {
        return false;
    }
    for c in value.chars() {
        let _ = out.write_char(if upper {
            c.to_ascii_uppercase()
        } else {
            c.to_ascii_lowercase()
        });
    }
    true
}

/// Join only literal lists. A request that names punctuation never implies
/// translation. Leave ambiguous prose and further instructions to the model.
pub fn join_literal(raw: &str, out: &mut TextBuf<512>) -> bool {
    let q = raw.trim().trim_end_matches(['。', '！', '!']);
    if any(
        q,
        &[
            "不要用",
            "不用",
            "禁止",
            "不能",
            "翻译",
            "举例",
            "解释一下",
            "代码",
        ],
    ) {
        return false;
    }
    let Some((word, sep)) = [
        ("英文逗号", ","),
        ("中文逗号", "，"),
        ("下划线", "_"),
        ("连字符", "-"),
        ("空格", " "),
    ]
    .into_iter()
    .find(|(name, _)| q.contains(name)) else {
        return false;
    };
    let Some((action, tail)) = q.split_once(word) else {
        return false;
    };
    if !action.ends_with('用') {
        return false;
    }
    if let Some((instruction, body)) = tail.split_once(['：', ':']) {
        if !(instruction.starts_with("连接") || instruction.starts_with("分隔")) || !body.is_ascii() {
            return false;
        }
        let mut words = body.split_ascii_whitespace();
        if words.clone().count() < 2
            || !words
                .clone()
                .all(|w| w.bytes().all(|b| b.is_ascii_alphanumeric()))
        {
            return false;
        }
        out.push_str(words.next().unwrap());
        for w in words {
            out.push_str(sep);
            out.push_str(w);
        }
        return true;
    }
    if let Some(body) = tail.strip_prefix("分隔") {
        let body = body.strip_suffix("，不要空格").unwrap_or(body);
        if !matches!(action, "用" | "请用")
            || body.chars().count() < 2
            || !body.chars().all(|c| matches!(c, '\u{4e00}'..='\u{9fff}'))
        {
            return false;
        }
        for (i, c) in body.chars().enumerate() {
            if i > 0 {
                out.push_str(sep);
            }
            out.push_str(c.encode_utf8(&mut [0; 4]));
        }
        return true;
    }
    false
}

/// Apply only unambiguous, single-literal transformations. Reject combining
/// sequences for reversal instead of breaking a displayed character apart.
pub fn literal_reply(raw: &str, out: &mut TextBuf<512>) -> bool {
    use core::fmt::Write;
    if any(
        raw,
        &[
            "翻译",
            "不要倒",
            "别倒",
            "不要数",
            "不要反转",
            "造句",
            "举例",
            "代码",
            "解释",
            "原理",
        ],
    ) {
        return false;
    }
    let Some((prefix, rest)) = raw.split_once('“') else {
        return false;
    };
    let Some((value, suffix)) = rest.split_once('”') else {
        return false;
    };
    if value.is_empty() || prefix.contains('”') || value.contains('“') || suffix.contains(['“', '”'])
    {
        return false;
    }
    let han = |c: char| matches!(c,'\u{3400}'..='\u{4dbf}'|'\u{4e00}'..='\u{9fff}'|'\u{20000}'..='\u{2ebef}'|'\u{30000}'..='\u{323af}');
    if any(prefix, &["原样抄写", "原样输出", "原样复制", "原样返回"])
        && !any(prefix, &["不要原样", "别原样", "禁止原样"])
        && suffix.trim_matches(['。', '！', '!', ' ']).is_empty()
    {
        out.set(value);
        return true;
    }
    let reverse = any(suffix, &["倒过来", "倒序", "反转", "反过来"]);
    let count = any(
        suffix,
        &["几个汉字", "多少个汉字", "多少汉字", "几个字符", "多少个字符"],
    );
    if reverse && !count && value.chars().all(|c| han(c) || c.is_ascii()) {
        for c in value.chars().rev() {
            let _ = out.write_char(c);
        }
    } else if count && !reverse {
        let n = value
            .chars()
            .filter(|&c| !suffix.contains("汉字") || han(c))
            .count();
        let _ = write!(out, "{n}");
    } else {
        return false;
    }
    true
}

pub fn route(raw: &str) -> Request {
    use Request::*;
    if raw.len() > 128 {
        return Chat;
    }
    let buf = lowercase(raw);
    let s = buf.as_str();
    let has = |keys: &[&str]| any(s, keys);
    if has(&["输入长度", "提问长度", "输入上限"])
        && has(&["字节", "上限", "最多"])
        && !has(&["翻译", "原样", "抄写", "代码", "造句"])
    {
        return Text("每题最多128个 UTF-8 字节。");
    }
    if has(&[
        "翻译",
        "抄写",
        "改写",
        "字符串",
        "倒过来",
        "倒序",
        "中的横线",
        "中的连字符",
        "反转",
        "反过来",
        "汉字",
        "字符",
        "几个字",
        "几个汉字",
        "字数",
        "原样",
        "代码",
        "写一篇",
        "写一个故事",
        "写首",
        "造句",
        "阅读题",
        "translate ",
        "count the letters",
        "[tool:",
    ]) {
        return Chat;
    }
    let cmd = strip_one(
        s.trim_end_matches(['。', '!', '！']),
        &["请帮我", "麻烦帮我", "帮我", "请", "麻烦", "please "],
    );
    match cmd {
        "清理回收站" | "清空回收站" | "清空垃圾桶" => return ClearRecycle,
        "切换输入法" | "切换中英文" => return ToggleInput,
        "批准任务" | "审批任务" => return Approve,
        _ => {}
    }
    if let Some(action)=window_action(cmd) {return Window(action);}
    let launch=if cmd.starts_with("我想看") {cmd} else {strip_one(cmd, &["我想要", "给我", "帮忙", "为我", "我想"])};
    if matches!(cmd, "电池" | "电量" | "充电" | "充电状态" | "查看电量" | "电池电量" | "本机电量" | "给电脑充电" | "当前电量" | "查看充电状态" | "开始充电" | "停止充电") {
        return Text("当前来宾没有电池管理接口，无法读取电量或控制充电。");
    }
    if let Some((name, _))=launch.strip_prefix('把').and_then(|v|v.split_once("打开")).filter(|(_,suffix)|matches!(*suffix,""|"一下"|"吧")) {
        if let Some(domain)=window_target(name.trim()) {return Open(Plan{targets:[domain;8],len:1});}
    }
    if let Some(plan) = open_plan(launch) {
        return Open(plan);
    }
    if has(&[
        "不要执行",
        "别执行",
        "不要打开",
        "别打开",
        "禁止执行",
        "不用打开",
        "不要清空",
        "别清空",
        "禁止清空",
        "不要切换",
        "别切换",
        "do not open",
        "don't open",
    ]) {
        return Text("未执行任何操作。");
    }
    let local = has(&[
        "目前",
        "此刻",
        "这会儿",
        "本机",
        "这台",
        "当前",
        "现在",
        "虚拟机",
        "宿主",
        "物理机",
        "来宾",
        "aios",
        "我的",
        "本地",
        "我电脑",
        "我机器",
        "my ",
        "this pc",
    ]);
    let educational = has(&[
        "定义",
        "用途",
        "作用",
        "区别",
        "有何不同",
        "同一个概念",
        "一回事",
        "相同概念",
        "分工",
        "含义",
        "什么是",
        "命令功能",
        "是什么设备",
        "指什么",
        "什么意思",
        "什么叫",
        "原理",
        "介绍一下",
        "科普",
        "学习",
        "课程",
        "怎么理解",
        "解释一下",
        "举个例子",
        "what does",
        "explain ",
    ]) || (!local
        && ((s.contains("是什么")
            && !["ip地址", "ip 地址", "网络配置", "默认网关", "dns服务器"]
                .iter()
                .any(|k| s.starts_with(k)))
            || s.starts_with("what is a ")
            || s.starts_with("what is an ")));
    if educational
        && (!local
            || has(&[
                "区别",
                "用途",
                "原理",
                "课程",
                "学习",
                "定义",
                "什么是",
                "只讲",
                "不要查询",
            ]))
    {
        return Concept;
    }
    if has(&[
        "宿主机",
        "物理机",
        "windows",
        "物理主机",
        "宿主",
        "host ip",
        "host network",
        "主机地址",
    ]) {
        return Host;
    }
    // Normalize whitespace only for read-only lookups. Never join words
    // into an executable command or match an 'ip' inside 'ship'.
    let mut compact = TextBuf::<128>::new();
    for c in s.chars().filter(|c| !c.is_whitespace()) {
        compact.push_str(c.encode_utf8(&mut [0; 4]));
    }
    let text = compact.as_str();
    let has = |keys: &[&str]| any(s, keys) || any(text, keys);
    if let Some(t) = help(s).or_else(|| help(text)) {
        return Text(t);
    }
    if network(s)
        || network(text)
        || (has(&["有线", "无线"]) && has(&["本机", "电脑", "这台", "当前", "现在", "连接"]))
    {
        return Network;
    }

    if has(&[
        "可用空间",
        "剩余空间",
        "使用率",
        "利用率",
        "占用率",
        "cpu温度",
        "处理器温度",
        "cpu烫",
        "cpu热",
        "温度计",
        "内存占用",
        "剩余内存",
        "内存还剩",
        "可用内存",
        "空闲内存",
        "cpu频率",
        "cpu型号",
        "cpu主频",
        "显卡型号",
        "gpu型号",
    ]) {
        return Text("当前工作台没有这项实时数据，无法确认。");
    }
    if has(&["温度", "温控"]) && has(&["cpu", "处理器", "硬件", "本机", "系统"]) {
        return Text("工作台无法查询实时温度。");
    }
    if has(&["安全启动", "secure boot"]) {
        return SecureBoot;
    }
    if has(&[
        "启动方式",
        "引导模式",
        "启动模式",
        "固件引导",
        "引导方式",
        "方式引导",
        "uefi",
    ]) {
        return Text("AIOS 使用 UEFI 启动。");
    }
    if has(&["usb控制器", "usb支持", "usb设备", "usb接口"]) {
        return Usb;
    }
    if has(&["声卡", "音频设备", "声音设备", "音频控制器"]) {
        return Audio;
    }
    if has(&["软驱", "软盘", "3d加速", "图形硬件加速"]) {
        return Text("工作台无法读取该设备状态。");
    }
    if s.contains("鼠标") && has(&["定位", "坐标", "模式"]) {
        return Mouse;
    }
    if has(&["特权级", "程序执行级别"]) {
        return Text("工作台运行在用户态 Ring 3。");
    }
    if has(&["虚拟化环境", "内核运行平台", "vmware", "虚拟化平台"]) {
        return Platform;
    }
    if has(&["分辨率", "像素尺寸", "屏幕尺寸", "resolution"])
        || has(&["屏幕", "显示器"]) && has(&["像素", "宽高"])
    {
        return Screen;
    }
    if has(&["程序", "系统", "处理器", "cpu", "本机"]) && has(&["32位", "64位", "位数"]) {
        return Arch;
    }
    if has(&["处理器架构", "cpu架构", "系统架构", "指令架构"]) {
        return Arch;
    }
    if has(&["vnni", "avx512", "avx-512"]) {
        return Text("工作台暂未提供这项 CPU 特性查询。");
    }
    if has(&["avx", "指令集"]) {
        return Avx;
    }
    if s.contains("推理") && has(&["本地", "本机", "云端", "设备", "位置", "在哪"]) {
        return Text("在来宾 CPU 上本地推理。");
    }
    if has(&["cpu", "处理器", "核心数", "几核", "核数"]) {
        return Cpu;
    }
    if has(&["内存", "ram容量", "ram大小"])
        || s.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| w == "ram")
    {
        return Ram;
    }
    if has(&["模型"]) && has(&["块盘", "存储盘", "盘容量", "盘空间"]) {
        return Storage;
    }
    if has(&[
        "磁盘",
        "硬盘",
        "启动盘",
        "持久化盘",
        "数据盘",
        "模型盘",
        "存储空间",
        "盘大小",
        "磁盘容量",
    ]) {
        return Storage;
    }
    if has(&["模型权重校验", "模型哈希", "模型校验"]) {
        return Text("权重已通过 SHA-256 校验。");
    }
    if has(&[
        "模型名称",
        "推理模型",
        "模型规模",
        "模型参数",
        "模型名",
        "什么模型",
        "哪个模型",
        "你是谁",
        "你用的模型",
    ]) {
        return Text("Qwen3-4B，约40亿参数。");
    }
    if has(&["推理位置", "推理执行设备", "推理设备", "本地推理", "云端推理"]) {
        return Text("在来宾 CPU 上本地推理。");
    }
    if has(&["输入字节", "提问最大", "输入上限", "提问长度", "输入长度"]) {
        return Text("每题最多128个 UTF-8 字节。");
    }
    if has(&["回看轮数", "历史对话容量", "历史对话轮", "几轮对话"]) {
        return Text("可回看最近 6 轮对话。");
    }
    if has(&["缓存命中", "记忆缓存", "命中率"]) {
        return Cache;
    }
    if has(&["工具清单", "工具列表", "动态工具", "查看工具", "有哪些工具"]) {
        return Tools;
    }
    if has(&["输入法", "输入语言", "中英文", "拼音模式"]) {
        return Input;
    }
    if has(&["回收站", "垃圾桶", "废纸篓"]) {
        return Recycle;
    }
    if has(&[
        "已安装",
        "应用清单",
        "应用包",
        "应用数量",
        "应用中心",
        "查看应用",
        "应用列表",
        "是否已装",
        "安装了哪些",
    ]) {
        return Apps;
    }
    if has(&[
        "任务管理器",
        "任务列表",
        "查看任务",
        "后台任务",
        "任务数量",
        "运行中任务",
        "进程清单",
        "正在运行的任务",
        "有几个任务",
    ]) {
        return Tasks;
    }
    if has(&[
        "资源管理器",
        "工作区文件",
        "本地文件",
        "文件清单",
        "文件列表",
        "文件数",
        "有哪些文件",
    ]) {
        return Files;
    }
    if has(&["我的电脑", "电脑配置", "系统配置", "硬件配置", "本机配置"]) {
        return Hardware;
    }
    if local
        && has(&[
            "别猜",
            "不确定就说未知",
            "核实这台",
            "只读查询",
            "硬件",
            "剩余资源",
            "温度",
            "序列号",
            "电量",
            "电池",
            "已用空间",
            "可用空间",
            "系统负载",
            "运行时间",
            "使用率",
            "占用率",
            "gpu",
            "显卡",
            "主板",
            "主机名",
            "蓝牙",
            "外设",
            "系统版本",
            "内核版本",
        ])
    {
        return Text("没有可用的查询数据，无法确认。");
    }
    Chat
}
