//! Small, checked evaluators for unambiguous arithmetic and calendar questions.
//! No execution of input, no floating point and no partial-expression results.
use crate::agent_harness::TextBuf;
use core::fmt::Write;

fn number(s: &str) -> Option<(i64, &str)> {
    let s = s.trim_start();
    let n = s.bytes().take_while(u8::is_ascii_digit).count();
    Some((s[..n].parse().ok()?, s[n..].trim_start()))
}

fn expression(s: &str) -> Option<i64> {
    let (mut term, mut rest) = number(s)?;
    let mut sum = 0i64;
    let mut found = false;
    while !rest.is_empty() {
        let op = rest.chars().next()?;
        let (rhs, tail) = number(&rest[op.len_utf8()..])?;
        match op {
            '+' | '-' | '加' | '减' => {
                sum = sum.checked_add(term)?;
                term = if matches!(op, '-' | '减') { -rhs } else { rhs };
            }
            '*' | '×' | '乘' => term = term.checked_mul(rhs)?,
            '/' | '÷' if rhs != 0 && term % rhs == 0 => term = term.checked_div(rhs)?,
            _ => return None,
        }
        rest = tail;
        found = true;
    }
    found.then(|| sum.checked_add(term)).flatten()
}

// Parse a sequence with explicit units and additive connectors, rejecting
// unsupported text, mixed operations, or an incomplete final component.
fn seconds(mut s: &str) -> Option<i64> {
    let mut sum = 0i64;
    loop {
        let (n, rest) = number(s)?;
        let (scale, tail) = [("小时", 3600), ("分钟", 60), ("秒钟", 1), ("秒", 1)]
            .iter()
            .find_map(|(unit, m)| rest.strip_prefix(unit).map(|t| (*m, t)))?;
        sum = sum.checked_add(n.checked_mul(scale)?)?;
        if tail.is_empty() {
            return Some(sum);
        }
        s = tail.trim_start();
        if !s.starts_with(|c: char| c.is_ascii_digit()) {
            s = ["、", "和", "加", "又", "，", "+"]
                .iter()
                .find_map(|w| s.strip_prefix(w))?;
        }
    }
}

fn clock(s: &str) -> Option<(i64, &str)> {
    let (mut hour, tail) = number(
        s.strip_prefix("上午")
            .or_else(|| s.strip_prefix("下午"))
            .unwrap_or(s),
    )?;
    if s.starts_with("上午") || s.starts_with("下午") {
        if !(1..=12).contains(&hour) {
            return None;
        }
        hour = hour % 12 + if s.starts_with("下午") { 12 } else { 0 };
    }
    if hour >= 24 {
        return None;
    }
    let s = tail;
    let (minute, tail) = if let Some(t) = s.strip_prefix('点') {
        if t.starts_with(|c: char| c.is_ascii_digit()) {
            let (m, tail) = number(t)?;
            (m, tail.strip_prefix('分')?)
        } else {
            (0, t)
        }
    } else {
        number(s.strip_prefix(':')?)?
    };
    if minute >= 60 {
        return None;
    }
    hour = hour * 60 + minute;
    Some((hour, tail))
}

fn time_add(s: &str) -> Option<i64> {
    let end = ["后是几点", "是几点", "后几点", "，按24小时制几点", "几点"]
        .iter()
        .find_map(|word| s.strip_suffix(word))?;
    let (start, rest) = clock(end)?;
    let offset = ["再过", "过", "加", "+"]
        .iter()
        .find_map(|p| rest.strip_prefix(p))?;
    let delta = seconds(offset)?;
    if delta % 60 != 0 {
        return None;
    }
    Some((start + delta / 60) % 1440)
}

fn weekday(s: &str) -> Option<&'static str> {
    const DAYS: [&str; 7] = [
        "星期一",
        "星期二",
        "星期三",
        "星期四",
        "星期五",
        "星期六",
        "星期日",
    ];
    let q = s.strip_suffix("星期几").or_else(|| s.strip_suffix("周几"))?;
    let (prefix, rest) = q.split_once("星期")?;
    if !(prefix.is_empty() || prefix.ends_with("今天是")) {
        return None;
    }
    let (day, tail) = DAYS
        .iter()
        .enumerate()
        .find_map(|(i, d)| rest.strip_prefix(&d["星期".len()..]).map(|tail| (i, tail)))?;
    let tail = tail.trim_start_matches('，');
    let delta = ["之后第", "再过", "过"]
        .iter()
        .find_map(|p| tail.strip_prefix(p))?;
    let (n, tail) = number(delta)?;
    if n == 0 || !matches!(tail, "天是" | "天后是") {
        return None;
    }
    Some(DAYS[(day + (n % 7) as usize) % 7])
}

// Compare decimal text exactly, including inputs that would round to the
// same binary float. Do not mistake version strings or dates for numbers.
fn magnitude(s: &str) -> Option<(&str, &str)> {
    let (int, frac) = s.split_once('.').unwrap_or((s, ""));
    if int.is_empty() || !int.bytes().chain(frac.bytes()).all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((int.trim_start_matches('0'), frac.trim_end_matches('0')))
}

fn comparison(s: &str) -> Option<&str> {
    let (body, larger) = [
        ("比较，输出较大数", true),
        ("比较，输出较小数", false),
        ("谁大", true),
        ("哪个大", true),
        ("哪个小", false),
        ("谁小", false),
    ]
    .iter()
    .find_map(|(suffix, max)| s.strip_suffix(suffix).map(|body| (body, *max)))?;
    let (a, b) = body.split_once(['和', '与'])?;
    let (a, b) = (a.trim(), b.trim());
    let (ai, af) = magnitude(a)?;
    let (bi, bf) = magnitude(b)?;
    let order = (ai.len(), ai, af).cmp(&(bi.len(), bi, bf));
    if order.is_eq() {
        return Some("相等");
    }
    Some(if order.is_gt() == larger { a } else { b })
}

fn quantity(s: &str) -> Option<(i64, &str)> {
    if let Some(v) = number(s) {
        return Some(v);
    }
    let c = s.chars().next()?;
    let n = if c == '两' {
        2
    } else {
        "零一二三四五六七八九".chars().position(|d| d == c)? as i64
    };
    Some((n, &s[c.len_utf8()..]))
}

// Single subtraction in a single repeated unit. Do not infer quantities from
// longer stories, from mixed units or from more than one change of state.
fn remaining(q: &str) -> Option<i64> {
    let (before, rest) = q.split_once('，')?;
    let (change, ask) = rest.split_once('，')?;
    let (total, objects) = quantity(before.strip_prefix('有').unwrap_or(before))?;
    let unit = objects.chars().next()?;
    if !"个只盏本件颗支块辆瓶张朵台盒杯条".contains(unit) {
        return None;
    }
    let noun = objects.strip_prefix(unit)?;
    if noun.is_empty() || noun.chars().count() > 4 {
        return None;
    }
    let (verb, amount) = [
        "拿走",
        "拿走了",
        "送出",
        "送出去了",
        "用掉",
        "吃掉",
        "关掉",
        "关了",
        "取走",
        "卖出",
    ]
    .iter()
    .find_map(|verb| change.strip_prefix(verb).and_then(quantity).map(|v| (*verb, v)))?;
    let (taken, suffix) = amount;
    let tail = suffix.strip_prefix(unit)?;
    if !tail.is_empty() && tail != noun || total < taken {
        return None;
    }
    let ask = ask.strip_suffix(unit)?;
    let valid = if verb.starts_with('关') {
        noun.ends_with('灯') && matches!(ask, "还亮几" | "还亮着几" | "仍亮着几" | "还亮多少")
    } else {
        matches!(ask, "还剩几" | "剩下几" | "还剩多少" | "剩余多少")
    };
    valid.then_some(total - taken)
}

pub fn answer(raw: &str, out: &mut TextBuf<512>) -> bool {
    let q = raw.trim().trim_end_matches(['？', '?', '。']).trim_end();
    if q.len() > 128
        || [
            "不要回答",
            "为什么",
            "解释",
            "不计算",
            "不要计算",
            "翻译",
            "举例",
            "“",
            "”",
            "详细",
        ]
        .iter()
        .any(|w| q.contains(w))
    {
        return false;
    }
    if let Some(left) = remaining(q) {
        let _ = write!(out, "{left}");
        return true;
    }
    if let Some(result) = comparison(q) {
        out.set(result);
        return true;
    }
    // A bare ISO date is not a subtraction request.
    if q.len() == 10 && q.as_bytes()[4] == b'-' && q.as_bytes()[7] == b'-' {
        return false;
    }
    let expr = match q.rsplit_once(['：', ':']) {
        Some((hint, body))
            if hint.contains("计算")
                && !hint.contains(['不', '别', '勿'])
                && (hint.contains("只输出") || hint.ends_with("计算")) =>
        {
            body
        }
        _ => q,
    };
    let expr = expr
        .strip_suffix('=')
        .or_else(|| expr.strip_suffix("是多少"))
        .unwrap_or(expr);
    if let Some(n) = expression(expr) {
        let _ = write!(out, "{n}");
    } else if let Some(year) = q
        .strip_suffix("是闰年吗")
        .and_then(|p| p.strip_suffix('年').unwrap_or(p).parse::<u32>().ok())
        .filter(|n| *n > 0)
    {
        out.set(if year % 400 == 0 || (year % 4 == 0 && year % 100 != 0) {
            "是"
        } else {
            "不是"
        });
    } else if let Some(t) = time_add(q) {
        let _ = write!(out, "{:02}:{:02}", t / 60, t % 60);
    } else if let Some(day) = weekday(q) {
        out.set(day);
    } else {
        let time = q
            .strip_prefix("请把")
            .or_else(|| q.strip_prefix("把"))
            .unwrap_or(q);
        let time = time.strip_suffix("，不要写计算过程").unwrap_or(time);
        let Some(span) = [
            "合成一个总秒数",
            "一共多少秒",
            "共多少秒",
            "换算成秒",
            "等于多少秒",
            "是多少秒",
        ]
        .iter()
        .find_map(|s| time.strip_suffix(s)) else {
            return false;
        };
        let Some(n) = seconds(span) else {
            return false;
        };
        let _ = write!(out, "{n}");
    }
    true
}
