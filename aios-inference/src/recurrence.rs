//! Draft from equal-shaped spans in this answer. A new numeric series can
//! start with two observed fields and a nonempty intervening literal.
//! Literal tokens must agree. Decimal fields may vary by a consistent signed
//! step. No text is emitted until every preceding proposal passes verification.
use super::CTX;
#[derive(Clone, Copy, Default)]
struct Field {
    value: i64,
    digits: usize,
    zero_pad: bool,
}
const ZERO: u32 = b'0' as u32 - 33; // first ten ASCII digits in the pinned byte BPE
fn digit(t: u32) -> bool {
    (ZERO..ZERO + 10).contains(&t)
}

pub(super) fn propose(tokens: &[u32], dst: &mut [u32]) -> usize {
    if tokens.len() < 3 || tokens.len() > CTX || dst.is_empty() {
        return 0;
    }
    let mut fields = [Field::default(); CTX];
    let mut n = 0;
    for &t in tokens {
        if t >= 151643 {
            return 0;
        }
        if digit(t) {
            if n == 0 || fields[n - 1].digits == 0 {
                n += 1;
            }
            let f = &mut fields[n - 1];
            if f.digits >= 12 {
                return 0;
            }
            if f.digits == 1 && f.value == 0 {
                f.zero_pad = true
            }
            f.value = f.value * 10 + (t - ZERO) as i64;
            f.digits += 1;
        } else {
            fields[n].value = t as i64;
            n += 1
        }
    }
    // Rotate the first two numeric observations to the end of a period.
    // A third, inconsistent observation always disables this shortcut.
    if n >= 3 && fields[n - 1].digits > 0 {
        let mut numbers = (0..n - 1).rev().filter(|&i| fields[i].digits > 0);
        if let Some(prev) = numbers.next() {
            let width = n - prev - 1;
            if width >= 2 && width <= 12 && numbers.next().is_none() {
                let mut count = 0;
                let last = fields[n - 1];
                let step = last.value - fields[prev].value;
                for j in 1..=dst.len() {
                    for f in &fields[prev + 1..n - 1] {
                        dst[count] = f.value as u32;
                        count += 1;
                        if count == dst.len() {
                            return count;
                        }
                    }
                    let value = last.value + j as i64 * step;
                    if value < 0 {
                        return count;
                    }
                    count += write_number(last, value, &mut dst[count..]);
                    if count == dst.len() {
                        return count;
                    }
                }
            }
        }
    }
    'period: for width in 1..=n / 3 {
        let last = &fields[n - width..n];
        let prior = &fields[n - 2 * width..n - width];
        let older = &fields[n - 3 * width..n - 2 * width];
        for j in 0..width {
            let (a, b, c) = (older[j], prior[j], last[j]);
            if (a.digits == 0) != (b.digits == 0) || (a.digits == 0) != (c.digits == 0) {
                continue 'period;
            }
            if b.value - a.value != c.value - b.value || (a.digits == 0 && a.value != c.value) {
                continue 'period;
            }
        }
        let mut count = 0;
        for step in 1..=dst.len() {
            for j in 0..width {
                let f = last[j];
                if f.digits == 0 {
                    dst[count] = f.value as u32;
                    count += 1;
                } else {
                    let value = f.value + step as i64 * (f.value - prior[j].value);
                    if value < 0 {
                        return count;
                    }
                    count += write_number(f, value, &mut dst[count..]);
                }
                if count == dst.len() {
                    return count;
                }
            }
        }
        return count;
    }
    0
}

fn write_number(f: Field, mut value: i64, dst: &mut [u32]) -> usize {
    let mut buf = [ZERO; 16];
    let mut start = buf.len();
    loop {
        start -= 1;
        buf[start] += (value % 10) as u32;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    if f.zero_pad {
        start = start.min(buf.len() - f.digits)
    }
    let take = (buf.len() - start).min(dst.len());
    dst[..take].copy_from_slice(&buf[start..start + take]);
    take
}
#[cfg(test)]
mod tests {
    use super::*;
    fn check(input: &str, expected: &str) {
        let mut src = [0; CTX];
        for (dst, b) in src.iter_mut().zip(input.bytes()) {
            *dst = (b - 33) as u32;
        }
        let mut out = [0; 32];
        let n = propose(&src[..input.len()], &mut out[..expected.len().max(1)]);
        assert_eq!(n, expected.len());
        for (id, b) in out.iter().zip(expected.bytes()) {
            assert_eq!(*id, (b - 33) as u32);
        }
    }
    #[test]
    fn multi_field_steps_and_carry() {
        check("x07:y90;x09:y85;x11:y80;", "x13:y75;x15:y70;");
        check("t8/t9/t10/", "t11/t12/t13/");
        check("r001;r003;r005;", "r007;r009;");
        check("abcdabcdabcd", "abcdabc");
    }
    #[test]
    fn infer_early_template_only_with_an_anchor() {
        check("4|7", "|10|13");
        check("id52::id50", "::id48::id46");
        check("temp:2/6", "/10/14");
        check("v9:v10", ":v11:v12");
        check("v002/004", "/006/008");
        check("1", "");
        check("abcdef", "");
    }
    #[test]
    fn abstains_on_unstable_or_special_data() {
        check("ax1;ax3;ax6;", "");
        check("x1-x2-", "");
        check("99999999999999,", "");
        assert_eq!(propose(&[151643; 6], &mut [0; 5]), 0);
        check("v6/v4/v2/", "v0/v");
    }
}
