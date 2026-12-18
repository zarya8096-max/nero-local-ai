use serde::{Deserialize, Serialize};

const SCALE: i128 = 1_000_000;
const SCALE_F64: f64 = 1_000_000.0;

fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    a = a.saturating_abs();
    b = b.saturating_abs();
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

#[derive(Debug, Clone, Copy)]
enum ExactNum {
    /// Reduced exact 128-bit rational (num / den) with den > 0 — ZERO division/fraction drift (`(1/3)*3 == 1`)!
    Ratio(i128, i128),
    /// Fixed-point fallback scaled by 10^6
    Fixed(i128),
    /// Transcendental / extreme-magnitude fallback
    Float(f64),
}

impl ExactNum {
    fn ratio(mut num: i128, mut den: i128) -> Self {
        if den == 0 {
            return Self::Float(f64::NAN);
        }
        if den < 0 {
            if let (Some(nn), Some(nd)) = (num.checked_neg(), den.checked_neg()) {
                num = nn;
                den = nd;
            } else {
                return Self::Float((num as f64) / (den as f64));
            }
        }
        if num == 0 {
            return Self::Ratio(0, 1);
        }
        let g = gcd_i128(num, den);
        Self::Ratio(num / g, den / g)
    }

    fn from_decimal_parts(int_part: i128, frac_digits: &str) -> Self {
        if frac_digits.is_empty() {
            return Self::Ratio(int_part, 1);
        }
        if frac_digits.len() <= 12 {
            let ten: i128 = 10;
            if let Some(den) = ten.checked_pow(frac_digits.len() as u32) {
                if let Ok(frac_v) = frac_digits.parse::<i128>() {
                    if let Some(num) = int_part
                        .checked_mul(den)
                        .and_then(|v| if int_part < 0 { v.checked_sub(frac_v) } else { v.checked_add(frac_v) })
                    {
                        return Self::ratio(num, den);
                    }
                }
            }
        }
        let f: f64 = format!("{}.{}", int_part, frac_digits).parse().unwrap_or(0.0);
        Self::from_f64(f)
    }

    fn from_f64(v: f64) -> Self {
        if v.is_finite() && v.abs() < 1e20 {
            let scaled = (v * SCALE_F64).round();
            if scaled.is_finite() && scaled.abs() < (i128::MAX / 4) as f64 {
                return Self::Fixed(scaled as i128);
            }
        }
        Self::Float(v)
    }

    fn to_ratio(self) -> Option<(i128, i128)> {
        match self {
            Self::Ratio(n, d) => Some((n, d)),
            Self::Fixed(x) => {
                let g = gcd_i128(x, SCALE);
                Some((x / g, SCALE / g))
            }
            Self::Float(_) => None,
        }
    }

    fn to_f64(self) -> f64 {
        match self {
            Self::Ratio(n, d) => (n as f64) / (d as f64),
            Self::Fixed(x) => (x as f64) / SCALE_F64,
            Self::Float(x) => x,
        }
    }

    fn is_exact(self) -> bool {
        matches!(self, Self::Ratio(_, _) | Self::Fixed(_))
    }

    fn add(self, rhs: Self) -> Self {
        if let (Some((a, b)), Some((c, d))) = (self.to_ratio(), rhs.to_ratio()) {
            let g = gcd_i128(b, d);
            let bd = b / g;
            let dd = d / g;
            if let (Some(ad), Some(cb), Some(den)) = (a.checked_mul(dd), c.checked_mul(bd), bd.checked_mul(d)) {
                if let Some(num) = ad.checked_add(cb) {
                    return Self::ratio(num, den);
                }
            }
        }
        Self::Float(self.to_f64() + rhs.to_f64())
    }

    fn sub(self, rhs: Self) -> Self {
        if let (Some((a, b)), Some((c, d))) = (self.to_ratio(), rhs.to_ratio()) {
            let g = gcd_i128(b, d);
            let bd = b / g;
            let dd = d / g;
            if let (Some(ad), Some(cb), Some(den)) = (a.checked_mul(dd), c.checked_mul(bd), bd.checked_mul(d)) {
                if let Some(num) = ad.checked_sub(cb) {
                    return Self::ratio(num, den);
                }
            }
        }
        Self::Float(self.to_f64() - rhs.to_f64())
    }

    fn mul(self, rhs: Self) -> Self {
        if let (Some((a, b)), Some((c, d))) = (self.to_ratio(), rhs.to_ratio()) {
            // Cross-reduce BEFORE multiplying so huge numbers like `(10/3) * 300,000,000` NEVER overflow!
            let g1 = gcd_i128(a, d);
            let g2 = gcd_i128(c, b);
            let ar = a / g1;
            let dr = d / g1;
            let cr = c / g2;
            let br = b / g2;
            if let (Some(num), Some(den)) = (ar.checked_mul(cr), br.checked_mul(dr)) {
                return Self::ratio(num, den);
            }
        }
        Self::Float(self.to_f64() * rhs.to_f64())
    }

    fn div(self, rhs: Self) -> Result<Self, String> {
        if rhs.to_f64().abs() < 1e-18 {
            return Err("تقسیم بر صفر مجاز نیست".into());
        }
        if let (Some((a, b)), Some((c, d))) = (self.to_ratio(), rhs.to_ratio()) {
            if c != 0 {
                let g1 = gcd_i128(a, c);
                let g2 = gcd_i128(d, b);
                let ar = a / g1;
                let cr = c / g1;
                let dr = d / g2;
                let br = b / g2;
                if let (Some(num), Some(den)) = (ar.checked_mul(dr), br.checked_mul(cr)) {
                    return Ok(Self::ratio(num, den));
                }
            }
        }
        Ok(Self::Float(self.to_f64() / rhs.to_f64()))
    }

    fn pow(self, rhs: Self) -> Result<Self, String> {
        let exp_f = rhs.to_f64();
        if exp_f.abs() > 1000.0 {
            return Err("توان بیش از حد مجاز است".into());
        }
        if let Some((n, d)) = self.to_ratio() {
            if let Some((en, ed)) = rhs.to_ratio() {
                if ed == 1 && (0..=64).contains(&en) {
                    if let (Some(pn), Some(pd)) = (n.checked_pow(en as u32), d.checked_pow(en as u32)) {
                        return Ok(Self::ratio(pn, pd));
                    }
                }
                if ed == 1 && (-32..0).contains(&en) && n != 0 {
                    let p = (-en) as u32;
                    if let (Some(pn), Some(pd)) = (d.checked_pow(p), n.checked_pow(p)) {
                        return Ok(Self::ratio(pn, pd));
                    }
                }
            }
        }
        let val = self.to_f64().powf(exp_f);
        if !val.is_finite() {
            return Err("نتیجه توان نامتناهی یا نامعتبر است".into());
        }
        Ok(Self::Float(val))
    }

    fn format_exact(self) -> String {
        match self {
            Self::Ratio(num, den) => {
                if den == 1 {
                    let neg = num < 0;
                    let s = format_thousands_u128(num.unsigned_abs());
                    return if neg { format!("-{}", s) } else { s };
                }
                // Check if denominator terminates in base 10 (only factors 2 and 5) up to 10 digits
                let mut rem = den;
                let mut p2 = 0u32;
                let mut p5 = 0u32;
                while rem % 2 == 0 { rem /= 2; p2 += 1; }
                while rem % 5 == 0 { rem /= 5; p5 += 1; }
                if rem == 1 && p2.max(p5) <= 10 {
                    let places = p2.max(p5);
                    let scale = 10i128.pow(places);
                    let scaled = (num.unsigned_abs() * (scale as u128)) / (den as u128);
                    let int_part = scaled / (scale as u128);
                    let frac_part = scaled % (scale as u128);
                    let int_str = format_thousands_u128(int_part);
                    let neg = num < 0;
                    if frac_part == 0 {
                        return if neg { format!("-{}", int_str) } else { int_str };
                    }
                    let frac_raw = format!("{:0width$}", frac_part, width = places as usize);
                    let frac_trimmed = frac_raw.trim_end_matches('0');
                    return if neg {
                        format!("-{}.{}", int_str, frac_trimmed)
                    } else {
                        format!("{}.{}", int_str, frac_trimmed)
                    };
                }
                // Non-terminating rational (e.g. 1/3): show clean decimal + exact rational precision
                let neg = num < 0;
                let abs_n = num.unsigned_abs();
                let abs_d = den as u128;
                let scaled = (abs_n.saturating_mul(1_000_000) + abs_d / 2) / abs_d;
                let int_part = scaled / 1_000_000;
                let frac_part = scaled % 1_000_000;
                let int_str = format_thousands_u128(int_part);
                if frac_part == 0 {
                    if neg { format!("-{}", int_str) } else { int_str }
                } else {
                    let frac_raw = format!("{:06}", frac_part);
                    let frac_trimmed = frac_raw.trim_end_matches('0');
                    if neg { format!("-{}.{}", int_str, frac_trimmed) } else { format!("{}.{}", int_str, frac_trimmed) }
                }
            }
            Self::Fixed(x) => {
                let neg = x < 0;
                let abs = x.unsigned_abs();
                let int_part = abs / (SCALE as u128);
                let frac_part = abs % (SCALE as u128);
                let int_str = format_thousands_u128(int_part);
                if frac_part == 0 {
                    if neg { format!("-{}", int_str) } else { int_str }
                } else {
                    let frac_raw = format!("{:06}", frac_part);
                    let frac_trimmed = frac_raw.trim_end_matches('0');
                    if neg { format!("-{}.{}", int_str, frac_trimmed) } else { format!("{}.{}", int_str, frac_trimmed) }
                }
            }
            Self::Float(f) => format_number_f64(f),
        }
    }
}

pub fn format_thousands_u128(n: u128) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

pub fn format_number_f64(v: f64) -> String {
    if !v.is_finite() {
        return "NaN".into();
    }
    if v.abs() < 1e-9 {
        return "0".into();
    }
    if (v - v.round()).abs() < 1e-6 && v.abs() < 1e18 {
        let neg = v < 0.0;
        let abs = v.round().abs() as u128;
        let s = format_thousands_u128(abs);
        if neg { format!("-{}", s) } else { s }
    } else {
        let neg = v < 0.0;
        let abs = v.abs();
        let int_p = abs.trunc() as u128;
        let frac = format!("{:.4}", abs - abs.trunc());
        let frac_part = frac.trim_start_matches("0.").trim_end_matches('0');
        let int_s = format_thousands_u128(int_p);
        if frac_part.is_empty() {
            if neg { format!("-{}", int_s) } else { int_s }
        } else if neg {
            format!("-{}.{}", int_s, frac_part)
        } else {
            format!("{}.{}", int_s, frac_part)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MathEvalResult {
    pub normalized_expression: String,
    pub value: f64,
    pub formatted: String,
    pub exact_rational: Option<String>,
    pub exact_fixed_point: bool,
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Num(ExactNumKind),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    Percent,
    LParen,
    RParen,
    Comma,
}

#[derive(Debug, Clone, PartialEq)]
enum ExactNumKind {
    Ratio(i128, i128),
    Float(f64),
}

/// Normalizes Persian/Arabic digits, math words, and unit scales into clean evaluable expression syntax.
/// Fast-paths pure ASCII expressions without repeated multi-pass heap allocations.
pub fn normalize_math_text(input: &str) -> String {
    if input.is_ascii() {
        return if input.contains("**") {
            input.replace("**", "^")
        } else {
            input.to_string()
        };
    }

    let mut s = String::with_capacity(input.len() + 32);
    for ch in input.chars() {
        let mapped = match ch {
            '۰' | '٠' => '0',
            '۱' | '١' => '1',
            '۲' | '٢' => '2',
            '۳' | '٣' => '3',
            '۴' | '٤' => '4',
            '۵' | '٥' => '5',
            '۶' | '٦' => '6',
            '۷' | '٧' => '7',
            '۸' | '٨' => '8',
            '۹' | '٩' => '9',
            '×' | '∗' | '✕' => '*',
            '÷' => '/',
            '−' | '–' | '—' => '-',
            '٫' => '.',
            '٬' => ',',
            '٪' => '%',
            '（' => '(',
            '）' => ')',
            '\u{200c}' | '\u{200f}' | '\u{200e}' => ' ',
            other => other,
        };
        s.push(mapped);
    }

    let replacements = [
        ("درصد از", "* 0.01 *"),
        ("درصدِ", "* 0.01 *"),
        ("درصد", "%"),
        ("به علاوه", "+"),
        ("بعلاوه", "+"),
        ("به اضافه", "+"),
        ("جمع با", "+"),
        ("منهای", "-"),
        ("ضربدر", "*"),
        ("ضرب در", "*"),
        ("تقسیم بر", "/"),
        ("به توان", "^"),
        ("توان", "^"),
        ("جذر", "sqrt"),
        ("میلیارد", " * 1000000000 "),
        ("میلیون", " * 1000000 "),
        ("ملیون", " * 1000000 "),
        ("هزار", " * 1000 "),
        ("**", "^"),
    ];
    for (pat, rep) in replacements {
        if s.contains(pat) {
            s = s.replace(pat, rep);
        }
    }
    if s.contains("% از") {
        s = s.replace("% از", "* 0.01 *");
    }
    s
}

fn parse_number_literal(lit: &str) -> Result<Token, String> {
    let clean: String = lit.chars().filter(|&c| c != ',' && c != '_').collect();
    if let Some((int_s, frac_s)) = clean.split_once('.') {
        let int_v: i128 = if int_s.is_empty() {
            0
        } else {
            int_s.parse::<i128>().map_err(|_| format!("عدد نامعتبر: {}", lit))?
        };
        match ExactNum::from_decimal_parts(int_v, frac_s) {
            ExactNum::Ratio(n, d) => Ok(Token::Num(ExactNumKind::Ratio(n, d))),
            other => Ok(Token::Num(ExactNumKind::Float(other.to_f64()))),
        }
    } else if let Ok(iv) = clean.parse::<i128>() {
        Ok(Token::Num(ExactNumKind::Ratio(iv, 1)))
    } else {
        let f: f64 = clean.parse::<f64>().map_err(|_| format!("عدد نامعتبر: {}", lit))?;
        Ok(Token::Num(ExactNumKind::Float(f)))
    }
}

fn tokenize(expr: &str) -> Result<Vec<Token>, String> {
    let chars: Vec<char> = expr.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || (c == '.' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit()) {
            let start = i;
            let mut has_dot = c == '.';
            i += 1;
            while i < chars.len() {
                let nc = chars[i];
                if nc.is_ascii_digit() {
                    i += 1;
                } else if nc == '.' && !has_dot {
                    has_dot = true;
                    i += 1;
                } else if nc == ',' && i + 3 < chars.len()
                    && chars[i + 1].is_ascii_digit()
                    && chars[i + 2].is_ascii_digit()
                    && chars[i + 3].is_ascii_digit()
                    && !has_dot
                {
                    i += 1;
                } else {
                    break;
                }
            }
            let lit: String = chars[start..i].iter().collect();
            out.push(parse_number_literal(&lit)?);
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            i += 1;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let id: String = chars[start..i].iter().collect();
            out.push(Token::Ident(id.to_ascii_lowercase()));
            continue;
        }
        match c {
            '+' => out.push(Token::Plus),
            '-' => out.push(Token::Minus),
            '*' => out.push(Token::Star),
            '/' => out.push(Token::Slash),
            '^' => out.push(Token::Caret),
            '%' => out.push(Token::Percent),
            '(' => out.push(Token::LParen),
            ')' => out.push(Token::RParen),
            ',' => out.push(Token::Comma),
            _ => return Err(format!("کاراکتر ناشناخته در عبارت ریاضی: '{}'", c)),
        }
        i += 1;
    }
    Ok(out)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<Token> {
        if self.pos < self.tokens.len() {
            let t = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn parse_expr(&mut self) -> Result<ExactNum, String> {
        let mut lhs = self.parse_term()?;
        loop {
            match self.peek() {
                Some(Token::Plus) => {
                    self.next();
                    let rhs = self.parse_term()?;
                    lhs = lhs.add(rhs);
                }
                Some(Token::Minus) => {
                    self.next();
                    let rhs = self.parse_term()?;
                    lhs = lhs.sub(rhs);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<ExactNum, String> {
        let mut lhs = self.parse_power()?;
        loop {
            match self.peek() {
                Some(Token::Star) => {
                    self.next();
                    let rhs = self.parse_power()?;
                    lhs = lhs.mul(rhs);
                }
                Some(Token::Slash) => {
                    self.next();
                    let rhs = self.parse_power()?;
                    lhs = lhs.div(rhs)?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_power(&mut self) -> Result<ExactNum, String> {
        let base = self.parse_unary()?;
        if matches!(self.peek(), Some(Token::Caret)) {
            self.next();
            let exp = self.parse_power()?;
            base.pow(exp)
        } else {
            Ok(base)
        }
    }

    fn parse_unary(&mut self) -> Result<ExactNum, String> {
        match self.peek() {
            Some(Token::Plus) => {
                self.next();
                self.parse_unary()
            }
            Some(Token::Minus) => {
                self.next();
                let v = self.parse_unary()?;
                Ok(ExactNum::Ratio(0, 1).sub(v))
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<ExactNum, String> {
        let mut v = self.parse_primary()?;
        while matches!(self.peek(), Some(Token::Percent)) {
            self.next();
            v = v.div(ExactNum::Ratio(100, 1))?;
        }
        Ok(v)
    }

    fn parse_primary(&mut self) -> Result<ExactNum, String> {
        match self.next() {
            Some(Token::Num(ExactNumKind::Ratio(n, d))) => Ok(ExactNum::ratio(n, d)),
            Some(Token::Num(ExactNumKind::Float(f))) => Ok(ExactNum::Float(f)),
            Some(Token::LParen) => {
                let v = self.parse_expr()?;
                match self.next() {
                    Some(Token::RParen) => Ok(v),
                    _ => Err("پرانتز بسته ')' یافت نشد".into()),
                }
            }
            Some(Token::Ident(name)) => {
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.next();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Token::RParen)) {
                        loop {
                            args.push(self.parse_expr()?);
                            if matches!(self.peek(), Some(Token::Comma)) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.next(), Some(Token::RParen)) {
                        return Err(format!("پرانتز بسته تابع '{}' یافت نشد", name));
                    }
                    eval_builtin_func(&name, &args)
                } else if name == "pi" {
                    Ok(ExactNum::Float(std::f64::consts::PI))
                } else if name == "e" {
                    Ok(ExactNum::Float(std::f64::consts::E))
                } else if name == "sqrt" {
                    let arg = self.parse_unary()?;
                    eval_builtin_func("sqrt", &[arg])
                } else {
                    Err(format!("شناسه ناشناخته: '{}'", name))
                }
            }
            _ => Err("عبارت ریاضی ناقص است".into()),
        }
    }
}

fn eval_builtin_func(name: &str, args: &[ExactNum]) -> Result<ExactNum, String> {
    let need = |n: usize| -> Result<(), String> {
        if args.len() != n {
            Err(format!("تابع {} دقیقاً {} آرگومان می‌خواهد", name, n))
        } else {
            Ok(())
        }
    };
    match name {
        "sqrt" => {
            need(1)?;
            let x = args[0].to_f64();
            if x < 0.0 {
                return Err("جذر عدد منفی در اعداد حقیقی تعریف نشده است".into());
            }
            let r = x.sqrt();
            // Preserve exactness when sqrt is an exact integer (e.g. sqrt(625) == 25)
            if (r - r.round()).abs() < 1e-12 && r.abs() < 1e15 {
                Ok(ExactNum::Ratio(r.round() as i128, 1))
            } else {
                Ok(ExactNum::Float(r))
            }
        }
        "abs" => {
            need(1)?;
            if let Some((n, d)) = args[0].to_ratio() {
                Ok(ExactNum::ratio(n.abs(), d))
            } else {
                Ok(ExactNum::Float(args[0].to_f64().abs()))
            }
        }
        "round" => {
            need(1)?;
            Ok(ExactNum::Ratio(args[0].to_f64().round() as i128, 1))
        }
        "floor" => {
            need(1)?;
            Ok(ExactNum::Ratio(args[0].to_f64().floor() as i128, 1))
        }
        "ceil" => {
            need(1)?;
            Ok(ExactNum::Ratio(args[0].to_f64().ceil() as i128, 1))
        }
        "ln" => {
            need(1)?;
            let x = args[0].to_f64();
            if x <= 0.0 {
                return Err("لگاریتم فقط برای اعداد مثبت تعریف شده است".into());
            }
            Ok(ExactNum::Float(x.ln()))
        }
        "log" | "log10" => {
            need(1)?;
            let x = args[0].to_f64();
            if x <= 0.0 {
                return Err("لگاریتم فقط برای اعداد مثبت تعریف شده است".into());
            }
            Ok(ExactNum::Float(x.log10()))
        }
        "exp" => {
            need(1)?;
            Ok(ExactNum::Float(args[0].to_f64().exp()))
        }
        "pow" => {
            need(2)?;
            args[0].pow(args[1])
        }
        "min" => {
            if args.is_empty() {
                return Err("min حداقل یک عدد می‌خواهد".into());
            }
            Ok(ExactNum::from_f64(
                args.iter().map(|a| a.to_f64()).fold(f64::INFINITY, f64::min),
            ))
        }
        "max" => {
            if args.is_empty() {
                return Err("max حداقل یک عدد می‌خواهد".into());
            }
            Ok(ExactNum::from_f64(
                args.iter().map(|a| a.to_f64()).fold(f64::NEG_INFINITY, f64::max),
            ))
        }
        "sum" => Ok(args.iter().copied().fold(ExactNum::Ratio(0, 1), ExactNum::add)),
        "avg" | "mean" => {
            if args.is_empty() {
                return Err("avg حداقل یک عدد می‌خواهد".into());
            }
            let total = args.iter().copied().fold(ExactNum::Ratio(0, 1), ExactNum::add);
            total.div(ExactNum::Ratio(args.len() as i128, 1))
        }
        "vat" => {
            need(1)?;
            Ok(args[0].mul(ExactNum::Ratio(1, 10)))
        }
        "with_vat" => {
            need(1)?;
            Ok(args[0].mul(ExactNum::Ratio(11, 10)))
        }
        "unvat" => {
            need(1)?;
            args[0].div(ExactNum::Ratio(11, 10))
        }
        "pv" => {
            need(3)?;
            let pmt = args[0].to_f64();
            let r = args[1].to_f64();
            let n = args[2].to_f64();
            let v = if r.abs() < 1e-12 { pmt * n } else { pmt * (1.0 - (1.0 + r).powf(-n)) / r };
            Ok(ExactNum::from_f64(v))
        }
        "fv" => {
            need(3)?;
            Ok(ExactNum::from_f64(args[0].to_f64() * (1.0 + args[1].to_f64()).powf(args[2].to_f64())))
        }
        "pmt" => {
            need(3)?;
            let pv = args[0].to_f64();
            let r = args[1].to_f64();
            let n = args[2].to_f64();
            if n <= 0.0 {
                return Err("تعداد دوره باید مثبت باشد".into());
            }
            let v = if r.abs() < 1e-12 {
                pv / n
            } else {
                let f = (1.0 + r).powf(n);
                pv * r * f / (f - 1.0)
            };
            Ok(ExactNum::from_f64(v))
        }
        "npv" => {
            if args.len() < 2 {
                return Err("npv نیاز به نرخ تنزیل و حداقل یک جریان نقدی دارد: npv(r, cf0, cf1, ...)".into());
            }
            let r = args[0].to_f64();
            let mut sum = 0.0;
            for (t, cf) in args[1..].iter().enumerate() {
                sum += cf.to_f64() / (1.0 + r).powi(t as i32);
            }
            Ok(ExactNum::from_f64(sum))
        }
        "cagr" => {
            need(3)?;
            let start = args[0].to_f64();
            let end = args[1].to_f64();
            let n = args[2].to_f64();
            if start <= 0.0 || end <= 0.0 || n <= 0.0 {
                return Err("پارامترهای cagr باید مثبت باشند".into());
            }
            Ok(ExactNum::Float((end / start).powf(1.0 / n) - 1.0))
        }
        _ => Err(format!("تابع ناشناخته: '{}'", name)),
    }
}

/// Evaluates a standalone mathematical expression with exact 128-bit Rational & Fixed-Point arithmetic.
pub fn eval_expression(input: &str) -> Result<MathEvalResult, String> {
    let norm = normalize_math_text(input);
    let cleaned = norm.trim().trim_end_matches('=').trim();
    if cleaned.is_empty() {
        return Err("عبارت خالی است".into());
    }
    let tokens = tokenize(cleaned)?;
    if tokens.is_empty() {
        return Err("هیچ عملوند عددی یافت نشد".into());
    }
    let mut parser = Parser { tokens, pos: 0 };
    let val = parser.parse_expr()?;
    if parser.pos < parser.tokens.len() {
        return Err("عبارت ریاضی دارای کاراکترهای اضافی است".into());
    }
    let exact_rational = match val {
        ExactNum::Ratio(n, d) if d > 1 => Some(format!("{}/{}", n, d)),
        ExactNum::Ratio(n, 1) => Some(n.to_string()),
        _ => None,
    };
    Ok(MathEvalResult {
        normalized_expression: cleaned.to_string(),
        value: val.to_f64(),
        formatted: val.format_exact(),
        exact_rational,
        exact_fixed_point: val.is_exact(),
    })
}

/// Extracts and evaluates an embedded mathematical expression from natural Persian or English prose.
pub fn try_extract_and_eval_math(text: &str) -> Option<MathEvalResult> {
    let norm = normalize_math_text(text);
    let mut date_scrubbed = String::with_capacity(norm.len());
    let chars: Vec<char> = norm.chars().collect();
    let mut idx = 0;
    while idx < chars.len() {
        if idx + 9 < chars.len()
            && chars[idx..idx + 4].iter().all(|c| c.is_ascii_digit())
            && chars[idx + 4] == '/'
            && chars[idx + 5..idx + 7].iter().all(|c| c.is_ascii_digit())
            && chars[idx + 7] == '/'
            && chars[idx + 8..idx + 10].iter().all(|c| c.is_ascii_digit())
        {
            date_scrubbed.push(' ');
            idx += 10;
            continue;
        }
        date_scrubbed.push(chars[idx]);
        idx += 1;
    }

    let mut best: Option<(usize, MathEvalResult)> = None;
    let mut cur = String::new();

    let flush = |seg: &str, best: &mut Option<(usize, MathEvalResult)>| {
        let trimmed = seg.trim().trim_matches(|c: char| matches!(c, ',' | '.' | ':'));
        let has_digit = trimmed.chars().any(|c| c.is_ascii_digit());
        let has_op_or_fn = trimmed.chars().any(|c| matches!(c, '+' | '-' | '*' | '/' | '^' | '%'))
            || trimmed.contains("sqrt")
            || trimmed.contains("pv(")
            || trimmed.contains("fv(")
            || trimmed.contains("pmt(")
            || trimmed.contains("npv(")
            || trimmed.contains("vat(")
            || trimmed.contains("unvat(")
            || trimmed.contains("cagr(")
            || trimmed.contains("pow(")
            || trimmed.contains("ln(")
            || trimmed.contains("log");

        if !has_digit || !has_op_or_fn {
            return;
        }
        let op_count = trimmed.chars().filter(|c| matches!(c, '+' | '-' | '*' | '/' | '^' | '%')).count();
        if op_count == 1 && trimmed.starts_with('-') && !trimmed.contains('(') {
            return;
        }
        if let Ok(res) = eval_expression(trimmed) {
            let score = trimmed.len();
            if best.as_ref().map(|(s, _)| score > *s).unwrap_or(true) {
                *best = Some((score, res));
            }
        }
    };

    for ch in date_scrubbed.chars() {
        let ok = ch.is_ascii_alphanumeric()
            || matches!(ch, '+' | '-' | '*' | '/' | '^' | '%' | '(' | ')' | '.' | ',' | '_' | ' ');
        if ok {
            cur.push(ch);
        } else {
            flush(&cur, &mut best);
            cur.clear();
        }
    }
    flush(&cur, &mut best);
    best.map(|(_, r)| r)
}
