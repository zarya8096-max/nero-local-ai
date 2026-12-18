use serde::{Deserialize, Serialize};

/// Fixed-point precision: 1_000_000 micro-units = 1.0 (zero IEEE-754 drift on financial arithmetic!)
const SCALE: i128 = 1_000_000;
const SCALE_F64: f64 = 1_000_000.0;

#[derive(Debug, Clone, Copy)]
enum ExactNum {
    /// Exact fixed-point integer scaled by 10^6 (covers up to +-1.7e32 with 6 exact decimals!)
    Fixed(i128),
    /// Fallback high-precision f64 for transcendental operations or extreme magnitudes
    Float(f64),
}

impl ExactNum {
    fn from_f64(v: f64) -> Self {
        if v.is_finite() && v.abs() < 1e24 {
            let scaled = (v * SCALE_F64).round();
            if scaled.is_finite() && scaled.abs() < (i128::MAX / 4) as f64 {
                return Self::Fixed(scaled as i128);
            }
        }
        Self::Float(v)
    }

    fn to_f64(self) -> f64 {
        match self {
            Self::Fixed(x) => (x as f64) / SCALE_F64,
            Self::Float(x) => x,
        }
    }

    fn add(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::Fixed(a), Self::Fixed(b)) => a
                .checked_add(b)
                .map(Self::Fixed)
                .unwrap_or_else(|| Self::Float(self.to_f64() + rhs.to_f64())),
            _ => Self::Float(self.to_f64() + rhs.to_f64()),
        }
    }

    fn sub(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::Fixed(a), Self::Fixed(b)) => a
                .checked_sub(b)
                .map(Self::Fixed)
                .unwrap_or_else(|| Self::Float(self.to_f64() - rhs.to_f64())),
            _ => Self::Float(self.to_f64() - rhs.to_f64()),
        }
    }

    fn mul(self, rhs: Self) -> Self {
        match (self, rhs) {
            (Self::Fixed(a), Self::Fixed(b)) => {
                if let Some(prod) = a.checked_mul(b) {
                    // Round-half-away-from-zero division by SCALE
                    let half = if prod >= 0 { SCALE / 2 } else { -(SCALE / 2) };
                    Self::Fixed((prod + half) / SCALE)
                } else {
                    Self::Float(self.to_f64() * rhs.to_f64())
                }
            }
            _ => Self::Float(self.to_f64() * rhs.to_f64()),
        }
    }

    fn div(self, rhs: Self) -> Result<Self, String> {
        let rv = rhs.to_f64();
        if rv.abs() < 1e-15 {
            return Err("تقسیم بر صفر مجاز نیست".into());
        }
        match (self, rhs) {
            (Self::Fixed(a), Self::Fixed(b)) if b != 0 => {
                if let Some(num) = a.checked_mul(SCALE) {
                    // Exact fixed-point division if remainder is zero or rounded cleanly
                    let q = num / b;
                    let rem = num % b;
                    let round = if rem.abs() * 2 >= b.abs() {
                        if (a >= 0) == (b >= 0) { 1 } else { -1 }
                    } else {
                        0
                    };
                    Ok(Self::Fixed(q + round))
                } else {
                    Ok(Self::Float(self.to_f64() / rv))
                }
            }
            _ => Ok(Self::Float(self.to_f64() / rv)),
        }
    }

    fn pow(self, rhs: Self) -> Result<Self, String> {
        let exp_f = rhs.to_f64();
        if exp_f.abs() > 1000.0 {
            return Err("توان بیش از حد مجاز است".into());
        }
        let val = self.to_f64().powf(exp_f);
        if !val.is_finite() {
            return Err("نتیجه توان نامتناهی یا نامعتبر است".into());
        }
        Ok(Self::from_f64(val))
    }

    fn format_exact(self) -> String {
        match self {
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
                    if neg {
                        format!("-{}.{}", int_str, frac_trimmed)
                    } else {
                        format!("{}.{}", int_str, frac_trimmed)
                    }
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
    pub exact_fixed_point: bool,
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Num(i128, bool, f64), // (scaled_i128, is_fixed, raw_f64)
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

/// Normalizes Persian/Arabic digits, math words, and unit scales into clean evaluable expression syntax.
pub fn normalize_math_text(input: &str) -> String {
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

    // Replace Persian natural-language math phrases with exact operators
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
        s = s.replace(pat, rep);
    }

    // Handle `X % از Y` -> `X * 0.01 * Y`
    s = s.replace("% از", "* 0.01 *");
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
        let mut frac_padded = frac_s.chars().take(6).collect::<String>();
        while frac_padded.len() < 6 {
            frac_padded.push('0');
        }
        let frac_v: i128 = frac_padded.parse::<i128>().unwrap_or(0);
        let raw_f: f64 = clean.parse::<f64>().unwrap_or(0.0);
        if let Some(scaled) = int_v.checked_mul(SCALE).and_then(|v| v.checked_add(frac_v)) {
            if frac_s.len() <= 6 {
                return Ok(Token::Num(scaled, true, raw_f));
            }
        }
        Ok(Token::Num(0, false, raw_f))
    } else {
        let raw_f: f64 = clean.parse::<f64>().map_err(|_| format!("عدد نامعتبر: {}", lit))?;
        if let Ok(iv) = clean.parse::<i128>() {
            if let Some(scaled) = iv.checked_mul(SCALE) {
                return Ok(Token::Num(scaled, true, raw_f));
            }
        }
        Ok(Token::Num(0, false, raw_f))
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
                    // Thousands separator `,123` (NOT a function argument separator!)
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
                Ok(ExactNum::Fixed(0).sub(v))
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<ExactNum, String> {
        let mut v = self.parse_primary()?;
        while matches!(self.peek(), Some(Token::Percent)) {
            self.next();
            v = v.div(ExactNum::Fixed(100 * SCALE))?;
        }
        Ok(v)
    }

    fn parse_primary(&mut self) -> Result<ExactNum, String> {
        match self.next() {
            Some(Token::Num(scaled, true, _)) => Ok(ExactNum::Fixed(scaled)),
            Some(Token::Num(_, false, raw)) => Ok(ExactNum::Float(raw)),
            Some(Token::LParen) => {
                let v = self.parse_expr()?;
                match self.next() {
                    Some(Token::RParen) => Ok(v),
                    _ => Err("پرانتز بسته ')' یافت نشد".into()),
                }
            }
            Some(Token::Ident(name)) => {
                // Support both `sqrt(625)` and Persian shorthand `sqrt 625`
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
            Ok(ExactNum::from_f64(x.sqrt()))
        }
        "abs" => {
            need(1)?;
            Ok(ExactNum::from_f64(args[0].to_f64().abs()))
        }
        "round" => {
            need(1)?;
            Ok(ExactNum::from_f64(args[0].to_f64().round()))
        }
        "floor" => {
            need(1)?;
            Ok(ExactNum::from_f64(args[0].to_f64().floor()))
        }
        "ceil" => {
            need(1)?;
            Ok(ExactNum::from_f64(args[0].to_f64().ceil()))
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
        "sum" => Ok(args.iter().copied().fold(ExactNum::Fixed(0), ExactNum::add)),
        "avg" | "mean" => {
            if args.is_empty() {
                return Err("avg حداقل یک عدد می‌خواهد".into());
            }
            let total = args.iter().copied().fold(ExactNum::Fixed(0), ExactNum::add);
            total.div(ExactNum::Fixed((args.len() as i128) * SCALE))
        }
        "vat" => {
            need(1)?;
            Ok(args[0].mul(ExactNum::Fixed(SCALE / 10)))
        }
        "with_vat" => {
            need(1)?;
            Ok(args[0].mul(ExactNum::Fixed(1_100_000)))
        }
        "unvat" => {
            need(1)?;
            args[0].div(ExactNum::Fixed(1_100_000))
        }
        // Financial TVM functions: pv(pmt, periodic_rate, n), fv(pv, periodic_rate, n), pmt(pv, periodic_rate, n)
        "pv" => {
            need(3)?;
            let pmt = args[0].to_f64();
            let r = args[1].to_f64();
            let n = args[2].to_f64();
            let v = if r.abs() < 1e-12 {
                pmt * n
            } else {
                pmt * (1.0 - (1.0 + r).powf(-n)) / r
            };
            Ok(ExactNum::from_f64(v))
        }
        "fv" => {
            need(3)?;
            let pv = args[0].to_f64();
            let r = args[1].to_f64();
            let n = args[2].to_f64();
            Ok(ExactNum::from_f64(pv * (1.0 + r).powf(n)))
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

/// Evaluates a standalone mathematical expression with exact 128-bit fixed-point arithmetic.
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
    Ok(MathEvalResult {
        normalized_expression: cleaned.to_string(),
        value: val.to_f64(),
        formatted: val.format_exact(),
        exact_fixed_point: matches!(val, ExactNum::Fixed(_)),
    })
}

/// Extracts and evaluates an embedded mathematical expression from natural Persian or English prose.
/// Avoids false positives on Jalali dates (`1405/01/15`), card numbers, or plain single numbers.
pub fn try_extract_and_eval_math(text: &str) -> Option<MathEvalResult> {
    let norm = normalize_math_text(text);

    // Reject Jalali/Gregorian dates like 1405/01/15 before scanning for `/`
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

    // Collect contiguous math-valid candidate segments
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
        // Avoid interpreting `-123` standalone negative token as a full expression unless parenthesized/operated
        let op_count = trimmed
            .chars()
            .filter(|c| matches!(c, '+' | '-' | '*' | '/' | '^' | '%'))
            .count();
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
