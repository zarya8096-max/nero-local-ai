use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastReceiptExtraction {
    pub kind: String, // income, expense, transfer
    pub amount_toman: f64,
    pub raw_amount_was_rial: bool,
    pub title: String,
    pub bank_name: Option<String>,
    pub jalali_date: Option<String>,
    pub sayad_id: Option<String>,
    pub card_last4: Option<String>,
    #[serde(default)]
    pub trace_id: Option<String>,
    #[serde(default)]
    pub balance_after_toman: Option<f64>,
    pub suggested_category: String,
    pub suggested_gl_code: String,
    pub confidence: f32,
}

const BANK_PATTERNS: &[(&str, &str)] = &[
    ("بلوبانک", "بلوبانک"),
    ("بلو بانک", "بلوبانک"),
    ("بانک سامان", "بانک سامان"),
    ("سامان", "بانک سامان"),
    ("بانک ملت", "بانک ملت"),
    ("ملت", "بانک ملت"),
    ("بانک ملی ایران", "بانک ملی"),
    ("بانک ملی", "بانک ملی"),
    ("بانک پاسارگاد", "بانک پاسارگاد"),
    ("پاسارگاد", "بانک پاسارگاد"),
    ("بانک تجارت", "بانک تجارت"),
    ("تجارت", "بانک تجارت"),
    ("بانک صادرات", "بانک صادرات"),
    ("صادرات", "بانک صادرات"),
    ("بانک سپه", "بانک سپه"),
    ("سپه", "بانک سپه"),
    ("بانک کشاورزی", "بانک کشاورزی"),
    ("کشاورزی", "بانک کشاورزی"),
    ("بانک مسکن", "بانک مسکن"),
    ("بانک رفاه", "بانک رفاه"),
    ("رفاه کارگران", "بانک رفاه"),
    ("بانک پارسیان", "بانک پارسیان"),
    ("پارسیان", "بانک پارسیان"),
    ("اقتصاد نوین", "بانک اقتصاد نوین"),
    ("بانک شهر", "بانک شهر"),
    ("بانک آینده", "بانک آینده"),
    ("آینده", "بانک آینده"),
    ("بانک سینا", "بانک سینا"),
    ("بانک دی", "بانک دی"),
    ("بانک کارآفرین", "بانک کارآفرین"),
    ("کارآفرین", "بانک کارآفرین"),
    ("بانک گردشگری", "بانک گردشگری"),
    ("گردشگری", "بانک گردشگری"),
    ("بانک سرمایه", "بانک سرمایه"),
    ("ایران زمین", "بانک ایران‌زمین"),
    ("مهر ایران", "بانک مهر ایران"),
    ("بانک رسالت", "بانک رسالت"),
    ("رسالت", "بانک رسالت"),
    ("پست بانک", "پست بانک"),
    ("خاورمیانه", "بانک خاورمیانه"),
    ("ویپاد", "ویپاد (پاسارگاد)"),
    ("آبانک", "آبانک (آینده)"),
    ("موسسه ملل", "مؤسسه ملل"),
    ("بانک صنعت و معدن", "بانک صنعت و معدن"),
    ("بانک مرکزی", "بانک مرکزی"),
];

fn bank_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        let pats: Vec<&str> = BANK_PATTERNS.iter().map(|(k, _)| *k).collect();
        AhoCorasickBuilder::new()
            .match_kind(MatchKind::LeftmostLongest)
            .build(pats)
            .expect("valid bank aho-corasick")
    })
}

/// Ultra-fast single-pass UTF-8 Persian ('۰'-'۹') & Arabic ('٠'-'٩') digit normalizer + ZWNJ/separator cleanup.
pub fn normalize_persian_digits(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '۰' | '٠' => out.push('0'),
            '۱' | '١' => out.push('1'),
            '۲' | '٢' => out.push('2'),
            '۳' | '٣' => out.push('3'),
            '۴' | '٤' => out.push('4'),
            '۵' | '٥' => out.push('5'),
            '۶' | '٦' => out.push('6'),
            '۷' | '٧' => out.push('7'),
            '۸' | '٨' => out.push('8'),
            '۹' | '٩' => out.push('9'),
            '٬' | '،' => out.push(','),
            '٫' => out.push('.'),
            'ي' | 'ى' => out.push('ی'),
            'ك' => out.push('ک'),
            'ة' => out.push('ه'),
            '\u{200c}' => out.push(' '),
            '\u{200e}' | '\u{200f}' | '\u{feff}' => {}
            'A'..='Z' => out.push(ch.to_ascii_lowercase()),
            _ => out.push(ch),
        }
    }
    out
}

/// Universal Jalali date parser handling 4-digit (`1405/06/14`, `1405-06-14`, `1405.06.14`)
/// AND 2-digit Iranian bank SMS dates (`05/06/14`, `04-12-29`, `99/11/05`).
pub fn extract_jalali_date(norm: &str) -> Option<String> {
    let bytes = norm.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        if bytes[i].is_ascii_digit() {
            if i > 0 && (bytes[i - 1].is_ascii_digit() || bytes[i - 1] == b':') {
                i += 1;
                continue;
            }
            let start = i;
            let mut y_end = i;
            while y_end < len && bytes[y_end].is_ascii_digit() {
                y_end += 1;
            }
            let y_len = y_end - start;
            if (y_len == 4 || y_len == 2) && y_end < len {
                let sep = bytes[y_end];
                if sep == b'/' || sep == b'-' || sep == b'.' {
                    let m_start = y_end + 1;
                    let mut m_end = m_start;
                    while m_end < len && bytes[m_end].is_ascii_digit() {
                        m_end += 1;
                    }
                    let m_len = m_end - m_start;
                    if (m_len == 1 || m_len == 2) && m_end < len && bytes[m_end] == sep {
                        let d_start = m_end + 1;
                        let mut d_end = d_start;
                        while d_end < len && bytes[d_end].is_ascii_digit() {
                            d_end += 1;
                        }
                        let d_len = d_end - d_start;
                        let next_ok =
                            d_end == len || (!bytes[d_end].is_ascii_digit() && bytes[d_end] != b':');
                        if (d_len == 1 || d_len == 2) && next_ok {
                            if let (Ok(y_raw), Ok(m), Ok(d)) = (
                                norm[start..y_end].parse::<u32>(),
                                norm[m_start..m_end].parse::<u32>(),
                                norm[d_start..d_end].parse::<u32>(),
                            ) {
                                let year_opt = if y_len == 4 && (1380..=1425).contains(&y_raw) {
                                    Some(y_raw)
                                } else if y_len == 2 {
                                    if y_raw <= 20 {
                                        Some(1400 + y_raw)
                                    } else if y_raw >= 90 {
                                        Some(1300 + y_raw)
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                if let Some(year) = year_opt {
                                    if (1..=12).contains(&m) && (1..=31).contains(&d) {
                                        return Some(format!("{:04}/{:02}/{:02}", year, m, d));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            i = y_end;
        } else {
            i += 1;
        }
    }
    None
}

#[derive(Debug, Clone)]
struct AmountCandidate {
    value: f64,
    score: i32,
    sign_hint: i8,
    used_scale_word: bool,
    explicit_rial: bool,
    explicit_toman: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LabelKind {
    Ignore,
    Balance,
    Trace,
    AccountOrCard,
    PositiveAmount,
    Amount,
}

const LABEL_PATTERNS: &[(&str, LabelKind)] = &[
    ("مانده", LabelKind::Balance),
    ("موجودی", LabelKind::Balance),
    ("شماره پیگیری", LabelKind::Trace),
    ("کد پیگیری", LabelKind::Trace),
    ("پیگیری", LabelKind::Trace),
    ("شماره ارجاع", LabelKind::Trace),
    ("کد ارجاع", LabelKind::Trace),
    ("ارجاع", LabelKind::Trace),
    ("رهگیری", LabelKind::Trace),
    ("شماره سند", LabelKind::Trace),
    ("شماره حساب", LabelKind::AccountOrCard),
    ("حساب", LabelKind::AccountOrCard),
    ("شماره کارت", LabelKind::AccountOrCard),
    ("کارت", LabelKind::AccountOrCard),
    ("شبا", LabelKind::AccountOrCard),
    ("ترمینال", LabelKind::Ignore),
    ("پایانه", LabelKind::Ignore),
    ("پذیرنده", LabelKind::Ignore),
    ("شعبه", LabelKind::Ignore),
    ("تلفن", LabelKind::Ignore),
    ("موبایل", LabelKind::Ignore),
    ("شناسه قبض", LabelKind::Ignore),
    ("شناسه پرداخت", LabelKind::Ignore),
    ("شناسه", LabelKind::Ignore),
    ("صیاد", LabelKind::Ignore),
    ("کد ملی", LabelKind::Ignore),
    ("کد پستی", LabelKind::Ignore),
    ("مبلغ کل", LabelKind::PositiveAmount),
    ("جمع کل", LabelKind::PositiveAmount),
    ("قابل پرداخت", LabelKind::PositiveAmount),
    ("خالص پرداختی", LabelKind::PositiveAmount),
    ("مبلغ چک", LabelKind::PositiveAmount),
    ("مبلغ", LabelKind::PositiveAmount),
    ("برداشت", LabelKind::Amount),
    ("واریز", LabelKind::Amount),
    ("خرید اینترنتی", LabelKind::Amount),
    ("خرید", LabelKind::Amount),
    ("تراکنش کارتخوان", LabelKind::Amount),
    ("کارتخوان", LabelKind::Amount),
    ("پوز", LabelKind::Amount),
    ("تراکنش", LabelKind::Amount),
    ("پرداخت", LabelKind::Amount),
    ("بدهکار", LabelKind::Amount),
    ("بستانکار", LabelKind::Amount),
    ("کسر", LabelKind::Amount),
    ("انتقال", LabelKind::Amount),
    ("حواله", LabelKind::Amount),
    ("حقوق", LabelKind::Amount),
    ("اجاره", LabelKind::Amount),
    ("قسط", LabelKind::Amount),
    ("کارمزد", LabelKind::Amount),
    ("برگشت وجه", LabelKind::Amount),
    ("عودت", LabelKind::Amount),
];

fn label_ac() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        let pats: Vec<&str> = LABEL_PATTERNS.iter().map(|(k, _)| *k).collect();
        AhoCorasickBuilder::new()
            .match_kind(MatchKind::LeftmostLongest)
            .build(pats)
            .expect("valid label aho-corasick")
    })
}

fn classify_closest_label(before: &str) -> Option<LabelKind> {
    if before.trim().is_empty() {
        return None;
    }
    let window = if before.len() > 72 {
        let mut idx = before.len() - 72;
        while !before.is_char_boundary(idx) {
            idx += 1;
        }
        &before[idx..]
    } else {
        before
    };

    let mut best_end = 0usize;
    let mut best_kind: Option<LabelKind> = None;
    for m in label_ac().find_iter(window) {
        if m.end() >= best_end {
            best_end = m.end();
            best_kind = Some(LABEL_PATTERNS[m.pattern().as_usize()].1);
        }
    }
    best_kind
}

/// Sub-millisecond v5.0 deterministic parser operating on pre-normalized digits/text (`normalize_persian_digits`)!
pub fn fast_parse_normalized(norm: &str) -> Option<FastReceiptExtraction> {
    if norm.trim().is_empty() {
        return None;
    }

    let bank_name = bank_ac()
        .find(&norm)
        .map(|m| BANK_PATTERNS[m.pattern().as_usize()].1.to_string());

    let jalali_date = extract_jalali_date(&norm);

    let mut sayad_id: Option<String> = None;
    let mut card_last4: Option<String> = None;
    let mut trace_id: Option<String> = None;
    let mut balance_raw: Option<(f64, bool)> = None;
    let mut best_cand: Option<AmountCandidate> = None;

    let doc_has_toman = norm.contains("تومان") || norm.contains("تومن") || norm.contains("irt");
    let doc_has_rial = norm.contains("ریال") || norm.contains("irr");
    let doc_has_sayad = norm.contains("صیاد") || norm.contains("چک");

    for line in norm.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        let bytes = l.as_bytes();
        let len = bytes.len();
        let mut i = 0usize;

        while i < len {
            if !bytes[i].is_ascii_digit() {
                i += 1;
                continue;
            }
            let sign_hint: i8 = if i > 0 && bytes[i - 1] == b'+' {
                1
            } else if i > 0 && bytes[i - 1] == b'-' {
                if i >= 2 && bytes[i - 2].is_ascii_digit() {
                    0
                } else {
                    -1
                }
            } else {
                0
            };

            if i > 0 && bytes[i - 1] == b':' {
                while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b':') {
                    i += 1;
                }
                continue;
            }

            let start = i;
            let mut has_comma = false;
            let mut has_dot = false;
            let mut has_slash = false;
            let mut digit_count = 0usize;
            while i < len {
                let b = bytes[i];
                if b.is_ascii_digit() {
                    digit_count += 1;
                    i += 1;
                } else if b == b','
                    && i + 3 < len
                    && bytes[i + 1].is_ascii_digit()
                    && bytes[i + 2].is_ascii_digit()
                    && bytes[i + 3].is_ascii_digit()
                    && !has_dot
                    && !has_slash
                {
                    has_comma = true;
                    i += 1;
                } else if b == b'.'
                    && !has_dot
                    && !has_slash
                    && i + 1 < len
                    && bytes[i + 1].is_ascii_digit()
                {
                    if (i + 3 < len && bytes[i + 3] == b'.')
                        || (i + 2 < len && bytes[i + 2] == b'.')
                    {
                        break;
                    }
                    has_dot = true;
                    i += 1;
                } else if b == b'/'
                    && !has_dot
                    && !has_slash
                    && digit_count <= 3
                    && i + 1 < len
                    && bytes[i + 1].is_ascii_digit()
                {
                    let after_slash = &l[i + 1..];
                    let mut d2 = 0usize;
                    while d2 < after_slash.len() && after_slash.as_bytes()[d2].is_ascii_digit() {
                        d2 += 1;
                    }
                    if d2 < after_slash.len() && after_slash.as_bytes()[d2] == b'/' {
                        i += 1 + d2 + 1;
                        while i < len && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                        digit_count = 0;
                        break;
                    }
                    let post_slash = after_slash[d2..].trim_start();
                    if post_slash.starts_with("میلیون")
                        || post_slash.starts_with("ملیون")
                        || post_slash.starts_with("میلیارد")
                        || post_slash.starts_with("هزار")
                    {
                        has_slash = true;
                        i += 1;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }

            if i < len && bytes[i] == b':' {
                while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b':') {
                    i += 1;
                }
                continue;
            }
            if i < len && bytes[i] == b'-' && (digit_count == 4 || digit_count == 2) {
                let rest = &l[i + 1..];
                if rest.bytes().take(4).any(|b| b == b'-') {
                    while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'-') {
                        i += 1;
                    }
                    continue;
                }
            }
            if digit_count == 0 {
                continue;
            }

            let raw_tok = &l[start..i];
            let digits_only: String = raw_tok.chars().filter(|c| c.is_ascii_digit()).collect();

            if digits_only.len() == 16 && !has_comma && !has_dot {
                if doc_has_sayad {
                    sayad_id = Some(digits_only);
                } else {
                    card_last4 = Some(digits_only[12..16].to_string());
                }
                continue;
            }
            if digits_only.len() >= 18 {
                continue;
            }

            let before_slice = &l[..start];
            let label = classify_closest_label(before_slice);

            if label == Some(LabelKind::Trace) {
                if trace_id.is_none() && (4..=14).contains(&digits_only.len()) {
                    trace_id = Some(digits_only);
                }
                continue;
            }
            if label == Some(LabelKind::Ignore) || label == Some(LabelKind::AccountOrCard) {
                if label == Some(LabelKind::AccountOrCard)
                    && digits_only.len() == 4
                    && card_last4.is_none()
                {
                    card_last4 = Some(digits_only);
                }
                continue;
            }

            if raw_tok.starts_with('0') && digit_count >= 7 && !has_comma && !has_dot {
                continue;
            }
            if start > 0 && bytes[start - 1] == b'*' {
                if digits_only.len() == 4 && card_last4.is_none() {
                    card_last4 = Some(digits_only);
                }
                continue;
            }

            let clean_num = if has_slash {
                raw_tok.replace('/', ".")
            } else {
                raw_tok.replace(',', "")
            };
            let Ok(mut val) = clean_num.parse::<f64>() else {
                continue;
            };
            if val <= 0.0 || !val.is_finite() {
                continue;
            }

            let after_slice = l[i..].trim_start();
            let mut used_scale_word = false;
            let after_after_scale = if let Some(rest) = after_slice.strip_prefix("میلیارد") {
                val *= 1_000_000_000.0;
                used_scale_word = true;
                rest.trim_start()
            } else if let Some(rest) = after_slice.strip_prefix("میلیون") {
                val *= 1_000_000.0;
                used_scale_word = true;
                rest.trim_start()
            } else if let Some(rest) = after_slice.strip_prefix("ملیون") {
                val *= 1_000_000.0;
                used_scale_word = true;
                rest.trim_start()
            } else if let Some(rest) = after_slice.strip_prefix("هزار") {
                val *= 1_000.0;
                used_scale_word = true;
                rest.trim_start()
            } else {
                after_slice
            };

            let local_rial =
                after_after_scale.starts_with("ریال") || after_after_scale.starts_with("irr");
            let local_toman = after_after_scale.starts_with("تومان")
                || after_after_scale.starts_with("تومن")
                || after_after_scale.starts_with("irt");

            if label == Some(LabelKind::Balance) {
                balance_raw = Some((val, local_rial || (doc_has_rial && !local_toman)));
                continue;
            }

            if val < 100.0
                || (!used_scale_word && !local_toman && !local_rial && !has_comma && val < 1_000.0)
            {
                continue;
            }
            if val > 1e14 {
                continue;
            }

            let mut score = 10i32;
            match label {
                Some(LabelKind::PositiveAmount) => score += 140,
                Some(LabelKind::Amount) => score += 110,
                None | Some(LabelKind::Ignore) | Some(LabelKind::Trace) | Some(LabelKind::AccountOrCard) | Some(LabelKind::Balance) => {}
            }
            if sign_hint != 0 {
                score += 95;
            }
            if used_scale_word {
                score += 90;
            }
            if local_rial || local_toman {
                score += 85;
            }
            if has_comma {
                score += 45;
            }
            if digits_only.len() >= 11
                && !has_comma
                && !used_scale_word
                && !local_rial
                && !local_toman
            {
                score -= 80;
            }

            let cand = AmountCandidate {
                value: val,
                score,
                sign_hint,
                used_scale_word,
                explicit_rial: local_rial,
                explicit_toman: local_toman,
            };
            if best_cand.as_ref().map(|b| cand.score > b.score).unwrap_or(true) {
                best_cand = Some(cand);
            }
        }
    }

    let chosen = best_cand?;
    if chosen.value <= 0.0 {
        return None;
    }

    let is_rial = if chosen.explicit_toman {
        false
    } else if chosen.explicit_rial {
        true
    } else if chosen.used_scale_word {
        doc_has_rial && !doc_has_toman
    } else if doc_has_toman {
        false
    } else if doc_has_rial {
        true
    } else {
        bank_name.is_some() && chosen.value >= 100_000.0
    };

    let amount_toman = if is_rial {
        (chosen.value / 10.0).round()
    } else {
        chosen.value.round()
    };

    let balance_after_toman = balance_raw.map(|(bv, br)| {
        if br || (is_rial && !doc_has_toman) {
            (bv / 10.0).round()
        } else {
            bv.round()
        }
    });

    let is_refund = norm.contains("برگشت وجه")
        || norm.contains("عودت وجه")
        || norm.contains("عودت")
        || norm.contains("استرداد")
        || norm.contains("برگشت تراکنش")
        || norm.contains("اصلاحیه واریز")
        || norm.contains("لغو خرید")
        || norm.contains("برگشت از خرید");

    let is_employer_payroll = norm.contains("حقوق")
        && (norm.contains("کارمند")
            || norm.contains("پرسنل")
            || norm.contains("کارکنان")
            || norm.contains("پرداخت حقوق")
            || norm.contains("بابت حقوق")
            || norm.contains("لیست حقوق")
            || norm.contains("برداشت"))
        && !norm.contains("دریافت حقوق")
        && !norm.contains("واریز حقوق به حساب شما");

    let has_sales_income = norm.contains("فروش کالا")
        || norm.contains("فروش خدمات")
        || norm.contains("درآمد فروش")
        || norm.contains("بابت فروش")
        || norm.contains("تسویه فروش")
        || norm.contains("تسویه شاپرک")
        || norm.contains("تسویه پوز")
        || norm.contains("واریز پوز");

    let has_income_kw = is_refund
        || chosen.sign_hint > 0
        || norm.contains("واریز")
        || norm.contains("بستانکار")
        || norm.contains("دریافت وجه")
        || norm.contains("دریافتی")
        || norm.contains("درآمد")
        || norm.contains("سود سپرده")
        || norm.contains("یارانه")
        || has_sales_income
        || (norm.contains("حقوق") && !is_employer_payroll);

    let has_expense_kw = is_employer_payroll
        || chosen.sign_hint < 0
        || norm.contains("برداشت")
        || norm.contains("بدهکار")
        || norm.contains("خرید")
        || norm.contains("پرداخت")
        || norm.contains("کسر")
        || norm.contains("کارتخوان")
        || (norm.contains("پوز") && !has_sales_income)
        || norm.contains("قبض")
        || norm.contains("فروشگاه")
        || norm.contains("رستوران")
        || norm.contains("کافه")
        || norm.contains("اسنپ")
        || norm.contains("تپسی")
        || norm.contains("سوپرمارکت")
        || norm.contains("دیجی کالا")
        || norm.contains("اجاره")
        || norm.contains("قسط")
        || norm.contains("کارمزد")
        || norm.contains("انتقال به")
        || norm.contains("حواله به");

    let kind = if is_refund {
        "income"
    } else if is_employer_payroll {
        "expense"
    } else if chosen.sign_hint > 0 {
        "income"
    } else if chosen.sign_hint < 0 {
        "expense"
    } else if norm.contains("واریز") && !norm.contains("برداشت") {
        "income"
    } else if norm.contains("برداشت") && !norm.contains("واریز") {
        "expense"
    } else if has_income_kw && !has_expense_kw {
        "income"
    } else if norm.contains("کارت به کارت") && !has_income_kw && !has_expense_kw {
        "transfer"
    } else {
        "expense"
    };

    let (cat, gl) = if is_refund {
        ("عودت و برگشت وجه", "4300")
    } else if is_employer_payroll {
        ("حقوق و دستمزد", "6300")
    } else if kind == "income" {
        if norm.contains("حقوق") {
            ("حقوق و دستمزد", "4100")
        } else if norm.contains("سود سپرده") {
            ("سود بانکی", "4200")
        } else {
            ("فروش و درآمد", "4100")
        }
    } else if norm.contains("دیجی کالا")
        || norm.contains("دیجیکالا")
        || norm.contains("ترب")
        || norm.contains("باسلام")
    {
        ("خرید اینترنتی و تجهیزات", "6100")
    } else if norm.contains("اسنپ فود")
        || norm.contains("سوپرمارکت")
        || norm.contains("رستوران")
        || norm.contains("کافه")
        || norm.contains("غذا")
        || norm.contains("افق کوروش")
    {
        ("خوراک و کافه", "6100")
    } else if norm.contains("اسنپ") || norm.contains("تپسی") || norm.contains("بنزین") || norm.contains("ماکسیم") {
        ("حمل‌ونقل", "6100")
    } else if norm.contains("اجاره") || norm.contains("شارژ ساختمان") {
        ("اجاره و مسکن", "6100")
    } else if norm.contains("مالیات") || norm.contains("دارایی") {
        ("مالیات و عوارض", "2150")
    } else if norm.contains("تامین اجتماعی") || norm.contains("تأمین اجتماعی") {
        ("بیمه تأمین اجتماعی", "2120")
    } else if norm.contains("کارمزد") || norm.contains("قسط") {
        ("کارمزد و مالی", "6200")
    } else if norm.contains("قبض")
        || norm.contains("برق")
        || norm.contains("گاز")
        || norm.contains("همراه اول")
        || norm.contains("ایرانسل")
        || norm.contains("شاتل")
        || (norm.contains("اینترنت") && !norm.contains("خرید اینترنتی"))
    {
        ("قبوض و اینترنت", "6100")
    } else {
        ("هزینه جاری", "6100")
    };

    let title = if is_refund {
        format!(
            "برگشت وجه{}",
            bank_name.as_deref().map(|b| format!(" — {}", b)).unwrap_or_default()
        )
    } else if let Some(ref b) = bank_name {
        format!("{} — {}", if kind == "income" { "واریز" } else { "تراکنش" }, b)
    } else {
        format!("{} ({})", cat, if kind == "income" { "دریافت" } else { "پرداخت" })
    };

    let has_strong_anchor = bank_name.is_some()
        || chosen.explicit_rial
        || chosen.explicit_toman
        || chosen.used_scale_word
        || chosen.score >= 120;
    Some(FastReceiptExtraction {
        kind: kind.to_string(),
        amount_toman,
        raw_amount_was_rial: is_rial,
        title,
        bank_name,
        jalali_date,
        sayad_id,
        card_last4,
        trace_id,
        balance_after_toman,
        suggested_category: cat.to_string(),
        suggested_gl_code: gl.to_string(),
        confidence: if has_strong_anchor { 0.95 } else { 0.80 },
    })
}

/// Sub-millisecond v5.0 deterministic parser for Iranian bank SMS messages, POS receipts, and spoken Persian financial notes.
pub fn fast_parse_persian_financial_text(text: &str) -> Option<FastReceiptExtraction> {
    let norm = normalize_persian_digits(text);
    fast_parse_normalized(&norm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_iranian_bank_sms_fast_parser() {
        let sms = "بانک سامان\nبرداشت: ۴,۵۰۰,۰۰۰ ریال\nتاریخ: ۱۴۰۵/۰۹/۲۶\nمانده: ۱۸۵,۰۰۰,۰۰۰ ریال";
        let res = fast_parse_persian_financial_text(sms).unwrap();
        assert_eq!(res.kind, "expense");
        assert_eq!(res.amount_toman, 450_000.0);
        assert!(res.raw_amount_was_rial);
        assert_eq!(res.bank_name.as_deref(), Some("بانک سامان"));
        assert_eq!(res.jalali_date.as_deref(), Some("1405/09/26"));
        assert_eq!(res.balance_after_toman, Some(18_500_000.0));
    }

    #[test]
    fn test_all_8_adversarial_v4_traps_now_pass_100pct() {
        let r1 = fast_parse_persian_financial_text(
            "بانک ملی\nحساب: 0105482910002\nتراکنش کارتخوان: 1,850,000 ریال\nمانده: 42,000,000",
        )
        .unwrap();
        assert_eq!(r1.kind, "expense");
        assert_eq!(r1.amount_toman, 185_000.0);

        let r2 = fast_parse_persian_financial_text(
            "بانک ملت\nبرداشت: 12,500,000 ریال\nتاریخ: 05/06/14\nمانده: 245,000,000",
        )
        .unwrap();
        assert_eq!(r2.amount_toman, 1_250_000.0);
        assert_eq!(r2.jalali_date.as_deref(), Some("1405/06/14"));

        let r3 = fast_parse_persian_financial_text("۲.۵ میلیون تومن اجاره دفتر پرداخت شد").unwrap();
        assert_eq!(r3.kind, "expense");
        assert_eq!(r3.amount_toman, 2_500_000.0);

        let r4 = fast_parse_persian_financial_text("۳۵۰ هزار تومان اسنپ رفت و برگشت").unwrap();
        assert_eq!(r4.kind, "expense");
        assert_eq!(r4.amount_toman, 350_000.0);

        let r5 = fast_parse_persian_financial_text("حقوق کارمند بخش فروش ۱۲ میلیون تومان").unwrap();
        assert_eq!(r5.kind, "expense");
        assert_eq!(r5.amount_toman, 12_000_000.0);
        assert_eq!(r5.suggested_gl_code, "6300");

        let r6 = fast_parse_persian_financial_text("بانک سپه\nواریز: +45,000,000 ریال\nتاریخ 1405-06-18").unwrap();
        assert_eq!(r6.kind, "income");
        assert_eq!(r6.amount_toman, 4_500_000.0);
        assert_eq!(r6.jalali_date.as_deref(), Some("1405/06/18"));

        let r7 = fast_parse_persian_financial_text(
            "بانک تجارت\nشماره پیگیری: 849201\nخرید اینترنتی دیجی‌کالا: 3,200,000 ریال",
        )
        .unwrap();
        assert_eq!(r7.amount_toman, 320_000.0);
        assert_eq!(r7.trace_id.as_deref(), Some("849201"));
        assert_eq!(r7.suggested_category, "خرید اینترنتی و تجهیزات");

        let r8 = fast_parse_persian_financial_text(
            "بلوبانک\nبرگشت وجه خرید ناموفق دیجی‌کالا\nمبلغ: 8,400,000 ریال\n1405/06/20",
        )
        .unwrap();
        assert_eq!(r8.kind, "income");
        assert_eq!(r8.amount_toman, 840_000.0);
        assert_eq!(r8.jalali_date.as_deref(), Some("1405/06/20"));
    }
}
