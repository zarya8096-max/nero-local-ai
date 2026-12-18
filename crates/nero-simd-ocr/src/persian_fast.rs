use serde::{Deserialize, Serialize};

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
    pub suggested_category: String,
    pub suggested_gl_code: String,
    pub confidence: f32,
}

/// Ultra-fast UTF-8 Persian ('۰'-'۹') & Arabic ('٠'-'٩') digit normalizer + separator cleanup.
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
            'ي' => out.push('ی'),
            'ك' => out.push('ک'),
            _ => out.push(ch),
        }
    }
    out
}

/// Sub-millisecond deterministic parser for Iranian bank SMS messages, POS receipts, and Persian financial notes.
/// Runs BEFORE invoking the Vision/LLM runtime to provide instant zero-latency hints or direct extraction.
pub fn fast_parse_persian_financial_text(text: &str) -> Option<FastReceiptExtraction> {
    let norm = normalize_persian_digits(text);
    let lower = norm.to_lowercase();

    // Detect direction (income vs expense vs transfer)
    let is_income = lower.contains("واریز")
        || lower.contains("بستانکار")
        || lower.contains("دریافت")
        || lower.contains("حقوق")
        || lower.contains("فروش")
        || lower.contains("+")
        && !lower.contains("برداشت")
        && !lower.contains("خرید");
    let is_expense = lower.contains("برداشت")
        || lower.contains("بدهکار")
        || lower.contains("خرید")
        || lower.contains("پرداخت")
        || lower.contains("انتقال به")
        || lower.contains("قبض")
        || lower.contains("فروشگاه")
        || lower.contains("رستوران")
        || lower.contains("اسنپ")
        || lower.contains("سوپرمارکت");
    let kind = if is_income && !is_expense {
        "income"
    } else if lower.contains("کارت به کارت") && !is_income && !is_expense {
        "transfer"
    } else {
        "expense"
    };

    // Detect currency unit (Rial vs Toman)
    let explicit_toman = lower.contains("تومان") || lower.contains("تومن");
    let explicit_rial = lower.contains("ریال") || lower.contains("irr") || lower.contains("مبلغ:");

    // Detect Iranian banks
    let bank_name = [
        ("بلوبانک", "بلوبانک"),
        ("سامان", "بانک سامان"),
        ("ملت", "بانک ملت"),
        ("ملی", "بانک ملی"),
        ("پاسارگاد", "بانک پاسارگاد"),
        ("تجارت", "بانک تجارت"),
        ("صادرات", "بانک صادرات"),
        ("سپه", "بانک سپه"),
        ("کشاورزی", "بانک کشاورزی"),
        ("شهر", "بانک شهر"),
        ("آینده", "بانک آینده"),
        ("رفاه", "بانک رفاه"),
        ("پارسیان", "بانک پارسیان"),
        ("اقتصاد نوین", "بانک اقتصاد نوین"),
        ("دی", "بانک دی"),
    ]
    .iter()
    .find(|(k, _)| norm.contains(k))
    .map(|(_, v)| (*v).to_string());

    // Extract largest plausible monetary number (excluding 16-digit card/Sayad numbers and dates!)
    let mut best_amt = 0.0f64;
    let mut sayad_id: Option<String> = None;
    let mut jalali_date: Option<String> = None;
    let mut card_last4: Option<String> = None;

    for token in norm.split(|c: char| c.is_whitespace() || c == ':' || c == '\n' || c == '|' || c == '(' || c == ')') {
        let t = token.trim_matches(|c: char| c == ',' || c == '.' || c == '-' || c == '+');
        if t.is_empty() {
            continue;
        }
        // Jalali date like 1405/09/26 or 1404/12/05
        if (t.starts_with("140") || t.starts_with("139")) && t.contains('/') && t.len() >= 8 && t.len() <= 10 {
            jalali_date = Some(t.to_string());
            continue;
        }
        let digits_only: String = t.chars().filter(|c| c.is_ascii_digit()).collect();
        if digits_only.len() == 16 {
            if lower.contains("صیاد") || lower.contains("چک") {
                sayad_id = Some(digits_only);
            } else {
                card_last4 = Some(digits_only[12..16].to_string());
            }
            continue;
        }
        if digits_only.len() >= 4 && digits_only.len() <= 13 && !t.contains('/') {
            // Skip balance token if preceded by مانده in same line; pick main transaction amount
            if let Ok(val) = digits_only.parse::<f64>() {
                // Prioritize the first substantial transaction amount before "مانده"
                if best_amt == 0.0 && val >= 1_000.0 {
                    best_amt = val;
                }
            }
        }
    }

    // Look specifically for "مبلغ" / "برداشت" / "واریز" lines to avoid picking "مانده" (account balance)!
    for line in norm.lines() {
        let l = line.trim();
        if l.contains("مانده") && !l.contains("برداشت") && !l.contains("واریز") && !l.contains("مبلغ") {
            continue;
        }
        if l.contains("مبلغ") || l.contains("برداشت") || l.contains("واریز") || l.contains("جمع کل") || l.contains("قابل پرداخت") {
            for tok in l.split(|c: char| c.is_whitespace() || c == ':' || c == '-' || c == '+') {
                let d: String = tok.chars().filter(|c| c.is_ascii_digit()).collect();
                if d.len() >= 4 && d.len() <= 13 {
                    if let Ok(v) = d.parse::<f64>() {
                        if v >= 1_000.0 {
                            best_amt = v;
                            break;
                        }
                    }
                }
            }
            if best_amt > 0.0 {
                break;
            }
        }
    }

    if best_amt <= 0.0 {
        return None;
    }

    // Standard Iranian Bank SMS rule: bank SMS messages without explicit "تومان" report in Rials!
    let is_rial = explicit_rial && !explicit_toman || (bank_name.is_some() && !explicit_toman && best_amt >= 100_000.0);
    let amount_toman = if is_rial { (best_amt / 10.0).round() } else { best_amt.round() };

    let (cat, gl) = if kind == "income" {
        if lower.contains("حقوق") {
            ("حقوق و دستمزد", "4100")
        } else {
            ("فروش / درآمد", "4100")
        }
    } else if lower.contains("اسنپ") || lower.contains("تپسی") || lower.contains("بنزین") {
        ("حمل‌ونقل", "6100")
    } else if lower.contains("سوپرمارکت") || lower.contains("رستوران") || lower.contains("کافه") || lower.contains("غذا") {
        ("خوراک و کافه", "6100")
    } else if lower.contains("قبض") || lower.contains("برق") || lower.contains("گاز") || lower.contains("اینترنت") || lower.contains("همراه اول") || lower.contains("ایرانسل") {
        ("قبوض و اینترنت", "6100")
    } else if lower.contains("اجاره") {
        ("اجاره و مسکن", "6100")
    } else if lower.contains("مالیات") || lower.contains("کارمزد") || lower.contains("بیمه") {
        ("مالیات و بیمه", "6200")
    } else {
        ("هزینه جاری", "6100")
    };

    let title = if let Some(ref b) = bank_name {
        format!("{} — {}", if kind == "income" { "واریز" } else { "تراکنش" }, b)
    } else {
        format!("{} ({})", cat, if kind == "income" { "دریافت" } else { "پرداخت" })
    };

    let has_bank = bank_name.is_some();
    Some(FastReceiptExtraction {
        kind: kind.to_string(),
        amount_toman,
        raw_amount_was_rial: is_rial,
        title,
        bank_name,
        jalali_date,
        sayad_id,
        card_last4,
        suggested_category: cat.to_string(),
        suggested_gl_code: gl.to_string(),
        confidence: if has_bank || explicit_toman || explicit_rial { 0.92 } else { 0.74 },
    })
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
    }
}
