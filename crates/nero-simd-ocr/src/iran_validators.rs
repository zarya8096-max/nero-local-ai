use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChecksumReport {
    pub kind: String,
    pub normalized: String,
    pub valid: bool,
    pub bank_name: Option<String>,
    pub detail_fa: String,
}

pub fn normalize_digits_ascii(s: &str) -> String {
    s.chars()
        .map(|c| match c {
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
            other => other,
        })
        .collect()
}

/// Exact Iranian 10-digit National Code (`کد ملی`) modulo-11 checksum validator.
pub fn validate_iranian_national_code(raw: &str) -> ChecksumReport {
    let digits: String = normalize_digits_ascii(raw)
        .chars()
        .filter(|c| c.is_ascii_digit())
        .collect();
    if digits.len() != 10 {
        return ChecksumReport {
            kind: "iran_national_code".into(),
            normalized: digits,
            valid: false,
            bank_name: None,
            detail_fa: "کد ملی ایران باید دقیقاً ۱۰ رقم باشد.".into(),
        };
    }
    let first = digits.as_bytes()[0];
    if digits.as_bytes().iter().all(|&b| b == first) {
        return ChecksumReport {
            kind: "iran_national_code".into(),
            normalized: digits,
            valid: false,
            bank_name: None,
            detail_fa: "کد ملی با ارقام تکراری (مثل 1111111111) نامعتبر است.".into(),
        };
    }
    let nums: Vec<u32> = digits.bytes().map(|b| (b - b'0') as u32).collect();
    let sum: u32 = (0..9).map(|i| nums[i] * (10 - i as u32)).sum();
    let rem = sum % 11;
    let expected = if rem < 2 { rem } else { 11 - rem };
    let valid = nums[9] == expected;
    ChecksumReport {
        kind: "iran_national_code".into(),
        normalized: digits,
        valid,
        bank_name: None,
        detail_fa: if valid {
            "کد ملی معتبر است (رقم کنترل modulo-11 تأیید شد).".into()
        } else {
            format!("کد ملی نامعتبر است! رقم کنترل دهم باید {} باشد نه {}.", expected, nums[9])
        },
    }
}

/// Exact Iranian 11-digit Legal Entity National ID (`شناسه ملی شرکت‌ها`) validator.
pub fn validate_iranian_legal_id(raw: &str) -> ChecksumReport {
    let digits: String = normalize_digits_ascii(raw)
        .chars()
        .filter(|c| c.is_ascii_digit())
        .collect();
    if digits.len() != 11 {
        return ChecksumReport {
            kind: "iran_legal_national_id".into(),
            normalized: digits,
            valid: false,
            bank_name: None,
            detail_fa: "شناسه ملی اشخاص حقوقی ایران باید دقیقاً ۱۱ رقم باشد.".into(),
        };
    }
    let nums: Vec<u32> = digits.bytes().map(|b| (b - b'0') as u32).collect();
    let d10_plus_2 = nums[9] + 2;
    let weights = [29u32, 27, 23, 19, 17, 29, 27, 23, 19, 17];
    let sum: u32 = (0..10).map(|i| (nums[i] + d10_plus_2) * weights[i]).sum();
    let mut rem = sum % 11;
    if rem == 10 {
        rem = 0;
    }
    let valid = nums[10] == rem;
    ChecksumReport {
        kind: "iran_legal_national_id".into(),
        normalized: digits,
        valid,
        bank_name: None,
        detail_fa: if valid {
            "شناسه ملی حقوقی معتبر است.".into()
        } else {
            format!("شناسه ملی حقوقی نامعتبر است (رقم کنترل مورد انتظار: {}).", rem)
        },
    }
}

fn bank_name_from_sheba_code(code3: &str) -> Option<&'static str> {
    match code3 {
        "010" => Some("بانک مرکزی"),
        "011" => Some("بانک صنعت و معدن"),
        "012" => Some("بانک ملت"),
        "013" => Some("بانک رفاه کارگران"),
        "014" => Some("بانک مسکن"),
        "015" => Some("بانک سپه"),
        "016" => Some("بانک کشاورزی"),
        "017" => Some("بانک ملی ایران"),
        "018" => Some("بانک تجارت"),
        "019" => Some("بانک صادرات ایران"),
        "020" => Some("بانک توسعه صادرات"),
        "021" => Some("پست بانک ایران"),
        "022" => Some("بانک توسعه تعاون"),
        "051" => Some("مؤسسه اعتباری توسعه"),
        "053" => Some("بانک کارآفرین"),
        "054" => Some("بانک پارسیان"),
        "055" => Some("بانک اقتصاد نوین"),
        "056" => Some("بانک سامان / بلوبانک"),
        "057" => Some("بانک پاسارگاد"),
        "058" => Some("بانک سرمایه"),
        "059" => Some("بانک سینا"),
        "060" => Some("بانک قرض‌الحسنه مهر ایران"),
        "061" => Some("بانک شهر"),
        "062" => Some("بانک آینده"),
        "064" => Some("بانک گردشگری"),
        "066" => Some("بانک دی"),
        "069" => Some("بانک ایران‌زمین"),
        "070" => Some("بانک قرض‌الحسنه رسالت"),
        "075" => Some("مؤسسه اعتباری ملل"),
        "078" => Some("بانک خاورمیانه"),
        _ => None,
    }
}

/// Exact Iranian 26-char Sheba (`IR` + 24 digits) ISO-7064 MOD-97 validator + Bank resolver!
pub fn validate_iranian_sheba(raw: &str) -> ChecksumReport {
    let cleaned: String = normalize_digits_ascii(raw)
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_uppercase())
        .collect();
    let sheba = if cleaned.len() == 24 && cleaned.chars().all(|c| c.is_ascii_digit()) {
        format!("IR{}", cleaned)
    } else {
        cleaned
    };

    if sheba.len() != 26 || !sheba.starts_with("IR") || !sheba[2..].chars().all(|c| c.is_ascii_digit()) {
        return ChecksumReport {
            kind: "iran_sheba".into(),
            normalized: sheba,
            valid: false,
            bank_name: None,
            detail_fa: "شماره شبا ایران باید با IR شروع شده و دقیقاً ۲۶ کاراکتر (IR + ۲۴ رقم) باشد.".into(),
        };
    }

    let rearranged = format!("{}1827{}", &sheba[4..], &sheba[2..4]);
    let mut rem: u32 = 0;
    for b in rearranged.bytes() {
        rem = (rem * 10 + (b - b'0') as u32) % 97;
    }
    let valid = rem == 1;
    let bank = bank_name_from_sheba_code(&sheba[4..7]).map(String::from);
    ChecksumReport {
        kind: "iran_sheba".into(),
        normalized: sheba,
        valid,
        bank_name: bank.clone(),
        detail_fa: if valid {
            format!(
                "شماره شبا کاملاً معتبر است (ISO-7064 MOD-97 = 1){}.",
                bank.map(|b| format!(" — {}", b)).unwrap_or_default()
            )
        } else {
            format!("شماره شبا نامعتبر است! باقیمانده کنترل MOD-97 برابر {} شد (باید ۱ باشد).", rem)
        },
    }
}

fn bank_name_from_card_bin(bin6: &str) -> Option<&'static str> {
    match bin6 {
        "610433" | "991975" => Some("بانک ملت"),
        "603799" => Some("بانک ملی ایران"),
        "621986" => Some("بانک سامان / بلوبانک"),
        "502229" | "639347" => Some("بانک پاسارگاد"),
        "622106" | "639194" | "627884" => Some("بانک پارسیان"),
        "603769" => Some("بانک صادرات ایران"),
        "627353" | "585983" => Some("بانک تجارت"),
        "589210" => Some("بانک سپه"),
        "603770" | "639217" => Some("بانک کشاورزی"),
        "589463" => Some("بانک رفاه کارگران"),
        "628023" => Some("بانک مسکن"),
        "504706" | "502806" => Some("بانک شهر"),
        "636214" => Some("بانک آینده"),
        "504172" => Some("بانک قرض‌الحسنه رسالت"),
        "606373" => Some("بانک قرض‌الحسنه مهر ایران"),
        "639346" => Some("بانک سینا"),
        "627412" => Some("بانک اقتصاد نوین"),
        "627488" | "502910" => Some("بانک کارآفرین"),
        "505416" => Some("بانک گردشگری"),
        "502938" => Some("بانک دی"),
        _ => None,
    }
}

/// Exact 16-digit Iranian Bank Card Luhn Checksum + BIN Bank Resolver!
pub fn validate_iranian_card(raw: &str) -> ChecksumReport {
    let digits: String = normalize_digits_ascii(raw)
        .chars()
        .filter(|c| c.is_ascii_digit())
        .collect();
    if digits.len() != 16 {
        return ChecksumReport {
            kind: "iran_bank_card".into(),
            normalized: digits,
            valid: false,
            bank_name: None,
            detail_fa: "شماره کارت بانکی ایران باید دقیقاً ۱۶ رقم باشد.".into(),
        };
    }
    let mut sum = 0u32;
    for (idx, b) in digits.bytes().enumerate() {
        let mut d = (b - b'0') as u32;
        if idx % 2 == 0 {
            d *= 2;
            if d > 9 {
                d -= 9;
            }
        }
        sum += d;
    }
    let valid = sum % 10 == 0;
    let bank = bank_name_from_card_bin(&digits[0..6]).map(String::from);
    ChecksumReport {
        kind: "iran_bank_card".into(),
        normalized: digits,
        valid,
        bank_name: bank.clone(),
        detail_fa: if valid {
            format!(
                "شماره کارت معتبر است (Luhn تأیید شد){}.",
                bank.map(|b| format!(" — {}", b)).unwrap_or_default()
            )
        } else {
            "شماره کارت نامعتبر است! رقم کنترل Luhn همخوانی ندارد (احتمال خطای OCR در خواندن ارقام کارت).".into()
        },
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InvoiceLineItem {
    pub title: String,
    pub qty: f64,
    pub unit_price: f64,
    #[serde(default)]
    pub discount: f64,
    pub line_total: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InvoiceMathVerification {
    pub valid: bool,
    pub computed_subtotal: f64,
    pub computed_vat: f64,
    pub computed_grand_total: f64,
    pub discrepancies: Vec<String>,
}

/// Cross-checks multi-line formal invoice OCR output (line sums, discounts, 10% VAT, grand total)
/// so OCR digit misreads (e.g., ۵ vs ۰) are caught deterministically!
pub fn verify_invoice_ocr_math(
    items: &[InvoiceLineItem],
    reported_subtotal: Option<f64>,
    reported_vat: Option<f64>,
    vat_rate_pct: f64,
    reported_grand_total: Option<f64>,
) -> InvoiceMathVerification {
    let mut discrepancies = Vec::new();
    let mut computed_sub = 0.0f64;

    for (idx, it) in items.iter().enumerate() {
        let expected_line = (it.qty * it.unit_price - it.discount).round();
        computed_sub += expected_line;
        if let Some(rep) = it.line_total {
            if (rep - expected_line).abs() > 2.0 {
                discrepancies.push(format!(
                    "ردیف {} («{}»): حاصل ({} × {} - {}) برابر {:.0} است اما در OCR عدد {:.0} خوانده شده!",
                    idx + 1, it.title, it.qty, it.unit_price, it.discount, expected_line, rep
                ));
            }
        }
    }

    if let Some(rep_sub) = reported_subtotal {
        if !items.is_empty() && (rep_sub - computed_sub).abs() > 5.0 {
            discrepancies.push(format!(
                "جمع کل ردیف‌ها ({:.0}) با جمع جزء خوانده‌شده ({:.0}) اختلاف {:.0} دارد.",
                computed_sub, rep_sub, (rep_sub - computed_sub).abs()
            ));
        } else if items.is_empty() {
            computed_sub = rep_sub;
        }
    }

    let computed_vat = (computed_sub * (vat_rate_pct / 100.0)).round();
    if let Some(rep_vat) = reported_vat {
        if (rep_vat - computed_vat).abs() > 5.0 {
            discrepancies.push(format!(
                "مالیات ارزش افزوده {:.0}٪ باید {:.0} باشد اما {:.0} خوانده شده است.",
                vat_rate_pct, computed_vat, rep_vat
            ));
        }
    }

    let computed_grand = (computed_sub + reported_vat.unwrap_or(computed_vat)).round();
    if let Some(rep_grand) = reported_grand_total {
        if (rep_grand - computed_grand).abs() > 5.0 {
            discrepancies.push(format!(
                "جمع کل نهایی فاکتور باید {:.0} باشد اما {:.0} خوانده شده است (احتمال خطای OCR در یک رقم).",
                computed_grand, rep_grand
            ));
        }
    }

    InvoiceMathVerification {
        valid: discrepancies.is_empty(),
        computed_subtotal: computed_sub,
        computed_vat,
        computed_grand_total: computed_grand,
        discrepancies,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_iranian_checksums_national_code_sheba_card_and_invoice() {
        assert!(validate_iranian_national_code("0499370899").valid);
        assert!(validate_iranian_national_code("۰۴۹۹۳۷۰۸۹۹").valid);
        assert!(!validate_iranian_national_code("0499370898").valid);
        assert!(!validate_iranian_national_code("1111111111").valid);

        let body = "0120000000001234567890";
        let rearranged = format!("{}182700", body);
        let mut rem = 0u32;
        for b in rearranged.bytes() {
            rem = (rem * 10 + (b - b'0') as u32) % 97;
        }
        let check = 98 - rem;
        let valid_sheba = format!("IR{:02}{}", check, body);
        let rep = validate_iranian_sheba(&valid_sheba);
        assert!(rep.valid, "{:?}", rep);
        assert_eq!(rep.bank_name.as_deref(), Some("بانک ملت"));
        assert!(!validate_iranian_sheba("IR000120000000001234567890").valid);

        // Legal ID valid test (calculate check digit for 10-digit prefix)
        let prefix = "1010000000";
        let ns: Vec<u32> = prefix.bytes().map(|b| (b - b'0') as u32).collect();
        let d10_2 = ns[9] + 2;
        let w = [29u32, 27, 23, 19, 17, 29, 27, 23, 19, 17];
        let mut r = (0..10).map(|i| (ns[i] + d10_2) * w[i]).sum::<u32>() % 11;
        if r == 10 { r = 0; }
        let legal = format!("{}{}", prefix, r);
        assert!(validate_iranian_legal_id(&legal).valid);

        let items = vec![
            InvoiceLineItem { title: "کالا الف".into(), qty: 3.0, unit_price: 1_000_000.0, discount: 0.0, line_total: Some(3_000_000.0) },
            InvoiceLineItem { title: "کالا ب".into(), qty: 2.0, unit_price: 2_500_000.0, discount: 0.0, line_total: Some(5_000_000.0) },
        ];
        assert!(verify_invoice_ocr_math(&items, Some(8_000_000.0), Some(800_000.0), 10.0, Some(8_800_000.0)).valid);
        let bad = verify_invoice_ocr_math(&items, Some(8_000_000.0), Some(800_000.0), 10.0, Some(8_300_000.0));
        assert!(!bad.valid);
    }
}
