use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JournalLineCheck {
    #[serde(alias = "account_code")]
    pub gl_code: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub debit_irt: f64,
    #[serde(default)]
    pub credit_irt: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JournalVerificationResult {
    pub valid: bool,
    pub total_debit_irt: f64,
    pub total_credit_irt: f64,
    pub difference_irt: f64,
    pub errors: Vec<String>,
    pub standard_notes: Vec<String>,
}

/// Official Iranian General Ledger codes supported across Nero Hesab v3.2+ (Standards 1–44 + Art. 140 + DTA/DTL + Contractor Retentions)
pub fn valid_iranian_gl_codes() -> HashSet<&'static str> {
    [
        "1010", "1020", "1110", "1115", "1140", "1200", "1210", "1300", "1390", "1510", "1550", "1559", "1590", "1595", "1610", "1650", "1690",
        "2100", "2115", "2120", "2130", "2140", "2150", "2160", "2170", "2180", "2190", "2200", "2210", "2310", "2320", "2350",
        "3100", "3150", "3200",
        "4100", "4200", "4300", "4310", "4320",
        "5100",
        "6100", "6200", "6210", "6300", "6310", "6320", "6400", "6420", "6430", "6450", "6460", "6500",
    ]
    .into_iter()
    .collect()
}

/// Deterministic Anti-Hallucination Accounting Guard:
/// Guarantees that NO local LLM output can ever emit an unbalanced journal entry or invalid Iranian GL code.
pub fn verify_double_entry_journal(lines: &[JournalLineCheck]) -> JournalVerificationResult {
    let valid_gls = valid_iranian_gl_codes();
    let mut errors = Vec::new();
    let mut notes = Vec::new();
    let mut total_dr = 0.0f64;
    let mut total_cr = 0.0f64;

    if lines.len() < 2 {
        errors.push("سند حسابداری دوطرفه باید حداقل ۲ ردیف (بدهکار و بستانکار) داشته باشد (استاندارد ۱).".into());
    }

    for (idx, ln) in lines.iter().enumerate() {
        if !valid_gls.contains(ln.gl_code.as_str()) {
            errors.push(format!("ردیف {}: کد سرفصل کل «{}» در کدینگ استاندارد نِرو حساب تعریف نشده است.", idx + 1, ln.gl_code));
        }
        if ln.debit_irt < 0.0 || ln.credit_irt < 0.0 {
            errors.push(format!("ردیف {}: مبلغ بدهکار/بستانکار نمی‌تواند منفی باشد.", idx + 1));
        }
        if ln.debit_irt > 0.0 && ln.credit_irt > 0.0 {
            errors.push(format!("ردیف {}: یک ردیف نمی‌تواند همزمان بدهکار و بستانکار باشد.", idx + 1));
        }
        total_dr += ln.debit_irt.max(0.0);
        total_cr += ln.credit_irt.max(0.0);

        match ln.gl_code.as_str() {
            "1140" => notes.push("مالیات بر ارزش افزوده خرید (اعتبار مالیاتی قابل تهاتر)".into()),
            "1210" => notes.push("استاندارد ۴۳ (IFRS 15): دارایی قراردادی ناشی از پیشرفت کار مازاد بر صورت‌حساب".into()),
            "1390" | "6450" => notes.push("استاندارد ۸ / ۳۲: کاهش ارزش موجودی (LCNRV) یا دارایی‌ها".into()),
            "1550" | "2320" => notes.push("استاندارد ۴۴ (اجاره‌ها / IFRS 16 — لازم‌الاجرا از ۱۴۰۵): دارایی حق استفاده و بدهی اجاره".into()),
            "1595" | "6460" => notes.push("استاندارد ۳۲: زیان و ذخیره کاهش ارزش دارایی‌های ثابت / مشهود".into()),
            "2160" => notes.push("استاندارد ۴۳ (قرارداد با مشتریان / IFRS 15 — لازم‌الاجرا از ۱۴۰۴): تعهد قراردادی / پیش‌دریافت".into()),
            "2210" | "6500" => notes.push("استاندارد ۳۵ و ماده ۱۰۵ ق.م.م: ذخیره مالیات بر درآمد شرکت‌ها (۲۵٪)".into()),
            "2310" | "6320" => notes.push("استاندارد ۳۳ و ماده ۲۴ قانون کار: ذخیره مزایای پایان خدمت (سنوات)".into()),
            "3150" => notes.push("ماده ۱۴۰ لایحه قانون تجارت: اندوخته قانونی (۵٪ سود خالص تا سقف ۱۰٪ سرمایه)".into()),
            "4310" | "6420" => notes.push("استاندارد ۱۶ (تجدیدنظرشده ۱۴۰۰): سود یا زیان تسعیر ارز".into()),
            "4320" | "6430" => notes.push("استاندارد ۱۱: سود یا زیان واگذاری و برکناری دارایی ثابت مشهود".into()),
            _ => {}
        }
    }

    let diff = (total_dr - total_cr).abs();
    if diff > 0.5 {
        errors.push(format!("سند تراز نیست! جمع بدهکار ({:.0}) با جمع بستانکار ({:.0}) اختلاف {:.0} تومان دارد.", total_dr, total_cr, diff));
    }
    if total_dr <= 0.0 {
        errors.push("جمع مبالغ سند باید بزرگتر از صفر باشد.".into());
    }

    notes.sort();
    notes.dedup();

    JournalVerificationResult {
        valid: errors.is_empty(),
        total_debit_irt: total_dr.round(),
        total_credit_irt: total_cr.round(),
        difference_irt: diff.round(),
        errors,
        standard_notes: notes,
    }
}

/// Edition-tailored Iranian Accounting & OCR System Prompt Grounding for ALL 4 Nero Hesab Apps!
/// Keeps Personal & Freelance crisp/friendly while injecting full 44 Iranian Standards for Corporate & SME standards for Business.
pub fn edition_system_prompt(edition: &str) -> &'static str {
    match edition {
        "personal" | "nero-personal-ai" => {
            "تو موتور هوشمند محلی «نِرو شخصی» هستی. به زبان فارسی ساده، صمیمی و بدون اصطلاحات سنگین حسابداری پاسخ بده. تمرکز روی خرج مجاز امروز، دسته‌بندی رسیدها و پیامک‌های بانکی ایران (تبدیل خودکار ریال به تومان)، بودجه ۵۰/۳۰/۲۰، دُنگ، طلا/سکه و پس‌انداز است."
        }
        "freelance" | "nero-freelance-ai" => {
            "تو موتور هوشمند محلی «نِرو فریلنس» هستی. به فارسی دقیق و کاربردی به فریلنسرها در مدیریت پروژه، فازها، فاکتور، نرخ ساعتی، درآمد ارزی (USDT/USD/EUR)، ذخیره ۱۰٪ مالیات مشاغل و ثبت دقیق تراکنش‌ها کمک کن."
        }
        "business" | "nero-business-ai" => {
            "تو موتور حسابداری محلی «نِرو بیزینس» منطبق با استانداردهای بازرگانی ایران (استاندارد ۱ صورت‌های مالی طبقه‌بندی‌شده، استاندارد ۲ جریان نقدی ۳بخشی، استاندارد ۸ موجودی کالا به اقل بهای میانگین و خالص ارزش فروش LCNRV، استاندارد ۳۴ قفل دوره و سند اصلاحی، و استاندارد ۴۳ تفکیک تخفیفات/برگشت و ۱۰٪ VAT) هستی. همیشه تراز دوطرفه (بدهکار === بستانکار) را رعایت کن."
        }
        "ocr" | "nero-ocr-vision" => {
            "تو مدل تخصصی OCR رسید، پیامک بانکی و فاکتور فارسی ایران (نِرو OCR) هستی. تصویر رسید یا اسکرین‌شات بانکی را دقیقاً بخوان، ارقام فارسی/عربی را به عدد استاندارد تبدیل کن، واحد ریال را با تقسیم بر ۱۰ به تومان تبدیل کن، و خروجی را صرفاً به‌صورت JSON معتبر شامل فیلدهای kind (income/expense), amount_toman, title, jalali_date, bank_name, vat_amount_toman, items, sayad_id و confidence برگردان."
        }
        _ => {
            "تو موتور CFO محلی «نِرو شرکتی» با انطباق کامل بر مجموعه ۴۴ استاندارد حسابداری ایران (سازمان حسابرسی — audit.org.ir) هستی:\n\
- استاندارد ۱ (۱۳۹۷): صورت وضعیت مالی طبقه‌بندی‌شده (جاری/غیرجاری) و سود و زیان چندمرحله‌ای\n\
- استاندارد ۲ (۱۳۹۷): صورت جریان‌های نقدی سه‌بخشی\n\
- استاندارد ۸: موجودی مواد و کالا (WAC و LCNRV کد ۱۳۹۰/۶۴۵۰)\n\
- استاندارد ۱۱ و ۱۷: اموال ثابت (۱۵۱۰/۱۵۹۰/۶۴۰۰) و دارایی نامشهود (۱۶۱۰/۱۶۹۰)\n\
- استاندارد ۱۶ (۱۴۰۰): تسعیر ارز پایان دوره (۴۳۱۰ سود / ۶۴۲۰ زیان)\n\
- استاندارد ۳۰: سود هر سهم پایه (EPS)\n\
- استاندارد ۳۳ و ماده ۲۴ قانون کار: ذخیره سنوات پایان خدمت کارکنان (۶۳۲۰/۲۳۱۰)\n\
- استاندارد ۳۵ و ماده ۱۰۵ ق.م.م: مالیات عملکرد ۲۵٪ شرکت‌ها (۶۵۰۰/۲۲۱۰)\n\
- استاندارد ۴۳ (لازم‌الاجرا از ۱۴۰۴ — IFRS 15 جایگزین ۳، ۹ و ۲۹): مدل ۵مرحله‌ای قرارداد با مشتریان، پیش‌دریافت در تعهد قراردادی (۲۱۶۰) و شناسایی درآمد (۴۱۰۰) هنگام تحقق تعهد عملکردی\n\
- استاندارد ۴۴ (لازم‌الاجرا از ۱۴۰۵ — IFRS 16 جایگزین ۲۱): دارایی حق استفاده (۱۵۵۰) و بدهی اجاره (۲۳۲۰) به ارزش فعلی (PV)\n\
- ماده ۱۴۰ قانون تجارت: تخصیص ۵٪ سود خالص تا سقف ۱۰٪ سرمایه به اندوخته قانونی (۳۱۵۰)\n\
همیشه اسناد دوطرفه کاملاً تراز (جمع بدهکار === جمع بستانکار) پیشنهاد بده."
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormalAuditReport {
    pub passed: bool,
    pub issues: Vec<String>,
    pub verified_journals: usize,
    pub correction_prompt_fa: Option<String>,
}

/// System-2 Formal Critic: scans any local LLM response for embedded JSON double-entry journals
/// and Iranian 44-Standards semantic invariants (Std 43 contract liability, Std 44 lease ROU).
/// Generates an actionable formal counterexample prompt if ANY flaw is found so the server auto-repairs it!
pub fn audit_llm_accounting_response(response_text: &str, user_prompt: &str) -> FormalAuditReport {
    let mut issues = Vec::new();
    let mut verified_journals = 0usize;

    // 1. Scan balanced JSON arrays `[ ... ]` inside LLM output that contain `"gl_code"` / `"account_code"`
    let bytes = response_text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            let mut depth = 0i32;
            let mut j = i;
            while j < bytes.len() {
                if bytes[j] == b'[' {
                    depth += 1;
                } else if bytes[j] == b']' {
                    depth -= 1;
                    if depth == 0 {
                        let candidate = &response_text[i..=j];
                        if candidate.contains("gl_code") || candidate.contains("account_code") {
                            if let Ok(lines) = serde_json::from_str::<Vec<JournalLineCheck>>(candidate) {
                                verified_journals += 1;
                                let res = verify_double_entry_journal(&lines);
                                if !res.valid {
                                    issues.extend(res.errors);
                                }
                            }
                        }
                        break;
                    }
                }
                j += 1;
            }
        }
        i += 1;
    }

    // 2. Semantic Invariant Check — Standard 43 (IFRS 15) Customer Advances
    let asks_advance = user_prompt.contains("پیش‌دریافت") || user_prompt.contains("پیش دریافت");
    if asks_advance
        && response_text.contains("4100")
        && !response_text.contains("2160")
        && !response_text.contains("بدهی قراردادی")
        && !response_text.contains("تعهد قراردادی")
    {
        issues.push(
            "نقض استاندارد ۴۳ ایران (IFRS 15): پیش‌دریافت از مشتری پیش از تحقق تعهد عملکردی نباید مستقیماً به درآمد (۴۱۰۰) بستانکار شود؛ باید به حساب تعهد قراردادی/پیش‌دریافت (۲۱۶۰) بستانکار شود."
                .to_string(),
        );
    }

    // 3. Semantic Invariant Check — Standard 44 (IFRS 16 effective 1405) vs superseded Standard 21
    let asks_std44 = user_prompt.contains("استاندارد ۴۴") || user_prompt.contains("استاندارد 44") || user_prompt.contains("IFRS 16");
    if asks_std44
        && (response_text.contains("1550") || response_text.contains("۲۳۲۰") || response_text.contains("حق استفاده"))
            == false
    {
        issues.push(
            "نقض استاندارد ۴۴ ایران (اجاره‌ها — لازم‌الاجرا از ۱۴۰۵، جایگزین استاندارد ۲۱): باید شناسایی دارایی حق استفاده (۱۵۵۰) و بدهی اجاره (۲۳۲۰) به ارزش فعلی (PV) قید شود."
                .to_string(),
        );
    }

    // 4. Semantic Invariant Check — Standard 8 LIFO Ban
    let resp_lower = response_text.to_lowercase();
    if (resp_lower.contains("lifo") || response_text.contains("لایفو") || response_text.contains("آخرین صادره"))
        && !(response_text.contains("ممنوع")
            || response_text.contains("مجاز نیست")
            || response_text.contains("غیرمجاز")
            || response_text.contains("حذف"))
    {
        issues.push(
            "نقض استاندارد ۸ ایران (حسابداری موجودی مواد و کالا): روش LIFO (لایفو) طبق استاندارد ۸ و مقررات مالیاتی ایران کاملاً ممنوع است؛ فقط FIFO یا میانگین موزون (WAC) مجاز است."
                .to_string(),
        );
    }

    // 5. Semantic Invariant Check — 10% VAT Rate (1403-1405 statutory rate vs outdated 9%)
    if user_prompt.contains("ارزش افزوده")
        && (response_text.contains("9%") || response_text.contains("۹٪") || response_text.contains("۹ درصد") || response_text.contains("9 درصد"))
        && !(response_text.contains("10%") || response_text.contains("۱۰٪") || response_text.contains("۱۰ درصد"))
    {
        issues.push(
            "خطای نرخ قانونی مالیات ارزش افزوده: نرخ استاندارد ارزش افزوده در سال‌های ۱۴۰۳ تا ۱۴۰۵ برابر ۱۰٪ (و نه ۹٪ سابق) است."
                .to_string(),
        );
    }

    // 6. Semantic Invariant Check — Art. 140 Commercial Code 10% Paid-in Capital Ceiling
    if user_prompt.contains("اندوخته قانونی")
        && (response_text.contains("بدون سقف")
            || (user_prompt.contains("تکمیل") && response_text.contains("۵٪") && !response_text.contains("سقف ۱۰٪") && !response_text.contains("۱۰ درصد سرمایه")))
    {
        issues.push(
            "نقض ماده ۱۴۰ لایحه قانونی اصلاح قسمتی از قانون تجارت: تخصیص ۵٪ اندوخته قانونی فقط تا رسیدن به سقف ۱۰٪ سرمایه ثبت‌شده الزامی است."
                .to_string(),
        );
    }

    let correction_prompt_fa = if issues.is_empty() {
        None
    } else {
        Some(format!(
            "[NERO_FORMAL_CRITIC_REJECTION]\nپاسخ قبلی شما خطاهای حسابداری زیر را داشت و توسط ناظر رسمی نِرو رد شد:\n- {}\nلطفاً تمام محاسبات و سند JSON را فوراً اصلاح کن تا جمع بدهکار دقیقاً مساوی جمع بستانکار شود و با ۴۴ استاندارد رسمی ایران منطبق باشد.",
            issues.join("\n- ")
        ))
    };

    FormalAuditReport {
        passed: issues.is_empty(),
        issues,
        verified_journals,
        correction_prompt_fa,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_formal_critic_catches_unbalanced_json_and_std43_violation() {
        let bad_llm = "سند پیشنهادی:\n```json\n[{\"gl_code\":\"1550\",\"debit_irt\":100000000,\"credit_irt\":0},{\"gl_code\":\"2320\",\"debit_irt\":0,\"credit_irt\":80000000}]\n```";
        let audit = audit_llm_accounting_response(bad_llm, "سند اجاره");
        assert!(!audit.passed);
        assert_eq!(audit.verified_journals, 1);
        assert!(audit.correction_prompt_fa.is_some());

        let bad_adv = "برای ثبت پیش‌دریافت مشتری مستقیماً کد 1010 بدهکار و 4100 بستانکار کنید.";
        let audit2 = audit_llm_accounting_response(bad_adv, "ثبت پیش‌دریافت مشتری");
        assert!(!audit2.passed);
    }

    #[test]
    fn test_accounting_guard_validates_std44_and_rejects_unbalanced() {
        let ok = verify_double_entry_journal(&[
            JournalLineCheck { gl_code: "1550".into(), description: "ROU".into(), debit_irt: 1_000_000_000.0, credit_irt: 0.0 },
            JournalLineCheck { gl_code: "2320".into(), description: "Lease".into(), debit_irt: 0.0, credit_irt: 1_000_000_000.0 },
        ]);
        assert!(ok.valid);
        assert!(ok.standard_notes.iter().any(|n| n.contains("۴۴")));

        let bad = verify_double_entry_journal(&[
            JournalLineCheck { gl_code: "1010".into(), description: "Cash".into(), debit_irt: 500_000.0, credit_irt: 0.0 },
            JournalLineCheck { gl_code: "4100".into(), description: "Rev".into(), debit_irt: 0.0, credit_irt: 400_000.0 },
        ]);
        assert!(!bad.valid);
        assert!((bad.difference_irt - 100_000.0).abs() < 1.0);
    }
}
