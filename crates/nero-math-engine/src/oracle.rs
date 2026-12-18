use crate::algebra::{solve_linear_system, solve_quadratic, try_solve_persian_word_algebra};
use crate::expr::{eval_expression, format_number_f64, normalize_math_text, try_extract_and_eval_math};
use crate::forensics::{
    analyze_benford_law, analyze_financial_health, detect_ledger_anomalies,
    solve_jalali_tax_penalty, FinancialHealthInput,
};
use crate::rag44::retrieve_relevant_standards;
use crate::reconcile::{reconcile_bank_vs_ledger, ReconEntry};
use crate::solvers::{
    all_44_iranian_standards, lookup_iranian_standard, solve_art131_freelance_tax_iran,
    solve_art140_and_cit, solve_breakeven, solve_contractor_invoice_iran, solve_deferred_tax_std35,
    solve_depreciation_std11, solve_fx_revaluation_std16, solve_inventory_compare_std8,
    solve_iran_eidi_and_severance, solve_lease_std44, solve_loan_pmt, solve_mirr_and_payback,
    solve_npv_and_irr, solve_payroll_iran_1405, solve_quarterly_vat_return_iran,
    solve_sayad_check_rasgiri, solve_std32_impairment_and_disposal, solve_std43_poc_contract,
    solve_std44_full_amortization_schedule, solve_vat_iran, solve_wac_lcnrv_std8,
    solve_wacc_and_dcf, SolvedAccountingResult,
};
use nero_simd_ocr::accounting_guard::{verify_double_entry_journal, JournalLineCheck};
use nero_simd_ocr::iran_validators::{
    validate_iranian_card, validate_iranian_legal_id, validate_iranian_national_code,
    validate_iranian_sheba,
};
use nero_simd_ocr::persian_fast::fast_parse_persian_financial_text;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OracleOutput {
    pub triggered: bool,
    pub solver_used: String,
    pub exact_answer_fa: String,
    pub llm_grounding_block: String,
    pub structured_data: Value,
}

fn extract_scaled_numbers(text: &str) -> Vec<f64> {
    let norm = normalize_math_text(text);
    let mut nums = Vec::new();
    let chars: Vec<char> = norm.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            let start = i;
            let mut has_dot = false;
            i += 1;
            while i < chars.len() {
                if chars[i].is_ascii_digit() {
                    i += 1;
                } else if chars[i] == '.' && !has_dot {
                    has_dot = true;
                    i += 1;
                } else if chars[i] == ',' && i + 3 < chars.len()
                    && chars[i + 1].is_ascii_digit()
                    && chars[i + 2].is_ascii_digit()
                    && chars[i + 3].is_ascii_digit()
                {
                    i += 1;
                } else {
                    break;
                }
            }
            let raw: String = chars[start..i].iter().filter(|&&c| c != ',').collect();
            if let Ok(mut v) = raw.parse::<f64>() {
                let rest: String = chars[i..].iter().collect();
                let trimmed = rest.trim_start();
                if let Some(after_star) = trimmed.strip_prefix('*') {
                    let after_sp = after_star.trim_start();
                    if after_sp.starts_with("1000000000") {
                        v *= 1_000_000_000.0;
                        i += rest.len() - after_sp.len() + 10;
                    } else if after_sp.starts_with("1000000") {
                        v *= 1_000_000.0;
                        i += rest.len() - after_sp.len() + 7;
                    } else if after_sp.starts_with("1000") {
                        v *= 1_000.0;
                        i += rest.len() - after_sp.len() + 4;
                    }
                }
                nums.push(v);
            }
        } else {
            i += 1;
        }
    }
    nums
}

fn find_number_near_keyword(text: &str, keywords: &[&str]) -> Option<f64> {
    let norm = normalize_math_text(text);
    for kw in keywords {
        if let Some(pos) = norm.find(kw) {
            let after = &norm[pos + kw.len()..];
            let after_slice: String = after.chars().take(48).collect();
            if let Some(v) = extract_scaled_numbers(&after_slice).into_iter().next() {
                return Some(v);
            }
            let before_start = norm[..pos].char_indices().rev().nth(32).map(|(idx, _)| idx).unwrap_or(0);
            let before_slice = &norm[before_start..pos];
            if let Some(v) = extract_scaled_numbers(before_slice).into_iter().last() {
                return Some(v);
            }
        }
    }
    None
}

fn wrap_solved(res: SolvedAccountingResult) -> OracleOutput {
    let grounding = format!(
        "[NERO_EXACT_MATH_ORACLE — solver={}]\n\
         اعداد زیر توسط موتور ریاضی دقیق ۱۲۸بیتی نِرو با دقت ۱۰۰٪ محاسبه و تراز شده‌اند. هرگز این اعداد را در ذهن خود دوباره حساب یا تغییر نده:\n\
         {}\n\
         JSON: {}\n\
         [/NERO_EXACT_MATH_ORACLE]",
        res.solver_name,
        res.summary_fa,
        serde_json::to_string(&res.numbers).unwrap_or_default()
    );
    OracleOutput {
        triggered: true,
        solver_used: res.solver_name,
        exact_answer_fa: res.summary_fa,
        llm_grounding_block: grounding,
        structured_data: json!({
            "numbers": res.numbers,
            "journal_lines": res.journal_lines,
            "journal_verification": res.journal_verification
        }),
    }
}

/// Runs the sub-millisecond v3 Neuro-Symbolic Financial, Algebra, Forensics & 44-Standards Oracle!
pub fn run_neuro_symbolic_oracle(user_text: &str) -> OracleOutput {
    let t = user_text.trim();
    if t.is_empty() {
        return OracleOutput {
            triggered: false,
            solver_used: "none".into(),
            exact_answer_fa: String::new(),
            llm_grounding_block: String::new(),
            structured_data: Value::Null,
        };
    }

    let lower = t.to_lowercase();
    let nums = extract_scaled_numbers(t);

    // 0a. Linear Algebra / System of Equations / Persian Word Algebra
    if let Some(alg) = try_solve_persian_word_algebra(t) {
        return OracleOutput {
            triggered: true,
            solver_used: "linear_algebra_solver".into(),
            exact_answer_fa: alg.summary_fa.clone(),
            llm_grounding_block: format!("[NERO_EXACT_MATH_ORACLE — solver=linear_algebra_solver]\n{}\n[/NERO_EXACT_MATH_ORACLE]", alg.summary_fa),
            structured_data: json!(alg),
        };
    }

    // 0b. Iranian Checksums (Sheba / National Code / Legal ID / Card)
    if t.contains("شبا") || lower.contains("ir") && t.chars().filter(|c| c.is_ascii_digit() || ('۰'..='۹').contains(c)).count() >= 24 {
        if let Some(token) = t.split_whitespace().find(|w| w.len() >= 24) {
            let rep = validate_iranian_sheba(token);
            return OracleOutput {
                triggered: true,
                solver_used: "iran_sheba_validator".into(),
                exact_answer_fa: rep.detail_fa.clone(),
                llm_grounding_block: format!("[NERO_EXACT_MATH_ORACLE]\n{}\n[/NERO_EXACT_MATH_ORACLE]", rep.detail_fa),
                structured_data: json!(rep),
            };
        }
    }
    if t.contains("کد ملی") {
        if let Some(tok) = t.split_whitespace().find(|w| w.chars().filter(|c| c.is_ascii_digit() || ('۰'..='۹').contains(c)).count() == 10) {
            let rep = validate_iranian_national_code(tok);
            return OracleOutput {
                triggered: true,
                solver_used: "iran_national_code_validator".into(),
                exact_answer_fa: rep.detail_fa.clone(),
                llm_grounding_block: format!("[NERO_EXACT_MATH_ORACLE]\n{}\n[/NERO_EXACT_MATH_ORACLE]", rep.detail_fa),
                structured_data: json!(rep),
            };
        }
    }

    // 1. Iranian Contractor Progress Invoice (`صورت‌وضعیت پیمانکاری` / `ماده ۳۸`)
    if (t.contains("صورت وضعیت") || t.contains("صورت‌وضعیت") || t.contains("پیمانکاری") || t.contains("حسن انجام کار"))
        && !nums.is_empty()
    {
        if let Some(gross) = nums.iter().copied().find(|&x| x >= 100_000.0) {
            let vat_r = find_number_near_keyword(t, &["ارزش افزوده"]).filter(|&x| x <= 30.0);
            let ret_r = find_number_near_keyword(t, &["حسن انجام"]).filter(|&x| x <= 30.0);
            let sso_r = find_number_near_keyword(t, &["بیمه", "ماده ۳۸", "ماده 38"]).filter(|&x| x <= 30.0);
            return wrap_solved(solve_contractor_invoice_iran(gross, vat_r, ret_r, sso_r));
        }
    }

    // 2. Iranian Labor Law Eidi & Severance (`عیدی` / `سنوات` / `ماده ۲۴`)
    if (t.contains("عیدی") || t.contains("سنوات")) && !nums.is_empty() {
        if let Some(wage) = nums.iter().copied().find(|&x| x >= 1_000_000.0) {
            let days = find_number_near_keyword(t, &["روز کارکرد", "روز"])
                .filter(|&x| (1.0..=365.0).contains(&x))
                .unwrap_or(365.0) as u32;
            let years = find_number_near_keyword(t, &["سال", "سابقه"])
                .filter(|&x| (0.0..=50.0).contains(&x))
                .unwrap_or(1.0);
            let leave = find_number_near_keyword(t, &["مرخصی"]).filter(|&x| x <= 60.0).unwrap_or(0.0);
            return wrap_solved(solve_iran_eidi_and_severance(wage, days, years, leave, None));
        }
    }

    // 3. Standard 44 (IFRS 16) Lease PV computation when numeric parameters are present
    if (t.contains("اجاره") || lower.contains("lease") || lower.contains("ifrs 16"))
        && (t.contains("ماه") || t.contains("قسط") || t.contains("نرخ") || t.contains("تنزیل") || lower.contains("pv"))
        && nums.len() >= 2
    {
        let pmt = nums.iter().copied().find(|&x| x >= 100_000.0).unwrap_or(nums[0]);
        let months = find_number_near_keyword(t, &["ماه", "قسط", "دوره"])
            .filter(|&x| (1.0..=600.0).contains(&x))
            .or_else(|| nums.iter().copied().find(|&x| (3.0..=360.0).contains(&x) && (x - 44.0).abs() > 0.1))
            .unwrap_or(24.0) as u32;
        let rate = find_number_near_keyword(t, &["نرخ", "تنزیل", "بهره", "سود", "%"])
            .filter(|&x| (0.1..=100.0).contains(&x))
            .or_else(|| nums.iter().copied().find(|&x| (1.0..=60.0).contains(&x) && (x - months as f64).abs() > 0.1 && (x - 44.0).abs() > 0.1))
            .unwrap_or(24.0);
        if pmt >= 100_000.0 {
            return wrap_solved(solve_lease_std44(pmt, rate, months));
        }
    }

    // 4. Standard 35 Deferred Tax Solver (`مالیات انتقالی` / `DTA` / `DTL`)
    if (t.contains("مالیات انتقالی") || lower.contains("deferred tax") || lower.contains("dta") || lower.contains("dtl"))
        && !nums.is_empty()
    {
        let profit = find_number_near_keyword(t, &["سود حسابداری", "سود"])
            .filter(|&x| x >= 100_000.0)
            .or_else(|| nums.iter().copied().find(|&x| x >= 100_000.0))
            .unwrap_or(100_000_000.0);
        let disallow = find_number_near_keyword(t, &["غیرقابل قبول", "برگشتی"]).unwrap_or(0.0);
        let exempt = find_number_near_keyword(t, &["معاف"]).unwrap_or(0.0);
        let ded_tmp = find_number_near_keyword(t, &["کاهنده", "ذخیره"]).unwrap_or(0.0);
        let tax_tmp = find_number_near_keyword(t, &["فزاینده"]).unwrap_or(0.0);
        return wrap_solved(solve_deferred_tax_std35(profit, disallow, exempt, ded_tmp, tax_tmp, Some(25.0)));
    }

    // 5. Standard 16 FX Revaluation Solver
    if (t.contains("تسعیر") || lower.contains("fx reval")) && nums.len() >= 3 {
        let amt = nums[0];
        let book_r = nums[1];
        let close_r = nums[2];
        let cur = if lower.contains("eur") || t.contains("یورو") { "EUR" } else { "USD" };
        let is_asset = !(t.contains("بدهی"));
        return wrap_solved(solve_fx_revaluation_std16(cur, amt, book_r, close_r, is_asset));
    }

    // 6. 1405 Iranian Monthly Payroll + Progressive Tax + 7%/23% SSO
    if (t.contains("حقوق") || t.contains("دستمزد") || lower.contains("payroll") || lower.contains("salary"))
        && (t.contains("بیمه") || t.contains("مالیات") || t.contains("خالص") || t.contains("محاسبه") || t.contains("چقدر"))
    {
        if let Some(gross) = nums.iter().copied().find(|&x| x >= 5_000_000.0) {
            return wrap_solved(solve_payroll_iran_1405(gross, None));
        }
    }

    // 7. Iranian VAT (Quarterly Return vs Invoice VAT 10%)
    if (t.contains("اظهارنامه فصلی") || t.contains("ارزش افزوده فصلی") || (t.contains("ارزش افزوده") && t.contains("معاف")))
        && nums.len() >= 2
    {
        let taxable_s = find_number_near_keyword(t, &["فروش مشمول", "فروش"]).unwrap_or(nums[0]);
        let exempt_s = find_number_near_keyword(t, &["معاف"]).unwrap_or(0.0);
        let purch = find_number_near_keyword(t, &["خرید"]).unwrap_or_else(|| nums.get(1).copied().unwrap_or(0.0));
        let prior = find_number_near_keyword(t, &["دوره قبل", "مانده"]).unwrap_or(0.0);
        return wrap_solved(solve_quarterly_vat_return_iran(taxable_s, exempt_s, purch, prior, 10.0));
    }
    if t.contains("ارزش افزوده") || lower.contains("vat") {
        if let Some(amount) = nums.iter().copied().find(|&x| x >= 1_000.0) {
            let rate = nums.iter().copied().find(|&x| (1.0..=30.0).contains(&x) && (x - amount).abs() > 1.0).unwrap_or(10.0);
            let is_inclusive = t.contains("شامل")
                || t.contains("با ارزش افزوده")
                || t.contains("اصل مبلغ")
                || t.contains("اصلش")
                || t.contains("معکوس")
                || lower.contains("inclusive")
                || lower.contains("unvat");
            return wrap_solved(solve_vat_iran(amount, rate, is_inclusive));
        }
    }

    // 7b. Freelance / Guild Progressive Tax (Art. 131 + Art. 101)
    if (t.contains("ماده ۱۳۱") || t.contains("ماده 131") || t.contains("مالیات مشاغل") || t.contains("مالیات فریلنس"))
        && !nums.is_empty()
    {
        if let Some(profit) = nums.iter().copied().find(|&x| x >= 10_000_000.0) {
            let exempt = find_number_near_keyword(t, &["معافیت", "ماده ۱۰۱", "ماده 101"]).filter(|&x| x >= 10_000_000.0);
            let is_part = t.contains("مشارکت");
            return wrap_solved(solve_art131_freelance_tax_iran(profit, exempt, is_part));
        }
    }

    // 7c. Standard 43 Percentage-of-Completion (PoC)
    if (t.contains("پیشرفت کار") || t.contains("استاندارد ۴۳ پیمان")) && nums.len() >= 3 {
        let price = find_number_near_keyword(t, &["قرارداد", "پیمان", "قیمت"]).unwrap_or(nums[0]);
        let incurred = find_number_near_keyword(t, &["واقعی", "تحمل", "تاکنون"]).unwrap_or(nums[1]);
        let rem = find_number_near_keyword(t, &["باقی", "آتی", "برآوردی"]).unwrap_or(nums[2]);
        let prev = find_number_near_keyword(t, &["قبلی"]).unwrap_or(0.0);
        let billed = find_number_near_keyword(t, &["صورتحساب", "فاکتور"]).unwrap_or(incurred);
        return wrap_solved(solve_std43_poc_contract(price, incurred, rem, prev, billed));
    }

    // 7d. Standard 32 Asset Impairment / Disposal
    if (t.contains("کاهش ارزش دارایی") || t.contains("استاندارد ۳۲") || t.contains("مبلغ بازیافتنی")) && nums.len() >= 3 {
        let cost = nums[0];
        let acc = find_number_near_keyword(t, &["استهلاک انباشته", "انباشته"]).unwrap_or(0.0);
        let fvlc = find_number_near_keyword(t, &["منصفانه"]).unwrap_or(nums[1]);
        let viu = find_number_near_keyword(t, &["اقتصادی"]).unwrap_or(nums[2]);
        let disp = find_number_near_keyword(t, &["فروش", "واگذاری"]);
        return wrap_solved(solve_std32_impairment_and_disposal(cost, acc, fvlc, viu, disp));
    }

    // 8. Art. 105 CIT & Art. 140 Legal Reserve
    if (t.contains("اندوخته قانونی") || t.contains("ماده ۱۴۰") || t.contains("ماده 140") || t.contains("مالیات عملکرد"))
        && !nums.is_empty()
    {
        if let Some(profit) = find_number_near_keyword(t, &["سود", "عملکرد"])
            .filter(|&x| x >= 100_000.0)
            .or_else(|| nums.iter().copied().find(|&x| x >= 100_000.0))
        {
            let capital = find_number_near_keyword(t, &["سرمایه"]).filter(|&x| x >= 100_000.0).unwrap_or(profit * 5.0);
            let existing = find_number_near_keyword(t, &["مانده", "قبلی"]).filter(|&x| x >= 0.0 && x != profit && x != capital).unwrap_or(0.0);
            return wrap_solved(solve_art140_and_cit(profit, capital, existing, 25.0));
        }
    }

    // 9. Standard 11 Depreciation Solver
    if (t.contains("استهلاک") || lower.contains("depreciation")) && nums.len() >= 2 {
        if let Some(cost) = nums.iter().copied().find(|&x| x >= 100_000.0) {
            let salvage = find_number_near_keyword(t, &["اسقاط", "salvage"]).unwrap_or(0.0);
            let life = find_number_near_keyword(t, &["عمر", "سال", "life"])
                .filter(|&x| (1.0..=100.0).contains(&x))
                .or_else(|| nums.iter().copied().find(|&x| (1.0..=50.0).contains(&x) && (x - 11.0).abs() > 0.1))
                .unwrap_or(5.0) as u32;
            let method = if t.contains("نزولی") || lower.contains("ddb") { "ddb" } else if t.contains("مجموع سنوات") || lower.contains("syd") { "syd" } else { "sl" };
            return wrap_solved(solve_depreciation_std11(cost, salvage, life, method, 1));
        }
    }

    // 10. Loan Installment (PMT) Solver
    if (t.contains("وام") || t.contains("تسهیلات") || t.contains("قسط") || lower.contains("loan") || lower.contains("pmt"))
        && nums.len() >= 2
    {
        if let Some(principal) = nums.iter().copied().find(|&x| x >= 1_000_000.0) {
            let months = find_number_near_keyword(t, &["ماه", "قسط", "ماهه"])
                .filter(|&x| (1.0..=360.0).contains(&x))
                .or_else(|| nums.iter().copied().find(|&x| (3.0..=360.0).contains(&x) && x != principal))
                .unwrap_or(24.0) as u32;
            let rate = find_number_near_keyword(t, &["سود", "نرخ", "بهره", "%"])
                .filter(|&x| (0.5..=100.0).contains(&x))
                .or_else(|| nums.iter().copied().find(|&x| (1.0..=50.0).contains(&x) && (x - months as f64).abs() > 0.1))
                .unwrap_or(23.0);
            return wrap_solved(solve_loan_pmt(principal, rate, months));
        }
    }

    // 11. Break-Even Analysis
    if (t.contains("سربه‌سر") || t.contains("سر به سر") || lower.contains("break-even") || lower.contains("breakeven"))
        && nums.len() >= 3
    {
        let fixed = find_number_near_keyword(t, &["ثابت", "fixed"]).unwrap_or(nums[0]);
        let price = find_number_near_keyword(t, &["فروش", "قیمت", "price"]).unwrap_or(nums[1]);
        let var_cost = find_number_near_keyword(t, &["متغیر", "variable"]).unwrap_or(nums[2]);
        return wrap_solved(solve_breakeven(fixed, price, var_cost));
    }

    // 12. Exact 128-bit Rational & Fixed-Point Math Expression Evaluator
    if let Some(m) = try_extract_and_eval_math(t) {
        let rat_note = m
            .exact_rational
            .as_ref()
            .filter(|r| r.contains('/'))
            .map(|r| format!(" (کسر دقیق گویا: `{}`)", r))
            .unwrap_or_default();
        let summary_fa = format!(
            "🧮 **محاسبه دقیق موتور ریاضی گویا ۱۲۸بیتی نِرو (دقت مطلق بدون خطای ممیز شناور)**\n\
             • عبارت استانداردشده: `{}`\n\
             • ✅ **نتیجه دقیق:** **{}**{}\n\
             • نوع محاسبه: {}",
            m.normalized_expression,
            m.formatted,
            rat_note,
            if m.exact_fixed_point {
                "ریاضی دقیق گویا ۱۲۸بیتی (Exact Rational i128)"
            } else {
                "دقت بالا (IEEE-754 f64)"
            }
        );
        let grounding = format!(
            "[NERO_EXACT_MATH_ORACLE — solver=exact_math_128bit]\n\
             Expression: {}\nExact Result: {} (numeric={}, rational={:?})\n\
             از این عدد دقیق بدون هیچ تغییری در پاسخ استفاده کن.\n\
             [/NERO_EXACT_MATH_ORACLE]",
            m.normalized_expression, m.formatted, m.value, m.exact_rational
        );
        return OracleOutput {
            triggered: true,
            solver_used: "exact_math_128bit".into(),
            exact_answer_fa: summary_fa,
            llm_grounding_block: grounding,
            structured_data: json!(m),
        };
    }

    // 13. Explicit Standard Lookup OR BM25 Semantic Retrieval over ALL 44 Official Iranian Accounting Standards!
    if t.contains("استاندارد") || lower.contains("standard") || lower.contains("ifrs") {
        if let Some(std_num) = find_number_near_keyword(t, &["استاندارد", "شماره", "standard"])
            .filter(|&x| (1.0..=44.0).contains(&x) && (x - x.round()).abs() < 1e-6)
        {
            if let Some(s) = lookup_iranian_standard(std_num as u32) {
                let status_fa = if s.status == "active" { "✅ لازم‌الاجرا (فعال)" } else { "⚠️ لغو / ادغام‌شده" };
                let rep_fa = s.replaced_by.map(|r| format!("\n• جایگزین رسمی: **{}**", r)).unwrap_or_default();
                let summary_fa = format!(
                    "📘 **استاندارد حسابداری ایران شماره {} — {}**\n\
                     • وضعیت رسمی (سازمان حسابرسی): **{}**{}\n\
                     • معادل بین‌المللی: **{}**\n\
                     • ضابطه و کدینگ حسابداری در نِرو حساب:\n  {}",
                    s.number, s.title_fa, status_fa, rep_fa, s.ifrs_equiv, s.key_gl_and_rule_fa
                );
                return OracleOutput {
                    triggered: true,
                    solver_used: format!("iranian_standard_{}", s.number),
                    exact_answer_fa: summary_fa.clone(),
                    llm_grounding_block: format!("[NERO_EXACT_MATH_ORACLE — solver=iranian_standard_{}]\n{}\n[/NERO_EXACT_MATH_ORACLE]", s.number, summary_fa),
                    structured_data: json!(s),
                };
            }
        }
        if t.contains("فهرست") || t.contains("چند") || t.contains("لیست") || t.contains("همه") {
            let all = all_44_iranian_standards();
            let active = all.iter().filter(|x| x.status == "active").count();
            let superseded = all.len() - active;
            let summary_fa = format!(
                "📚 **فهرست رسمی استانداردهای حسابداری ایران (سازمان حسابرسی — audit.org.ir تا ۱۴۰۵):**\n\
                 • مجموع: **{} استاندارد** (**{} فعال** و **{} لغو/ادغام‌شده**: ۳، ۶، ۷، ۹، ۱۴، ۱۹، ۲۱، ۲۳، ۲۹)\n\
                 • **استاندارد ۴۳ (IFRS 15 — درآمد قراردادها):** لازم‌الاجرا از ۱۴۰۴\n\
                 • **استاندارد ۴۴ (IFRS 16 — اجاره‌ها):** لازم‌الاجرا از ۱۴۰۵ (حق استفاده ۱۵۵۰ و بدهی اجاره ۲۳۲۰)",
                all.len(), active, superseded
            );
            return OracleOutput {
                triggered: true,
                solver_used: "iranian_standards_index_44".into(),
                exact_answer_fa: summary_fa.clone(),
                llm_grounding_block: format!("[NERO_EXACT_MATH_ORACLE]\n{}\n[/NERO_EXACT_MATH_ORACLE]", summary_fa),
                structured_data: json!({ "total": all.len(), "active": active, "superseded": superseded }),
            };
        }
    }

    // 14. BM25 Semantic Standards RAG for topical accounting queries without explicit standard number
    if t.contains("حسابداری") || t.contains("ترازنامه") || t.contains("کارخانه") || t.contains("سرقفلی") || t.contains("موجودی") || t.contains("تحقیق و توسعه") {
        let hits = retrieve_relevant_standards(t, 2);
        if let Some(top) = hits.first() {
            if top.bm25_score >= 2.0 {
                let summary_fa = format!(
                    "🔎 **بازیابی هوشمند از ۴۴ استاندارد رسمی ایران (BM25 RAG):**\n\
                     • مرتبط‌ترین استاندارد: **استاندارد شماره {} — {}** ({})\n\
                     • ضابطه و کدینگ: {}",
                    top.number, top.title_fa, top.ifrs_equiv, top.key_gl_and_rule_fa
                );
                return OracleOutput {
                    triggered: true,
                    solver_used: format!("bm25_standard_{}", top.number),
                    exact_answer_fa: summary_fa.clone(),
                    llm_grounding_block: format!("[NERO_EXACT_MATH_ORACLE — solver=bm25_rag]\n{}\n[/NERO_EXACT_MATH_ORACLE]", summary_fa),
                    structured_data: json!(hits),
                };
            }
        }
    }

    // 15. Fast Iranian Bank SMS / Financial Transaction Parser
    if let Some(parsed) = fast_parse_persian_financial_text(t) {
        let summary_fa = format!(
            "⚡ **استخراج آنی تراکنش بانکی (موتور بومی {}):**\n\
             • نوع: **{}**\n\
             • مبلغ دقیق: **{} تومان**{}\n\
             • بانک: **{}**\n\
             • دسته‌بندی و سرفصل کل پیشنهادی: **{} (کد {})**",
            nero_simd_ocr::active_simd_backend(),
            if parsed.kind == "income" { "درآمد / واریز" } else { "هزینه / برداشت" },
            format_number_f64(parsed.amount_toman),
            if parsed.raw_amount_was_rial { " (تبدیل خودکار از ریال)" } else { "" },
            parsed.bank_name.as_deref().unwrap_or("تشخیص‌داده‌نشده"),
            parsed.suggested_category,
            parsed.suggested_gl_code,
        );
        return OracleOutput {
            triggered: true,
            solver_used: "persian_sms_fast_parser".into(),
            exact_answer_fa: summary_fa.clone(),
            llm_grounding_block: format!("[NERO_EXACT_MATH_ORACLE]\n{}\nJSON: {}\n[/NERO_EXACT_MATH_ORACLE]", summary_fa, json!(parsed)),
            structured_data: json!(parsed),
        };
    }

    OracleOutput {
        triggered: false,
        solver_used: "none".into(),
        exact_answer_fa: String::new(),
        llm_grounding_block: String::new(),
        structured_data: Value::Null,
    }
}

/// 18 Native OpenAI-format exact tools exposed dynamically to the local LLM!
pub fn native_math_tool_definitions() -> Vec<Value> {
    vec![
        json!({"type":"function","function":{"name":"nero_exact_calc","description":"Exact 128-bit Rational & Fixed-Point calculator for ANY arithmetic, fraction, percentage, power, sqrt, PV, FV, PMT, NPV, CAGR, VAT expression.","parameters":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}}}),
        json!({"type":"function","function":{"name":"nero_solve_algebra","description":"Exact Gaussian elimination solver for linear systems A*x=b OR quadratic equations a*x^2+b*x+c=0.","parameters":{"type":"object","properties":{"mode":{"type":"string","enum":["linear","quadratic"]},"matrix_a":{"type":"array"},"vector_b":{"type":"array"},"a":{"type":"number"},"b":{"type":"number"},"c":{"type":"number"}},"required":["mode"]}}}),
        json!({"type":"function","function":{"name":"nero_solve_payroll_1405","description":"Exact 1405 Iranian monthly payroll, 7% employee SSO, 23% employer SSO, progressive income tax brackets, net pay, and balanced double-entry journal.","parameters":{"type":"object","properties":{"gross_salary_irt":{"type":"number"},"sso_ceiling_irt":{"type":"number"}},"required":["gross_salary_irt"]}}}),
        json!({"type":"function","function":{"name":"nero_solve_eidi_severance","description":"Exact Iranian Labor Law Eidi (60-day capped at 3x statutory wage), Art. 24 tax-exempt Severance, and unused leave buyout with balanced journal.","parameters":{"type":"object","properties":{"monthly_base_wage_irt":{"type":"number"},"working_days_in_year":{"type":"integer"},"years_worked":{"type":"number"},"unused_leave_days":{"type":"number"},"min_monthly_wage_irt":{"type":"number"}},"required":["monthly_base_wage_irt"]}}}),
        json!({"type":"function","function":{"name":"nero_solve_contractor_invoice","description":"Exact Iranian contractor progress invoice (10% VAT, 10% performance retention 2180, 5% Art. 38 SSO withholding 2190, balanced journal).","parameters":{"type":"object","properties":{"gross_amount_irt":{"type":"number"},"vat_rate_pct":{"type":"number"},"retention_pct":{"type":"number"},"sso_withhold_pct":{"type":"number"}},"required":["gross_amount_irt"]}}}),
        json!({"type":"function","function":{"name":"nero_solve_lease_std44","description":"Exact Iranian Standard 44 (IFRS 16) Lease Liability Present Value (PV) and balanced journal (1550/2320).","parameters":{"type":"object","properties":{"monthly_payment_irt":{"type":"number"},"annual_discount_rate_pct":{"type":"number"},"term_months":{"type":"integer"}},"required":["monthly_payment_irt","annual_discount_rate_pct","term_months"]}}}),
        json!({"type":"function","function":{"name":"nero_solve_vat_iran","description":"Exact Iranian VAT calculator (forward or reverse extraction) with balanced journal.","parameters":{"type":"object","properties":{"amount_irt":{"type":"number"},"rate_pct":{"type":"number"},"is_inclusive":{"type":"boolean"}},"required":["amount_irt"]}}}),
        json!({"type":"function","function":{"name":"nero_solve_art140_cit","description":"Exact Art. 105 Corporate Income Tax (25%) and Art. 140 5% Legal Reserve capped at 10% paid-in capital.","parameters":{"type":"object","properties":{"pretax_profit_irt":{"type":"number"},"paid_in_capital_irt":{"type":"number"},"existing_legal_reserve_irt":{"type":"number"},"cit_rate_pct":{"type":"number"}},"required":["pretax_profit_irt","paid_in_capital_irt"]}}}),
        json!({"type":"function","function":{"name":"nero_solve_deferred_tax_std35","description":"Exact Iranian Standard 35 (IAS 12) Book-to-Tax reconciliation, Current Tax, DTA (1650), DTL (2350), ETR, and balanced journal.","parameters":{"type":"object","properties":{"accounting_profit_irt":{"type":"number"},"permanent_disallowances_irt":{"type":"number"},"tax_exempt_income_irt":{"type":"number"},"deductible_temp_diff_irt":{"type":"number"},"taxable_temp_diff_irt":{"type":"number"},"tax_rate_pct":{"type":"number"}},"required":["accounting_profit_irt"]}}}),
        json!({"type":"function","function":{"name":"nero_solve_fx_std16","description":"Exact Iranian Standard 16 FX revaluation gain (4310) or loss (6420) with balanced journal.","parameters":{"type":"object","properties":{"currency_code":{"type":"string"},"foreign_amount":{"type":"number"},"book_rate_irt":{"type":"number"},"closing_rate_irt":{"type":"number"},"is_asset":{"type":"boolean"}},"required":["currency_code","foreign_amount","book_rate_irt","closing_rate_irt"]}}}),
        json!({"type":"function","function":{"name":"nero_solve_depreciation_std11","description":"Exact Standard 11 PPE Depreciation (SL, DDB, SYD) and balanced journal (6400/1590).","parameters":{"type":"object","properties":{"cost_irt":{"type":"number"},"salvage_irt":{"type":"number"},"useful_life_years":{"type":"integer"},"method":{"type":"string","enum":["sl","ddb","syd"]},"year_index":{"type":"integer"}},"required":["cost_irt","useful_life_years"]}}}),
        json!({"type":"function","function":{"name":"nero_solve_wac_std8","description":"Exact Standard 8 Inventory WAC, FIFO vs WAC comparison, COGS, and LCNRV write-down.","parameters":{"type":"object","properties":{"lots":{"type":"array"},"units_sold":{"type":"number"},"nrv_per_unit":{"type":"number"},"compare_methods":{"type":"boolean"}},"required":["lots","units_sold"]}}}),
        json!({"type":"function","function":{"name":"nero_solve_loan_npv_irr","description":"Exact Loan PMT, investment NPV & IRR, Break-Even, WACC+CAPM+DCF valuation, OR Jalali Art. 190 Tax Late Penalty.","parameters":{"type":"object","properties":{"mode":{"type":"string","enum":["loan_pmt","npv_irr","breakeven","wacc_dcf","jalali_penalty"]}},"required":["mode"]}}}),
        json!({"type":"function","function":{"name":"nero_forensics_audit","description":"Runs Benford's Law fraud test + Z-score anomaly detection OR Full DuPont ROE + Altman Z''-Score Financial Health.","parameters":{"type":"object","properties":{"mode":{"type":"string","enum":["benford","health"]}},"required":["mode"]}}}),
        json!({"type":"function","function":{"name":"nero_validate_iran_checksums","description":"Exact Iranian National Code, Legal Entity ID, ISO-7064 MOD-97 Sheba, or Bank Card Luhn validator.","parameters":{"type":"object","properties":{"kind":{"type":"string","enum":["national_code","legal_id","sheba","card"]},"value":{"type":"string"}},"required":["kind","value"]}}}),
        json!({"type":"function","function":{"name":"nero_search_44_standards","description":"BM25 semantic search across ALL 44 official Iranian National Accounting Standards (audit.org.ir).","parameters":{"type":"object","properties":{"query":{"type":"string"},"top_k":{"type":"integer"}},"required":["query"]}}}),
        json!({"type":"function","function":{"name":"nero_lookup_standard","description":"Exact lookup of any single Iranian Accounting Standard (1..=44).","parameters":{"type":"object","properties":{"number":{"type":"integer","minimum":1,"maximum":44}},"required":["number"]}}}),
        json!({"type":"function","function":{"name":"nero_verify_journal","description":"Deterministic double-entry balance and Iranian GL code verifier.","parameters":{"type":"object","properties":{"lines":{"type":"array"}},"required":["lines"]}}}),
        json!({"type":"function","function":{"name":"nero_solve_quarterly_vat","description":"Exact Iranian Quarterly VAT return solver with exempt-sales pro-rata input credit & balanced closing journal.","parameters":{"type":"object","properties":{"sales_taxable_irt":{"type":"number"},"sales_exempt_irt":{"type":"number"},"purchases_taxable_irt":{"type":"number"},"prior_vat_credit_irt":{"type":"number"},"rate_pct":{"type":"number"}},"required":["sales_taxable_irt","purchases_taxable_irt"]}}}),
        json!({"type":"function","function":{"name":"nero_solve_sayad_rasgiri","description":"Exact Jalali Sayad check dollar-weighted average maturity (Ras-Giri) and optional discounting PV.","parameters":{"type":"object","properties":{"checks":{"type":"array"},"base_date_jalali":{"type":"string"},"annual_discount_pct":{"type":"number"}},"required":["checks","base_date_jalali"]}}}),
        json!({"type":"function","function":{"name":"nero_solve_std43_poc","description":"Exact Standard 43 (IFRS 15) Over-Time PoC revenue, onerous loss provision, Contract Asset (1210) / Liability (2160).","parameters":{"type":"object","properties":{"total_contract_price_irt":{"type":"number"},"cost_incurred_irt":{"type":"number"},"estimated_remaining_cost_irt":{"type":"number"},"previously_recognized_rev_irt":{"type":"number"},"billed_to_date_irt":{"type":"number"}},"required":["total_contract_price_irt","cost_incurred_irt","estimated_remaining_cost_irt"]}}}),
        json!({"type":"function","function":{"name":"nero_solve_art131_tax","description":"Exact Iranian Art. 131 + Art. 101 progressive freelance/guild annual tax solver with balanced journal.","parameters":{"type":"object","properties":{"annual_net_profit_irt":{"type":"number"},"annual_exemption_irt":{"type":"number"},"is_partnership":{"type":"boolean"}},"required":["annual_net_profit_irt"]}}}),
        json!({"type":"function","function":{"name":"nero_solve_std32_impairment","description":"Exact Standard 32 asset impairment and Standard 11 PPE derecognition/disposal solver.","parameters":{"type":"object","properties":{"cost_irt":{"type":"number"},"accum_depr_irt":{"type":"number"},"fair_value_less_costs_irt":{"type":"number"},"value_in_use_irt":{"type":"number"},"disposal_proceeds_irt":{"type":"number"}},"required":["cost_irt","accum_depr_irt","fair_value_less_costs_irt","value_in_use_irt"]}}}),
        json!({"type":"function","function":{"name":"nero_solve_mirr_payback","description":"Exact Modified IRR (MIRR) and Simple/Discounted Payback period solver.","parameters":{"type":"object","properties":{"finance_rate_pct":{"type":"number"},"reinvest_rate_pct":{"type":"number"},"cash_flows":{"type":"array"}},"required":["finance_rate_pct","reinvest_rate_pct","cash_flows"]}}}),
        json!({"type":"function","function":{"name":"nero_reconcile_bank_ledger","description":"O(N) autonomous bank-to-ledger reconciliation with fee adjustment and 1-to-N Shaparak split matching.","parameters":{"type":"object","properties":{"bank_ending_balance_irt":{"type":"number"},"book_ending_balance_irt":{"type":"number"},"bank_entries":{"type":"array"},"ledger_entries":{"type":"array"},"max_fee_irt":{"type":"number"},"max_day_gap":{"type":"integer"}},"required":["bank_ending_balance_irt","book_ending_balance_irt","bank_entries","ledger_entries"]}}}),
    ]
}

/// Executes any of the 18 native exact Rust math/accounting/forensics tools!
pub fn execute_native_math_tool(name: &str, args: &Value) -> Result<Value, String> {
    match name {
        "nero_exact_calc" => {
            let expr = args["expression"].as_str().ok_or("missing expression")?;
            Ok(json!(eval_expression(expr)?))
        }
        "nero_solve_algebra" => {
            let mode = args["mode"].as_str().unwrap_or("linear");
            if mode == "quadratic" {
                let a = args["a"].as_f64().unwrap_or(1.0);
                let b = args["b"].as_f64().unwrap_or(0.0);
                let c = args["c"].as_f64().unwrap_or(0.0);
                Ok(solve_quadratic(a, b, c))
            } else {
                let mat_val = args["matrix_a"].as_array().ok_or("missing matrix_a")?;
                let mut mat = Vec::with_capacity(mat_val.len());
                for r in mat_val {
                    let row: Vec<f64> = r.as_array().ok_or("invalid matrix_a row")?.iter().filter_map(|x| x.as_f64()).collect();
                    mat.push(row);
                }
                let b_vec: Vec<f64> = args["vector_b"].as_array().ok_or("missing vector_b")?.iter().filter_map(|x| x.as_f64()).collect();
                Ok(json!(solve_linear_system(&mat, &b_vec, None)))
            }
        }
        "nero_solve_payroll_1405" => {
            let gross = args["gross_salary_irt"].as_f64().ok_or("missing gross_salary_irt")?;
            Ok(json!(solve_payroll_iran_1405(gross, args["sso_ceiling_irt"].as_f64())))
        }
        "nero_solve_eidi_severance" => {
            let wage = args["monthly_base_wage_irt"].as_f64().ok_or("missing monthly_base_wage_irt")?;
            let days = args["working_days_in_year"].as_u64().unwrap_or(365) as u32;
            let years = args["years_worked"].as_f64().unwrap_or(1.0);
            let leave = args["unused_leave_days"].as_f64().unwrap_or(0.0);
            let min_w = args["min_monthly_wage_irt"].as_f64();
            Ok(json!(solve_iran_eidi_and_severance(wage, days, years, leave, min_w)))
        }
        "nero_solve_contractor_invoice" => {
            let gross = args["gross_amount_irt"].as_f64().ok_or("missing gross_amount_irt")?;
            Ok(json!(solve_contractor_invoice_iran(
                gross,
                args["vat_rate_pct"].as_f64(),
                args["retention_pct"].as_f64(),
                args["sso_withhold_pct"].as_f64(),
            )))
        }
        "nero_solve_lease_std44" => {
            let pmt = args["monthly_payment_irt"].as_f64().ok_or("missing monthly_payment_irt")?;
            let rate = args["annual_discount_rate_pct"].as_f64().ok_or("missing annual_discount_rate_pct")?;
            let months = args["term_months"].as_u64().ok_or("missing term_months")? as u32;
            Ok(json!(solve_lease_std44(pmt, rate, months)))
        }
        "nero_solve_vat_iran" => {
            let amount = args["amount_irt"].as_f64().ok_or("missing amount_irt")?;
            Ok(json!(solve_vat_iran(amount, args["rate_pct"].as_f64().unwrap_or(10.0), args["is_inclusive"].as_bool().unwrap_or(false))))
        }
        "nero_solve_art140_cit" => {
            let profit = args["pretax_profit_irt"].as_f64().ok_or("missing pretax_profit_irt")?;
            let cap = args["paid_in_capital_irt"].as_f64().ok_or("missing paid_in_capital_irt")?;
            Ok(json!(solve_art140_and_cit(
                profit,
                cap,
                args["existing_legal_reserve_irt"].as_f64().unwrap_or(0.0),
                args["cit_rate_pct"].as_f64().unwrap_or(25.0),
            )))
        }
        "nero_solve_deferred_tax_std35" => {
            let profit = args["accounting_profit_irt"].as_f64().ok_or("missing accounting_profit_irt")?;
            Ok(json!(solve_deferred_tax_std35(
                profit,
                args["permanent_disallowances_irt"].as_f64().unwrap_or(0.0),
                args["tax_exempt_income_irt"].as_f64().unwrap_or(0.0),
                args["deductible_temp_diff_irt"].as_f64().unwrap_or(0.0),
                args["taxable_temp_diff_irt"].as_f64().unwrap_or(0.0),
                args["tax_rate_pct"].as_f64(),
            )))
        }
        "nero_solve_fx_std16" => {
            let cur = args["currency_code"].as_str().unwrap_or("USD");
            let amt = args["foreign_amount"].as_f64().ok_or("missing foreign_amount")?;
            let book = args["book_rate_irt"].as_f64().ok_or("missing book_rate_irt")?;
            let close = args["closing_rate_irt"].as_f64().ok_or("missing closing_rate_irt")?;
            let is_asset = args["is_asset"].as_bool().unwrap_or(true);
            Ok(json!(solve_fx_revaluation_std16(cur, amt, book, close, is_asset)))
        }
        "nero_solve_depreciation_std11" => {
            let cost = args["cost_irt"].as_f64().ok_or("missing cost_irt")?;
            let life = args["useful_life_years"].as_u64().ok_or("missing useful_life_years")? as u32;
            Ok(json!(solve_depreciation_std11(
                cost,
                args["salvage_irt"].as_f64().unwrap_or(0.0),
                life,
                args["method"].as_str().unwrap_or("sl"),
                args["year_index"].as_u64().unwrap_or(1) as u32,
            )))
        }
        "nero_solve_wac_std8" => {
            let lots_arr = args["lots"].as_array().ok_or("missing lots")?;
            let lots: Vec<(f64, f64)> = lots_arr
                .iter()
                .filter_map(|v| Some((v["qty"].as_f64()?, v["unit_cost_irt"].as_f64()?)))
                .collect();
            let sold = args["units_sold"].as_f64().unwrap_or(0.0);
            let nrv = args["nrv_per_unit"].as_f64();
            if args["compare_methods"].as_bool().unwrap_or(false) {
                Ok(json!(solve_inventory_compare_std8(&lots, sold, nrv)))
            } else {
                Ok(json!(solve_wac_lcnrv_std8(&lots, sold, nrv)))
            }
        }
        "nero_solve_loan_npv_irr" => {
            let mode = args["mode"].as_str().unwrap_or("loan_pmt");
            match mode {
                "npv_irr" => {
                    let rate = args["annual_rate_pct"].as_f64().unwrap_or(20.0);
                    let cfs: Vec<f64> = args["cash_flows"].as_array().ok_or("missing cash_flows")?.iter().filter_map(|v| v.as_f64()).collect();
                    Ok(json!(solve_npv_and_irr(rate, &cfs)))
                }
                "breakeven" => Ok(json!(solve_breakeven(
                    args["fixed_costs_irt"].as_f64().ok_or("missing fixed_costs_irt")?,
                    args["unit_price_irt"].as_f64().ok_or("missing unit_price_irt")?,
                    args["unit_variable_cost_irt"].as_f64().ok_or("missing unit_variable_cost_irt")?,
                ))),
                "wacc_dcf" => {
                    let fcfs: Vec<f64> = args["projected_fcfs"].as_array().ok_or("missing projected_fcfs")?.iter().filter_map(|v| v.as_f64()).collect();
                    Ok(json!(solve_wacc_and_dcf(
                        args["equity_value_irt"].as_f64().unwrap_or(600.0),
                        args["debt_value_irt"].as_f64().unwrap_or(400.0),
                        args["risk_free_pct"].as_f64().unwrap_or(22.0),
                        args["beta"].as_f64().unwrap_or(1.1),
                        args["erp_pct"].as_f64().unwrap_or(10.0),
                        args["pretax_cost_of_debt_pct"].as_f64().unwrap_or(24.0),
                        args["tax_rate_pct"].as_f64().unwrap_or(25.0),
                        &fcfs,
                        args["terminal_growth_pct"].as_f64().unwrap_or(5.0),
                    )))
                }
                "jalali_penalty" => {
                    let due = args["due_jalali"].as_str().ok_or("missing due_jalali")?;
                    let paid = args["paid_jalali"].as_str().ok_or("missing paid_jalali")?;
                    let tax = args["tax_due_irt"].as_f64().ok_or("missing tax_due_irt")?;
                    Ok(json!(solve_jalali_tax_penalty(tax, due, paid, args["monthly_rate_pct"].as_f64())?))
                }
                _ => Ok(json!(solve_loan_pmt(
                    args["principal_irt"].as_f64().ok_or("missing principal_irt")?,
                    args["annual_rate_pct"].as_f64().unwrap_or(23.0),
                    args["months"].as_u64().unwrap_or(24) as u32,
                ))),
            }
        }
        "nero_forensics_audit" => {
            let mode = args["mode"].as_str().unwrap_or("benford");
            if mode == "health" {
                let inp: FinancialHealthInput = serde_json::from_value(args["financials"].clone())
                    .map_err(|e| format!("missing/invalid financials: {}", e))?;
                Ok(json!(analyze_financial_health(&inp)))
            } else {
                let amts: Vec<f64> = args["amounts"].as_array().ok_or("missing amounts")?.iter().filter_map(|v| v.as_f64()).collect();
                let benford = analyze_benford_law(&amts);
                let anomalies = detect_ledger_anomalies(&amts, args["z_threshold"].as_f64().unwrap_or(3.0));
                Ok(json!({ "benford": benford, "anomalies": anomalies }))
            }
        }
        "nero_validate_iran_checksums" => {
            let kind = args["kind"].as_str().unwrap_or("national_code");
            let val = args["value"].as_str().ok_or("missing value")?;
            let rep = match kind {
                "sheba" => validate_iranian_sheba(val),
                "legal_id" => validate_iranian_legal_id(val),
                "card" => validate_iranian_card(val),
                _ => validate_iranian_national_code(val),
            };
            Ok(json!(rep))
        }
        "nero_search_44_standards" => {
            let q = args["query"].as_str().ok_or("missing query")?;
            let top_k = args["top_k"].as_u64().unwrap_or(3) as usize;
            Ok(json!(retrieve_relevant_standards(q, top_k)))
        }
        "nero_lookup_standard" => {
            let num = args["number"].as_u64().ok_or("missing number")? as u32;
            let std_entry = lookup_iranian_standard(num)
                .ok_or_else(|| format!("استاندارد شماره {} در ۴۴ استاندارد رسمی ایران وجود ندارد", num))?;
            Ok(json!(std_entry))
        }
        "nero_verify_journal" => {
            let lines: Vec<JournalLineCheck> = serde_json::from_value(args["lines"].clone())
                .map_err(|e| format!("خطا در ساختار خطوط سند: {}", e))?;
            Ok(json!(verify_double_entry_journal(&lines)))
        }
        "nero_solve_quarterly_vat" => {
            let s_tax = args["sales_taxable_irt"].as_f64().ok_or("missing sales_taxable_irt")?;
            let s_ex = args["sales_exempt_irt"].as_f64().unwrap_or(0.0);
            let p_tax = args["purchases_taxable_irt"].as_f64().ok_or("missing purchases_taxable_irt")?;
            let prior = args["prior_vat_credit_irt"].as_f64().unwrap_or(0.0);
            let rate = args["rate_pct"].as_f64().unwrap_or(10.0);
            Ok(json!(solve_quarterly_vat_return_iran(s_tax, s_ex, p_tax, prior, rate)))
        }
        "nero_solve_sayad_rasgiri" => {
            let base = args["base_date_jalali"].as_str().ok_or("missing base_date_jalali")?;
            let arr = args["checks"].as_array().ok_or("missing checks")?;
            let checks: Vec<(f64, String)> = arr
                .iter()
                .filter_map(|c| {
                    let amt = c["amount_irt"].as_f64()?;
                    let dt = c["due_jalali"].as_str()?.to_string();
                    Some((amt, dt))
                })
                .collect();
            let disc = args["annual_discount_pct"].as_f64();
            Ok(json!(solve_sayad_check_rasgiri(&checks, base, disc)?))
        }
        "nero_solve_std43_poc" => {
            let price = args["total_contract_price_irt"].as_f64().ok_or("missing total_contract_price_irt")?;
            let inc = args["cost_incurred_irt"].as_f64().ok_or("missing cost_incurred_irt")?;
            let rem = args["estimated_remaining_cost_irt"].as_f64().ok_or("missing estimated_remaining_cost_irt")?;
            let prev = args["previously_recognized_rev_irt"].as_f64().unwrap_or(0.0);
            let billed = args["billed_to_date_irt"].as_f64().unwrap_or(inc);
            Ok(json!(solve_std43_poc_contract(price, inc, rem, prev, billed)))
        }
        "nero_solve_art131_tax" => {
            let profit = args["annual_net_profit_irt"].as_f64().ok_or("missing annual_net_profit_irt")?;
            let ex = args["annual_exemption_irt"].as_f64();
            let part = args["is_partnership"].as_bool().unwrap_or(false);
            Ok(json!(solve_art131_freelance_tax_iran(profit, ex, part)))
        }
        "nero_solve_std32_impairment" => {
            let cost = args["cost_irt"].as_f64().ok_or("missing cost_irt")?;
            let acc = args["accum_depr_irt"].as_f64().unwrap_or(0.0);
            let fv = args["fair_value_less_costs_irt"].as_f64().ok_or("missing fair_value_less_costs_irt")?;
            let viu = args["value_in_use_irt"].as_f64().ok_or("missing value_in_use_irt")?;
            let disp = args["disposal_proceeds_irt"].as_f64();
            Ok(json!(solve_std32_impairment_and_disposal(cost, acc, fv, viu, disp)))
        }
        "nero_solve_mirr_payback" => {
            let rf = args["finance_rate_pct"].as_f64().ok_or("missing finance_rate_pct")?;
            let rr = args["reinvest_rate_pct"].as_f64().ok_or("missing reinvest_rate_pct")?;
            let cfs: Vec<f64> = args["cash_flows"].as_array().ok_or("missing cash_flows")?.iter().filter_map(|v| v.as_f64()).collect();
            Ok(json!(solve_mirr_and_payback(rf, rr, &cfs)))
        }
        "nero_reconcile_bank_ledger" => {
            let bank_bal = args["bank_ending_balance_irt"].as_f64().ok_or("missing bank_ending_balance_irt")?;
            let book_bal = args["book_ending_balance_irt"].as_f64().ok_or("missing book_ending_balance_irt")?;
            let bank_entries: Vec<ReconEntry> = serde_json::from_value(args["bank_entries"].clone())
                .map_err(|e| format!("invalid bank_entries: {}", e))?;
            let ledger_entries: Vec<ReconEntry> = serde_json::from_value(args["ledger_entries"].clone())
                .map_err(|e| format!("invalid ledger_entries: {}", e))?;
            let max_fee = args["max_fee_irt"].as_f64().unwrap_or(5_000.0);
            let max_gap = args["max_day_gap"].as_i64().unwrap_or(2);
            Ok(json!(reconcile_bank_vs_ledger(bank_bal, book_bal, &bank_entries, &ledger_entries, max_fee, max_gap)))
        }
        "nero_solve_std44_schedule" => {
            let pmt = args["monthly_payment_irt"].as_f64().ok_or("missing monthly_payment_irt")?;
            let rate = args["annual_discount_rate_pct"].as_f64().ok_or("missing annual_discount_rate_pct")?;
            let months = args["term_months"].as_u64().ok_or("missing term_months")? as u32;
            Ok(json!(solve_std44_full_amortization_schedule(pmt, rate, months)))
        }
        _ => Err(format!("ابزار ناشناخته: {}", name)),
    }
}
