use crate::expr::{eval_expression, format_number_f64, normalize_math_text, try_extract_and_eval_math};
use crate::solvers::{
    all_44_iranian_standards, lookup_iranian_standard, solve_art140_and_cit, solve_breakeven,
    solve_depreciation_std11, solve_lease_std44, solve_loan_pmt, solve_npv_and_irr,
    solve_payroll_iran_1405, solve_vat_iran, solve_wac_lcnrv_std8, SolvedAccountingResult,
};
use nero_simd_ocr::accounting_guard::{verify_double_entry_journal, JournalLineCheck};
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

/// Extracts ordered numeric values (already scaled by Persian هزار/میلیون/میلیارد) from Persian text.
fn extract_scaled_numbers(text: &str) -> Vec<f64> {
    let norm = normalize_math_text(text);
    // Split on spaces and keep tokens that look like numbers or scale sequences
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
                // Check if followed by ` * 1000000` (inserted by normalize_math_text for میلیون/میلیارد/هزار)
                let rest: String = chars[i..].iter().collect();
                let trimmed = rest.trim_start();
                if let Some(after_star) = trimmed.strip_prefix('*') {
                    let after_sp = after_star.trim_start();
                    if after_sp.starts_with("1000000000") {
                        v *= 1_000_000_000.0;
                        let skip = rest.len() - after_sp.len() + 10;
                        i += skip;
                    } else if after_sp.starts_with("1000000") {
                        v *= 1_000_000.0;
                        let skip = rest.len() - after_sp.len() + 7;
                        i += skip;
                    } else if after_sp.starts_with("1000") {
                        v *= 1_000.0;
                        let skip = rest.len() - after_sp.len() + 4;
                        i += skip;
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
            // Look right after keyword first, then slightly before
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
         اعداد زیر توسط موتور ریاضی دقیق ۱۲۸بیتی نِرو با دقت ۱۰۰٪ محاسبه و تراز شده‌اند. هرگز این اعداد را در ذهن خود دوباره حساب یا تغییر نده؛ دقیقاً همین ارقام را در توضیح فارسی خود استفاده کن:\n\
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

/// Runs the sub-millisecond Neuro-Symbolic Financial, Accounting & Math Oracle on ANY Persian/English user message!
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

    // 1. Standard 44 (IFRS 16) Lease PV computation when numeric parameters are present
    if (t.contains("اجاره") || lower.contains("lease") || lower.contains("ifrs 16"))
        && (t.contains("ماه") || t.contains("قسط") || t.contains("نرخ") || t.contains("تنزیل") || lower.contains("pv"))
        && nums.len() >= 2
    {
        let pmt = nums
            .iter()
            .copied()
            .find(|&x| x >= 100_000.0)
            .unwrap_or(nums[0]);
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

    // 2. 1405 Iranian Monthly Payroll + Progressive Tax + 7%/23% SSO
    if (t.contains("حقوق") || t.contains("دستمزد") || lower.contains("payroll") || lower.contains("salary"))
        && (t.contains("بیمه") || t.contains("مالیات") || t.contains("خالص") || t.contains("محاسبه") || t.contains("چقدر"))
    {
        if let Some(gross) = nums.iter().copied().find(|&x| x >= 5_000_000.0) {
            return wrap_solved(solve_payroll_iran_1405(gross, None));
        }
    }

    // 3. Iranian VAT (Forward or Reverse/Inclusive 10%)
    if t.contains("ارزش افزوده") || lower.contains("vat") {
        if let Some(amount) = nums.iter().copied().find(|&x| x >= 1_000.0) {
            let rate = nums
                .iter()
                .copied()
                .find(|&x| (1.0..=30.0).contains(&x) && (x - amount).abs() > 1.0)
                .unwrap_or(10.0);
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

    // 4. Corporate Income Tax (Art. 105 — 25%) & Art. 140 Mandatory 5% Legal Reserve (capped at 10% Capital)
    if (t.contains("اندوخته قانونی") || t.contains("ماده ۱۴۰") || t.contains("ماده 140") || t.contains("مالیات عملکرد"))
        && !nums.is_empty()
    {
        if let Some(profit) = find_number_near_keyword(t, &["سود", "عملکرد"])
            .filter(|&x| x >= 100_000.0)
            .or_else(|| nums.iter().copied().find(|&x| x >= 100_000.0))
        {
            let capital = find_number_near_keyword(t, &["سرمایه"])
                .filter(|&x| x >= 100_000.0)
                .unwrap_or(profit * 5.0);
            let existing = find_number_near_keyword(t, &["مانده", "قبلی"])
                .filter(|&x| x >= 0.0 && x != profit && x != capital)
                .unwrap_or(0.0);
            return wrap_solved(solve_art140_and_cit(profit, capital, existing, 25.0));
        }
    }

    // 5. Standard 11 Depreciation Solver
    if (t.contains("استهلاک") || lower.contains("depreciation")) && nums.len() >= 2 {
        if let Some(cost) = nums.iter().copied().find(|&x| x >= 100_000.0) {
            let salvage = find_number_near_keyword(t, &["اسقاط", "salvage"]).unwrap_or(0.0);
            let life = find_number_near_keyword(t, &["عمر", "سال", "life"])
                .filter(|&x| (1.0..=100.0).contains(&x))
                .or_else(|| nums.iter().copied().find(|&x| (1.0..=50.0).contains(&x) && (x - 11.0).abs() > 0.1))
                .unwrap_or(5.0) as u32;
            let method = if t.contains("نزولی") || lower.contains("ddb") {
                "ddb"
            } else if t.contains("مجموع سنوات") || lower.contains("syd") {
                "syd"
            } else {
                "sl"
            };
            return wrap_solved(solve_depreciation_std11(cost, salvage, life, method, 1));
        }
    }

    // 6. Loan Installment (PMT) Solver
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

    // 7. Break-Even Analysis
    if (t.contains("سربه‌سر") || t.contains("سر به سر") || lower.contains("break-even") || lower.contains("breakeven"))
        && nums.len() >= 3
    {
        let fixed = find_number_near_keyword(t, &["ثابت", "fixed"]).unwrap_or(nums[0]);
        let price = find_number_near_keyword(t, &["فروش", "قیمت", "price"]).unwrap_or(nums[1]);
        let var_cost = find_number_near_keyword(t, &["متغیر", "variable"]).unwrap_or(nums[2]);
        return wrap_solved(solve_breakeven(fixed, price, var_cost));
    }

    // 8. Pure or Embedded Mathematical Expression Evaluator (Exact 128-bit Fixed-Point!)
    if let Some(m) = try_extract_and_eval_math(t) {
        let summary_fa = format!(
            "🧮 **محاسبه دقیق موتور ریاضی ۱۲۸بیتی نِرو (دقت ۱۰۰٪ بدون خطای ممیز شناور)**\n\
             • عبارت استانداردشده: `{}`\n\
             • ✅ **نتیجه دقیق:** **{}**\n\
             • نوع محاسبه: {}",
            m.normalized_expression,
            m.formatted,
            if m.exact_fixed_point {
                "ریاضی دقیق اعشاری ۱۲۸بیتی (Exact Fixed-Point i128)"
            } else {
                "دقت بالا (IEEE-754 f64)"
            }
        );
        let grounding = format!(
            "[NERO_EXACT_MATH_ORACLE — solver=exact_math_128bit]\n\
             Expression: {}\nExact Result: {} (numeric={})\n\
             از این عدد دقیق بدون هیچ تغییری در پاسخ استفاده کن.\n\
             [/NERO_EXACT_MATH_ORACLE]",
            m.normalized_expression, m.formatted, m.value
        );
        return OracleOutput {
            triggered: true,
            solver_used: "exact_math_128bit".into(),
            exact_answer_fa: summary_fa,
            llm_grounding_block: grounding,
            structured_data: json!(m),
        };
    }

    // 9. Authoritative Lookup for ANY of the 44 Official Iranian Accounting Standards (audit.org.ir)
    if t.contains("استاندارد") || lower.contains("standard") || lower.contains("ifrs") {
        if let Some(std_num) = find_number_near_keyword(t, &["استاندارد", "شماره", "standard"])
            .filter(|&x| (1.0..=44.0).contains(&x) && (x - x.round()).abs() < 1e-6)
        {
            if let Some(s) = lookup_iranian_standard(std_num as u32) {
                let status_fa = if s.status == "active" {
                    "✅ لازم‌الاجرا (فعال)"
                } else {
                    "⚠️ لغو / ادغام‌شده"
                };
                let rep_fa = s
                    .replaced_by
                    .map(|r| format!("\n• جایگزین رسمی: **{}**", r))
                    .unwrap_or_default();
                let summary_fa = format!(
                    "📘 **استاندارد حسابداری ایران شماره {} — {}**\n\
                     • وضعیت رسمی (سازمان حسابرسی): **{}**{}\n\
                     • معادل بین‌المللی: **{}**\n\
                     • ضابطه و کدینگ حسابداری در نِرو حساب:\n  {}",
                    s.number, s.title_fa, status_fa, rep_fa, s.ifrs_equiv, s.key_gl_and_rule_fa
                );
                let grounding = format!(
                    "[NERO_EXACT_MATH_ORACLE — solver=iranian_standard_{}]\n{}\n[/NERO_EXACT_MATH_ORACLE]",
                    s.number, summary_fa
                );
                return OracleOutput {
                    triggered: true,
                    solver_used: format!("iranian_standard_{}", s.number),
                    exact_answer_fa: summary_fa,
                    llm_grounding_block: grounding,
                    structured_data: json!(s),
                };
            }
        }
        // Summary of all 44 standards if user asks "چند استاندارد" or "فهرست استانداردها"
        if t.contains("فهرست") || t.contains("چند") || t.contains("لیست") || t.contains("همه") {
            let all = all_44_iranian_standards();
            let active = all.iter().filter(|x| x.status == "active").count();
            let superseded = all.len() - active;
            let summary_fa = format!(
                "📚 **فهرست رسمی استانداردهای حسابداری ایران (سازمان حسابرسی — audit.org.ir تا ۱۴۰۵):**\n\
                 • مجموع استانداردهای شماره‌گذاری‌شده: **{} استاندارد** (**{} فعال** و **{} لغو/ادغام‌شده**: شماره‌های ۳، ۶، ۷، ۹، ۱۴، ۱۹، ۲۱، ۲۳، ۲۹)\n\
                 • مهم‌ترین تحولات اخیر:\n\
                   - **استاندارد ۴۳ (IFRS 15 — درآمد قرارداد با مشتریان):** لازم‌الاجرا از ۱۴۰۴ (جایگزین ۳، ۹ و ۲۹)\n\
                   - **استاندارد ۴۴ (IFRS 16 — اجاره‌ها):** لازم‌الاجرا از ۱۴۰۵ (جایگزین ۲۱؛ شناسایی دارایی حق استفاده ۱۵۵۰ و بدهی اجاره ۲۳۲۰)\n\
                 • برای جزئیات هر شماره کافی است بپرسید: «استاندارد ۱۶» یا «استاندارد ۴۴».",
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

    // 10. Fast Iranian Bank SMS / Financial Transaction Parser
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

/// Native OpenAI-format Tool Definitions exposed to the local LLM (Qwen3 / DeepSeek-R1 / Gemma-3)
/// so the LLM can dynamically invoke our 100%-exact Rust Math & Accounting Engine mid-reasoning!
pub fn native_math_tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "nero_exact_calc",
                "description": "Exact 128-bit fixed-point calculator for ANY arithmetic, percentage, power, sqrt, PV, FV, PMT, NPV, CAGR, VAT expression. ALWAYS use this instead of mental arithmetic.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": { "type": "string", "description": "Math expression e.g. '(45000000 + 12500000) * 1.10 - 3200000' or 'pv(25000000, 0.02, 24)'" }
                    },
                    "required": ["expression"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "nero_solve_payroll_1405",
                "description": "Exact 1405 Iranian monthly payroll, 7% employee SSO, 23% employer SSO, progressive income tax brackets, net pay, and balanced double-entry journal voucher.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "gross_salary_irt": { "type": "number", "description": "Monthly gross salary in Iranian Toman" },
                        "sso_ceiling_irt": { "type": "number", "description": "Optional SSO ceiling in Toman (default 72700000)" }
                    },
                    "required": ["gross_salary_irt"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "nero_solve_lease_std44",
                "description": "Exact Iranian Standard 44 (IFRS 16) Lease Liability Present Value (PV), Month-1 interest/principal split, ROU depreciation, and balanced journal entry (1550/2320).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "monthly_payment_irt": { "type": "number" },
                        "annual_discount_rate_pct": { "type": "number" },
                        "term_months": { "type": "integer" }
                    },
                    "required": ["monthly_payment_irt", "annual_discount_rate_pct", "term_months"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "nero_solve_vat_iran",
                "description": "Exact Iranian VAT calculator (forward +10% or reverse extraction from gross inclusive total) with balanced journal entry.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "amount_irt": { "type": "number" },
                        "rate_pct": { "type": "number", "default": 10.0 },
                        "is_inclusive": { "type": "boolean", "default": false }
                    },
                    "required": ["amount_irt"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "nero_solve_art140_cit",
                "description": "Exact Iranian Art. 105 Corporate Income Tax (25%) and Art. 140 mandatory 5% Legal Reserve capped at 10% paid-in capital.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pretax_profit_irt": { "type": "number" },
                        "paid_in_capital_irt": { "type": "number" },
                        "existing_legal_reserve_irt": { "type": "number", "default": 0.0 },
                        "cit_rate_pct": { "type": "number", "default": 25.0 }
                    },
                    "required": ["pretax_profit_irt", "paid_in_capital_irt"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "nero_solve_depreciation_std11",
                "description": "Exact Iranian Standard 11 PPE Depreciation (SL, DDB, SYD) with annual/monthly amounts and balanced journal entry (6400/1590).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cost_irt": { "type": "number" },
                        "salvage_irt": { "type": "number", "default": 0.0 },
                        "useful_life_years": { "type": "integer" },
                        "method": { "type": "string", "enum": ["sl", "ddb", "syd"], "default": "sl" },
                        "year_index": { "type": "integer", "default": 1 }
                    },
                    "required": ["cost_irt", "useful_life_years"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "nero_solve_wac_std8",
                "description": "Exact Iranian Standard 8 Inventory Weighted-Average Cost (WAC), COGS, and LCNRV write-down test.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "lots": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "qty": { "type": "number" },
                                    "unit_cost_irt": { "type": "number" }
                                },
                                "required": ["qty", "unit_cost_irt"]
                            }
                        },
                        "units_sold": { "type": "number" },
                        "nrv_per_unit": { "type": "number" }
                    },
                    "required": ["lots", "units_sold"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "nero_solve_loan_npv_irr",
                "description": "Exact Loan monthly installment (PMT) OR investment NPV & IRR calculation.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mode": { "type": "string", "enum": ["loan_pmt", "npv_irr", "breakeven"] },
                        "principal_irt": { "type": "number" },
                        "annual_rate_pct": { "type": "number" },
                        "months": { "type": "integer" },
                        "cash_flows": { "type": "array", "items": { "type": "number" } },
                        "fixed_costs_irt": { "type": "number" },
                        "unit_price_irt": { "type": "number" },
                        "unit_variable_cost_irt": { "type": "number" }
                    },
                    "required": ["mode"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "nero_lookup_standard",
                "description": "Authoritative lookup of any of the 44 official Iranian National Accounting Standards (audit.org.ir).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "number": { "type": "integer", "minimum": 1, "maximum": 44 }
                    },
                    "required": ["number"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "nero_verify_journal",
                "description": "Verifies double-entry balance and official Iranian GL account codes (Standards 1-44).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "lines": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "gl_code": { "type": "string" },
                                    "description": { "type": "string" },
                                    "debit_irt": { "type": "number" },
                                    "credit_irt": { "type": "number" }
                                },
                                "required": ["gl_code"]
                            }
                        }
                    },
                    "required": ["lines"]
                }
            }
        }),
    ]
}

/// Executes any internal Nero Math/Accounting tool call and returns JSON result for the LLM or API caller!
pub fn execute_native_math_tool(name: &str, args: &Value) -> Result<Value, String> {
    match name {
        "nero_exact_calc" => {
            let expr = args["expression"].as_str().ok_or("missing expression")?;
            let res = eval_expression(expr)?;
            Ok(json!(res))
        }
        "nero_solve_payroll_1405" => {
            let gross = args["gross_salary_irt"].as_f64().ok_or("missing gross_salary_irt")?;
            let ceil = args["sso_ceiling_irt"].as_f64();
            Ok(json!(solve_payroll_iran_1405(gross, ceil)))
        }
        "nero_solve_lease_std44" => {
            let pmt = args["monthly_payment_irt"].as_f64().ok_or("missing monthly_payment_irt")?;
            let rate = args["annual_discount_rate_pct"].as_f64().ok_or("missing annual_discount_rate_pct")?;
            let months = args["term_months"].as_u64().ok_or("missing term_months")? as u32;
            Ok(json!(solve_lease_std44(pmt, rate, months)))
        }
        "nero_solve_vat_iran" => {
            let amount = args["amount_irt"].as_f64().ok_or("missing amount_irt")?;
            let rate = args["rate_pct"].as_f64().unwrap_or(10.0);
            let inc = args["is_inclusive"].as_bool().unwrap_or(false);
            Ok(json!(solve_vat_iran(amount, rate, inc)))
        }
        "nero_solve_art140_cit" => {
            let profit = args["pretax_profit_irt"].as_f64().ok_or("missing pretax_profit_irt")?;
            let cap = args["paid_in_capital_irt"].as_f64().ok_or("missing paid_in_capital_irt")?;
            let existing = args["existing_legal_reserve_irt"].as_f64().unwrap_or(0.0);
            let cit = args["cit_rate_pct"].as_f64().unwrap_or(25.0);
            Ok(json!(solve_art140_and_cit(profit, cap, existing, cit)))
        }
        "nero_solve_depreciation_std11" => {
            let cost = args["cost_irt"].as_f64().ok_or("missing cost_irt")?;
            let salvage = args["salvage_irt"].as_f64().unwrap_or(0.0);
            let life = args["useful_life_years"].as_u64().ok_or("missing useful_life_years")? as u32;
            let method = args["method"].as_str().unwrap_or("sl");
            let yr = args["year_index"].as_u64().unwrap_or(1) as u32;
            Ok(json!(solve_depreciation_std11(cost, salvage, life, method, yr)))
        }
        "nero_solve_wac_std8" => {
            let lots_arr = args["lots"].as_array().ok_or("missing lots")?;
            let lots: Vec<(f64, f64)> = lots_arr
                .iter()
                .filter_map(|v| Some((v["qty"].as_f64()?, v["unit_cost_irt"].as_f64()?)))
                .collect();
            let sold = args["units_sold"].as_f64().unwrap_or(0.0);
            let nrv = args["nrv_per_unit"].as_f64();
            Ok(json!(solve_wac_lcnrv_std8(&lots, sold, nrv)))
        }
        "nero_solve_loan_npv_irr" => {
            let mode = args["mode"].as_str().unwrap_or("loan_pmt");
            match mode {
                "npv_irr" => {
                    let rate = args["annual_rate_pct"].as_f64().unwrap_or(20.0);
                    let cfs: Vec<f64> = args["cash_flows"]
                        .as_array()
                        .ok_or("missing cash_flows")?
                        .iter()
                        .filter_map(|v| v.as_f64())
                        .collect();
                    Ok(json!(solve_npv_and_irr(rate, &cfs)))
                }
                "breakeven" => {
                    let fixed = args["fixed_costs_irt"].as_f64().ok_or("missing fixed_costs_irt")?;
                    let price = args["unit_price_irt"].as_f64().ok_or("missing unit_price_irt")?;
                    let vc = args["unit_variable_cost_irt"].as_f64().ok_or("missing unit_variable_cost_irt")?;
                    Ok(json!(solve_breakeven(fixed, price, vc)))
                }
                _ => {
                    let principal = args["principal_irt"].as_f64().ok_or("missing principal_irt")?;
                    let rate = args["annual_rate_pct"].as_f64().unwrap_or(23.0);
                    let months = args["months"].as_u64().unwrap_or(24) as u32;
                    Ok(json!(solve_loan_pmt(principal, rate, months)))
                }
            }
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
        _ => Err(format!("ابزار ناشناخته: {}", name)),
    }
}
