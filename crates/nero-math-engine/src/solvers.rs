use crate::expr::format_number_f64;
use nero_simd_ocr::accounting_guard::{verify_double_entry_journal, JournalLineCheck, JournalVerificationResult};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolvedAccountingResult {
    pub solver_name: String,
    pub summary_fa: String,
    pub numbers: serde_json::Value,
    pub journal_lines: Vec<JournalLineCheck>,
    pub journal_verification: Option<JournalVerificationResult>,
}

fn finalize_with_journal(
    solver_name: &str,
    summary_fa: String,
    numbers: serde_json::Value,
    lines: Vec<JournalLineCheck>,
) -> SolvedAccountingResult {
    let verification = if lines.is_empty() {
        None
    } else {
        Some(verify_double_entry_journal(&lines))
    };
    SolvedAccountingResult {
        solver_name: solver_name.to_string(),
        summary_fa,
        numbers,
        journal_lines: lines,
        journal_verification: verification,
    }
}

/// 1. Exact Iranian VAT Calculator (default 10% — supports both exclusive & reverse/inclusive extraction!)
pub fn solve_vat_iran(amount_irt: f64, rate_pct: f64, is_inclusive: bool) -> SolvedAccountingResult {
    let rate = rate_pct / 100.0;
    let (base, vat, gross) = if is_inclusive {
        let base = (amount_irt / (1.0 + rate)).round();
        let vat = (amount_irt - base).round();
        (base, vat, amount_irt.round())
    } else {
        let base = amount_irt.round();
        let vat = (base * rate).round();
        (base, vat, (base + vat).round())
    };

    let lines = vec![
        JournalLineCheck {
            gl_code: "1010".into(),
            description: "دریافت وجه فروش (بانک / صندوق)".into(),
            debit_irt: gross,
            credit_irt: 0.0,
        },
        JournalLineCheck {
            gl_code: "4100".into(),
            description: "درآمد فروش کالا / خدمات".into(),
            debit_irt: 0.0,
            credit_irt: base,
        },
        JournalLineCheck {
            gl_code: "2140".into(),
            description: format!("مالیات بر ارزش افزوده پرداختنی ({:.1}٪)", rate_pct),
            debit_irt: 0.0,
            credit_irt: vat,
        },
    ];

    let mode_fa = if is_inclusive {
        "استخراج معکوس (مبلغ ورودی شامل مالیات ارزش افزوده بوده است)"
    } else {
        "محاسبه مستقیم (افزودن مالیات ارزش افزوده به اصل مبلغ)"
    };

    let summary_fa = format!(
        "📊 **محاسبه دقیق مالیات بر ارزش افزوده ({:.1}٪) — {}**\n\
         • اصل مبلغ (بدون مالیات): **{} تومان**\n\
         • مالیات بر ارزش افزوده (کد ۲۱۴۰): **{} تومان**\n\
         • جمع کل فاکتور با مالیات: **{} تومان**\n\
         • معادل ریالی جمع کل: **{} ریال**\n\n\
         📒 **سند دوطرفه پیشنهادی فروش (۱۰۰٪ تراز):**\n\
         • بدهکار بانک/صندوق (۱۰۱۰): {} تومان\n\
         • بستانکار درآمد فروش (۴۱۰۰): {} تومان\n\
         • بستانکار ارزش افزوده پرداختنی (۲۱۴۰): {} تومان",
        rate_pct,
        mode_fa,
        format_number_f64(base),
        format_number_f64(vat),
        format_number_f64(gross),
        format_number_f64(gross * 10.0),
        format_number_f64(gross),
        format_number_f64(base),
        format_number_f64(vat),
    );

    finalize_with_journal(
        "iran_vat",
        summary_fa,
        serde_json::json!({
            "rate_pct": rate_pct,
            "is_inclusive": is_inclusive,
            "base_irt": base,
            "vat_irt": vat,
            "gross_irt": gross,
            "gross_rial": gross * 10.0
        }),
        lines,
    )
}

/// 2. Exact Iranian 1405 Monthly Payroll, Progressive Income Tax & SSO Insurance (7% + 23%) Solver
pub fn solve_payroll_iran_1405(
    gross_salary_irt: f64,
    sso_ceiling_irt: Option<f64>,
) -> SolvedAccountingResult {
    // Default 1405 legal SSO ceiling (~7x base monthly salary ≈ 72,700,000 IRT; configurable)
    let ceiling = sso_ceiling_irt.unwrap_or(72_700_000.0);
    let insurable = gross_salary_irt.min(ceiling).max(0.0);

    let emp_sso = (insurable * 0.07).round();
    let employer_sso = (insurable * 0.20).round();
    let unemployment_sso = (insurable * 0.03).round();
    let total_employer_sso = employer_sso + unemployment_sso;
    let total_sso_payable = emp_sso + total_employer_sso;

    // 1405 Iranian Progressive Monthly Salary Tax Brackets (in Toman):
    // 0 .. 24,000,000 -> 0%
    // 24,000,000 .. 30,000,000 -> 10%
    // 30,000,000 .. 38,000,000 -> 15%
    // 38,000,000 .. 50,000,000 -> 20%
    // > 50,000,000 -> 30%
    // Note: 2/7 of employee SSO (insurance deduction under Art. 137) is exempt from taxable base,
    // or standard gross bracket calculation — we compute exact brackets cleanly on taxable income.
    let taxable_base = (gross_salary_irt - (emp_sso * (2.0 / 7.0)).round()).max(0.0);
    let brackets: [(f64, f64, f64); 5] = [
        (0.0, 24_000_000.0, 0.00),
        (24_000_000.0, 30_000_000.0, 0.10),
        (30_000_000.0, 38_000_000.0, 0.15),
        (38_000_000.0, 50_000_000.0, 0.20),
        (50_000_000.0, f64::INFINITY, 0.30),
    ];

    let mut total_tax = 0.0;
    let mut bracket_lines = Vec::new();
    for (lo, hi, rate) in brackets {
        if taxable_base > lo {
            let slice = (taxable_base.min(hi) - lo).max(0.0);
            let tax_part = (slice * rate).round();
            total_tax += tax_part;
            if slice > 0.0 {
                bracket_lines.push(format!(
                    "  ◦ پله {} تا {} تومان ({:.0}٪): {} تومان",
                    format_number_f64(lo),
                    if hi.is_finite() { format_number_f64(hi) } else { "بالاتر".into() },
                    rate * 100.0,
                    format_number_f64(tax_part)
                ));
            }
        }
    }

    let net_pay = (gross_salary_irt - emp_sso - total_tax).round();
    let total_employer_cost = (gross_salary_irt + total_employer_sso).round();
    let monthly_severance_reserve = (gross_salary_irt / 12.0).round(); // Standard 33: 1/12th monthly accrual

    let lines = vec![
        JournalLineCheck {
            gl_code: "6300".into(),
            description: "هزینه حقوق و دستمزد (ناخالص)".into(),
            debit_irt: gross_salary_irt.round(),
            credit_irt: 0.0,
        },
        JournalLineCheck {
            gl_code: "6310".into(),
            description: "هزینه بیمه سهم کارفرما (۲۳٪)".into(),
            debit_irt: total_employer_sso,
            credit_irt: 0.0,
        },
        JournalLineCheck {
            gl_code: "2120".into(),
            description: "بیمه تأمین اجتماعی پرداختنی (۳۰٪ کل = ۷٪ پرسنل + ۲۳٪ کارفرما)".into(),
            debit_irt: 0.0,
            credit_irt: total_sso_payable,
        },
        JournalLineCheck {
            gl_code: "2130".into(),
            description: "مالیات حقوق پرداختنی (پلکانی ۱۴۰۵)".into(),
            debit_irt: 0.0,
            credit_irt: total_tax,
        },
        JournalLineCheck {
            gl_code: "1010".into(),
            description: "پرداخت خالص حقوق به پرسنل (بانک)".into(),
            debit_irt: 0.0,
            credit_irt: net_pay,
        },
    ];

    let summary_fa = format!(
        "💼 **محاسبه دقیق حقوق، بیمه و مالیات پلکانی (الگوی ۱۴۰۵ ایران)**\n\
         • حقوق ناخالص ماهانه: **{} تومان**\n\
         • بیمه سهم کارمند (۷٪ تا سقف بیمه): **{} تومان**\n\
         • بیمه سهم کارفرما (۲۰٪ + ۳٪ بیکاری = ۲۳٪): **{} تومان** (جمع لیست بیمه ۳۰٪: {} تومان)\n\
         • درآمد مشمول مالیات (با کسر دو هفتم بیمه ماده ۱۳۷): **{} تومان**\n\
         • مالیات حقوق پلکانی:\n{}\n\
         • جمع مالیات حقوق: **{} تومان**\n\
         • ✅ **خالص پرداختی به پرسنل:** **{} تومان**\n\
         • 🏢 **بهای تمام‌شده کل برای کارفرما (ناخالص + ۲۳٪ بیمه):** **{} تومان**\n\
         • 📌 ذخیره ماهانه سنوات (استاندارد ۳۳ — یک‌دوازدهم): **{} تومان**\n\n\
         📒 **سند حسابداری دوطرفه حقوق و دستمزد (۱۰۰٪ تراز):**\n\
         • بدهکار ۶۳۰۰ (هزینه حقوق): {} | بدهکار ۶۳۱۰ (بیمه کارفرما): {}\n\
         • بستانکار ۲۱۲۰ (بیمه پرداختنی): {} | بستانکار ۲۱۳۰ (مالیات حقوق): {} | بستانکار ۱۰۱۰ (خالص پرداختی): {}",
        format_number_f64(gross_salary_irt),
        format_number_f64(emp_sso),
        format_number_f64(total_employer_sso),
        format_number_f64(total_sso_payable),
        format_number_f64(taxable_base),
        bracket_lines.join("\n"),
        format_number_f64(total_tax),
        format_number_f64(net_pay),
        format_number_f64(total_employer_cost),
        format_number_f64(monthly_severance_reserve),
        format_number_f64(gross_salary_irt.round()),
        format_number_f64(total_employer_sso),
        format_number_f64(total_sso_payable),
        format_number_f64(total_tax),
        format_number_f64(net_pay),
    );

    finalize_with_journal(
        "iran_payroll_1405",
        summary_fa,
        serde_json::json!({
            "gross_salary_irt": gross_salary_irt.round(),
            "employee_sso_7pct_irt": emp_sso,
            "employer_sso_23pct_irt": total_employer_sso,
            "total_sso_30pct_irt": total_sso_payable,
            "taxable_base_irt": taxable_base,
            "income_tax_irt": total_tax,
            "net_pay_irt": net_pay,
            "total_employer_cost_irt": total_employer_cost,
            "monthly_severance_std33_irt": monthly_severance_reserve
        }),
        lines,
    )
}

/// 3. Exact Standard 44 (IFRS 16 — effective 1405) Lease Liability PV & Amortization Schedule Solver
pub fn solve_lease_std44(
    monthly_payment_irt: f64,
    annual_discount_rate_pct: f64,
    term_months: u32,
) -> SolvedAccountingResult {
    let n = term_months.max(1) as f64;
    let r_m = (annual_discount_rate_pct / 100.0) / 12.0;
    let pv = if r_m.abs() < 1e-12 {
        (monthly_payment_irt * n).round()
    } else {
        (monthly_payment_irt * (1.0 - (1.0 + r_m).powf(-n)) / r_m).round()
    };

    let total_payments = (monthly_payment_irt * n).round();
    let total_interest = (total_payments - pv).max(0.0).round();
    let month1_interest = (pv * r_m).round();
    let month1_principal = (monthly_payment_irt - month1_interest).round();
    let monthly_rou_depr = (pv / n).round();

    let lines = vec![
        JournalLineCheck {
            gl_code: "1550".into(),
            description: format!("دارایی حق استفاده اجاره — استاندارد ۴۴ ({} ماه، نرخ {:.1}٪)", term_months, annual_discount_rate_pct),
            debit_irt: pv,
            credit_irt: 0.0,
        },
        JournalLineCheck {
            gl_code: "2320".into(),
            description: "بدهی اجاره بلندمدت (ارزش فعلی اقساط — IFRS 16)".into(),
            debit_irt: 0.0,
            credit_irt: pv,
        },
    ];

    let summary_fa = format!(
        "🏢 **محاسبه دقیق اجاره مطابق استاندارد ۴۴ ایران (IFRS 16 — لازم‌الاجرا از ۱۴۰۵)**\n\
         • قسط اجاره ماهانه (PMT): **{} تومان** | مدت: **{} ماه** | نرخ تنزیل سالانه: **{:.2}٪** (ماهانه {:.4}٪)\n\
         • ✅ **ارزش فعلی بدهی اجاره و دارایی حق استفاده (PV):** **{} تومان**\n\
         • مجموع پرداختی‌های اسمی کل دوره: **{} تومان**\n\
         • کل هزینه مالی (بهره ضمنی دوره): **{} تومان**\n\
         • تفکیک قسط ماه اول ← هزینه بهره (کد ۶۲۱۰): **{} تومان** | کاهش اصل بدهی (کد ۲۳۲۰): **{} تومان**\n\
         • استهلاک ماهانه دارایی حق استفاده (خط مستقیم — ۶۴۰۰/۱۵۵۹): **{} تومان**\n\n\
         📒 **سند شناسایی اولیه روز قرارداد (۱۰۰٪ تراز):**\n\
         • بدهکار دارایی حق استفاده اجاره (۱۵۵۰): {} تومان\n\
         • بستانکار بدهی اجاره (۲۳۲۰): {} تومان",
        format_number_f64(monthly_payment_irt),
        term_months,
        annual_discount_rate_pct,
        r_m * 100.0,
        format_number_f64(pv),
        format_number_f64(total_payments),
        format_number_f64(total_interest),
        format_number_f64(month1_interest),
        format_number_f64(month1_principal),
        format_number_f64(monthly_rou_depr),
        format_number_f64(pv),
        format_number_f64(pv),
    );

    finalize_with_journal(
        "iran_std44_lease",
        summary_fa,
        serde_json::json!({
            "monthly_payment_irt": monthly_payment_irt,
            "annual_rate_pct": annual_discount_rate_pct,
            "term_months": term_months,
            "present_value_irt": pv,
            "total_payments_irt": total_payments,
            "total_interest_irt": total_interest,
            "month1_interest_irt": month1_interest,
            "month1_principal_irt": month1_principal,
            "monthly_rou_depreciation_irt": monthly_rou_depr
        }),
        lines,
    )
}

/// 4. Exact Standard 11 PPE Depreciation Solver (Straight-Line, Double-Declining Balance, SYD)
pub fn solve_depreciation_std11(
    cost_irt: f64,
    salvage_irt: f64,
    useful_life_years: u32,
    method: &str,
    year_index: u32,
) -> SolvedAccountingResult {
    let life = useful_life_years.max(1);
    let yr = year_index.clamp(1, life);
    let depreciable = (cost_irt - salvage_irt).max(0.0);

    let (annual_depr, accum_depr, method_fa) = match method.to_ascii_lowercase().as_str() {
        "ddb" | "declining" | "نزولی" => {
            let rate = 2.0 / (life as f64);
            let mut bv = cost_irt;
            let mut cur_d = 0.0;
            let mut acc = 0.0;
            for _ in 1..=yr {
                let d = (bv * rate).min((bv - salvage_irt).max(0.0)).round();
                cur_d = d;
                acc += d;
                bv -= d;
            }
            (cur_d, acc, "نزولی مضاعف (DDB)")
        }
        "syd" | "مجموع سنوات" => {
            let sum_years = (life * (life + 1) / 2) as f64;
            let mut cur_d = 0.0;
            let mut acc = 0.0;
            for y in 1..=yr {
                let rem = (life - y + 1) as f64;
                let d = (depreciable * rem / sum_years).round();
                cur_d = d;
                acc += d;
            }
            (cur_d, acc.min(depreciable), "مجموع سنوات (SYD)")
        }
        _ => {
            let d = (depreciable / (life as f64)).round();
            let acc = (d * (yr as f64)).min(depreciable);
            (d, acc, "خط مستقیم (Straight-Line)")
        }
    };

    let monthly_depr = (annual_depr / 12.0).round();
    let net_book_value = (cost_irt - accum_depr).max(salvage_irt).round();

    let lines = vec![
        JournalLineCheck {
            gl_code: "6400".into(),
            description: format!("هزینه استهلاک سال {} ({})", yr, method_fa),
            debit_irt: annual_depr,
            credit_irt: 0.0,
        },
        JournalLineCheck {
            gl_code: "1590".into(),
            description: "استهلاک انباشته دارایی‌های ثابت مشهود (استاندارد ۱۱)".into(),
            debit_irt: 0.0,
            credit_irt: annual_depr,
        },
    ];

    let summary_fa = format!(
        "🏭 **محاسبه دقیق استهلاک دارایی ثابت — استاندارد ۱۱ ایران ({})**\n\
         • بهای تمام‌شده: **{} تومان** | ارزش اسقاط: **{} تومان** | عمر مفید: **{} سال** (سال {})\n\
         • ✅ **هزینه استهلاک سال {}:** **{} تومان** (ماهانه: **{} تومان**)\n\
         • استهلاک انباشته تا پایان سال {}: **{} تومان**\n\
         • ارزش دفتری خالص (NBV): **{} تومان**\n\n\
         📒 **سند استهلاک سال {} (۱۰۰٪ تراز):**\n\
         • بدهکار هزینه استهلاک (۶۴۰۰): {} تومان | بستانکار استهلاک انباشته (۱۵۹۰): {} تومان",
        method_fa,
        format_number_f64(cost_irt),
        format_number_f64(salvage_irt),
        life,
        yr,
        yr,
        format_number_f64(annual_depr),
        format_number_f64(monthly_depr),
        yr,
        format_number_f64(accum_depr),
        format_number_f64(net_book_value),
        yr,
        format_number_f64(annual_depr),
        format_number_f64(annual_depr),
    );

    finalize_with_journal(
        "iran_std11_depreciation",
        summary_fa,
        serde_json::json!({
            "method": method_fa,
            "cost_irt": cost_irt,
            "salvage_irt": salvage_irt,
            "useful_life_years": life,
            "year_index": yr,
            "annual_depreciation_irt": annual_depr,
            "monthly_depreciation_irt": monthly_depr,
            "accumulated_depreciation_irt": accum_depr,
            "net_book_value_irt": net_book_value
        }),
        lines,
    )
}

/// 5. Exact Standard 8 Inventory WAC + LCNRV Write-Down Solver
pub fn solve_wac_lcnrv_std8(
    lots: &[(f64, f64)], // (quantity, unit_cost_irt)
    units_sold: f64,
    nrv_per_unit: Option<f64>,
) -> SolvedAccountingResult {
    let total_qty: f64 = lots.iter().map(|(q, _)| *q).sum();
    let total_cost: f64 = lots.iter().map(|(q, c)| q * c).sum();
    let wac = if total_qty > 0.0 { total_cost / total_qty } else { 0.0 };
    let sold = units_sold.clamp(0.0, total_qty);
    let ending_qty = (total_qty - sold).max(0.0);
    let cogs = (sold * wac).round();
    let ending_cost = (ending_qty * wac).round();

    let (write_down, ending_carrying) = if let Some(nrv) = nrv_per_unit {
        if nrv < wac && ending_qty > 0.0 {
            let wd = ((wac - nrv) * ending_qty).round();
            (wd, (ending_cost - wd).max(0.0))
        } else {
            (0.0, ending_cost)
        }
    } else {
        (0.0, ending_cost)
    };

    let mut lines = Vec::new();
    if cogs > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "5100".into(),
            description: "بهای تمام‌شده کالای فروش‌رفته (میانگین موزون — استاندارد ۸)".into(),
            debit_irt: cogs,
            credit_irt: 0.0,
        });
        lines.push(JournalLineCheck {
            gl_code: "1300".into(),
            description: "کاهش موجودی کالا بابت فروش".into(),
            debit_irt: 0.0,
            credit_irt: cogs,
        });
    }
    if write_down > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "6450".into(),
            description: "زیان کاهش ارزش موجودی کالا به خالص ارزش فروش (LCNRV — استاندارد ۸)".into(),
            debit_irt: write_down,
            credit_irt: 0.0,
        });
        lines.push(JournalLineCheck {
            gl_code: "1390".into(),
            description: "ذخیره کاهش ارزش موجودی کالا".into(),
            debit_irt: 0.0,
            credit_irt: write_down,
        });
    }

    let summary_fa = format!(
        "📦 **محاسبه دقیق موجودی کالا (میانگین موزون WAC و آزمون LCNRV — استاندارد ۸ ایران)**\n\
         • جمع کل موجودی آماده فروش: **{} عدد** به بهای کل **{} تومان**\n\
         • ✅ **بهای تمام‌شده هر واحد (WAC):** **{} تومان**\n\
         • کالای فروش‌رفته ({} عدد) ← COGS (کد ۵۱۰۰): **{} تومان**\n\
         • موجودی پایان‌دوره ({} عدد) ← بهای تمام‌شده: **{} تومان**\n\
         • آزمون کاهش ارزش (LCNRV): {}",
        format_number_f64(total_qty),
        format_number_f64(total_cost),
        format_number_f64(wac),
        format_number_f64(sold),
        format_number_f64(cogs),
        format_number_f64(ending_qty),
        format_number_f64(ending_cost),
        if write_down > 0.0 {
            format!(
                "⚠️ **کاهش ارزش شناسایی شد: {} تومان** (بدهکار ۶۴۵۰ / بستانکار ۱۳۹۰) ← ارزش دفتری نهایی موجودی: **{} تومان**",
                format_number_f64(write_down),
                format_number_f64(ending_carrying)
            )
        } else {
            "✅ بدون نیاز به ذخیره کاهش ارزش (NRV بالاتر یا مساوی بهای تمام‌شده است)".into()
        }
    );

    finalize_with_journal(
        "iran_std8_inventory_wac",
        summary_fa,
        serde_json::json!({
            "total_qty": total_qty,
            "total_cost_irt": total_cost.round(),
            "wac_unit_cost_irt": wac,
            "units_sold": sold,
            "cogs_irt": cogs,
            "ending_qty": ending_qty,
            "ending_cost_irt": ending_cost,
            "lcnrv_write_down_irt": write_down,
            "ending_carrying_amount_irt": ending_carrying
        }),
        lines,
    )
}

/// 6. Exact Art. 105 Corporate Income Tax (25%) + Art. 140 Commercial Code Mandatory 5% Legal Reserve (capped at 10% Capital!)
pub fn solve_art140_and_cit(
    pretax_profit_irt: f64,
    paid_in_capital_irt: f64,
    existing_legal_reserve_irt: f64,
    cit_rate_pct: f64,
) -> SolvedAccountingResult {
    let pretax = pretax_profit_irt.max(0.0).round();
    let cit = (pretax * (cit_rate_pct / 100.0)).round();
    let net_profit = (pretax - cit).max(0.0).round();

    let cap_10pct = (paid_in_capital_irt * 0.10).round();
    let remaining_cap = (cap_10pct - existing_legal_reserve_irt).max(0.0).round();
    let raw_5pct = (net_profit * 0.05).round();
    let legal_reserve_addition = raw_5pct.min(remaining_cap);
    let new_legal_reserve = existing_legal_reserve_irt + legal_reserve_addition;
    let distributable_profit = (net_profit - legal_reserve_addition).max(0.0).round();

    let mut lines = Vec::new();
    if cit > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "6500".into(),
            description: format!("هزینه مالیات عملکرد شرکت‌ها (ماده ۱۰۵ — {:.0}٪)", cit_rate_pct),
            debit_irt: cit,
            credit_irt: 0.0,
        });
        lines.push(JournalLineCheck {
            gl_code: "2150".into(),
            description: "ذخیره مالیات عملکرد پرداختنی (استاندارد ۳۵)".into(),
            debit_irt: 0.0,
            credit_irt: cit,
        });
    }
    if legal_reserve_addition > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "3200".into(),
            description: "تخصیص ۵٪ اندوخته قانونی از سود خالص (ماده ۱۴۰ قانون تجارت)".into(),
            debit_irt: legal_reserve_addition,
            credit_irt: 0.0,
        });
        lines.push(JournalLineCheck {
            gl_code: "3150".into(),
            description: "اندوخته قانونی".into(),
            debit_irt: 0.0,
            credit_irt: legal_reserve_addition,
        });
    }

    let summary_fa = format!(
        "🏛️ **محاسبه دقیق مالیات عملکرد (ماده ۱۰۵) و اندوخته قانونی (ماده ۱۴۰ قانون تجارت)**\n\
         • سود قبل از کسر مالیات: **{} تومان**\n\
         • مالیات عملکرد شرکت ({:.0}٪ — کد ۶۵۰۰/۲۱۵۰): **{} تومان**\n\
         • ✅ **سود خالص پس از کسر مالیات:** **{} تومان**\n\
         • سقف قانونی ۱۰٪ سرمایه ثبت‌شده ({} تومان): **{} تومان** (مانده فعلی اندوخته: {} تومان)\n\
         • ✅ **تخصیص اندوخته قانونی امسال (۵٪ تا سقف ۱۰٪ سرمایه — ۳۲۰۰/۳۱۵۰):** **{} تومان**\n\
         • مانده جدید اندوخته قانونی: **{} تومان**\n\
         • 💰 **سود خالص قابل تقسیم / قابل انتقال به سود انباشته:** **{} تومان**",
        format_number_f64(pretax),
        cit_rate_pct,
        format_number_f64(cit),
        format_number_f64(net_profit),
        format_number_f64(paid_in_capital_irt),
        format_number_f64(cap_10pct),
        format_number_f64(existing_legal_reserve_irt),
        format_number_f64(legal_reserve_addition),
        format_number_f64(new_legal_reserve),
        format_number_f64(distributable_profit),
    );

    finalize_with_journal(
        "iran_cit_art140",
        summary_fa,
        serde_json::json!({
            "pretax_profit_irt": pretax,
            "cit_rate_pct": cit_rate_pct,
            "corporate_tax_irt": cit,
            "net_profit_irt": net_profit,
            "legal_reserve_cap_10pct_irt": cap_10pct,
            "legal_reserve_addition_irt": legal_reserve_addition,
            "new_legal_reserve_irt": new_legal_reserve,
            "distributable_profit_irt": distributable_profit
        }),
        lines,
    )
}

/// 7. Exact Loan Installment (PMT), Total Interest & Amortization Breakdown
pub fn solve_loan_pmt(principal_irt: f64, annual_rate_pct: f64, months: u32) -> SolvedAccountingResult {
    let n = months.max(1) as f64;
    let r = (annual_rate_pct / 100.0) / 12.0;
    let pmt = if r.abs() < 1e-12 {
        (principal_irt / n).round()
    } else {
        let f = (1.0 + r).powf(n);
        (principal_irt * r * f / (f - 1.0)).round()
    };
    let total_repayment = (pmt * n).round();
    let total_interest = (total_repayment - principal_irt).max(0.0).round();
    let month1_interest = (principal_irt * r).round();
    let month1_principal = (pmt - month1_interest).round();
    let ear_pct = ((1.0 + r).powf(12.0) - 1.0) * 100.0;

    let summary_fa = format!(
        "🏦 **محاسبه دقیق اقساط وام و تسهیلات بانکی (فرمول استاندارد PMT)**\n\
         • مبلغ اصل وام: **{} تومان** | نرخ سود سالانه: **{:.2}٪** | مدت بازپرداخت: **{} ماه**\n\
         • ✅ **مبلغ هر قسط ماهانه:** **{} تومان**\n\
         • جمع کل بازپرداختی: **{} تومان**\n\
         • کل سود پرداختی تسهیلات: **{} تومان**\n\
         • نرخ مؤثر سالانه (EAR): **{:.2}٪**\n\
         • تفکیک قسط اول ← اصل وام: **{} تومان** | سود ماه اول: **{} تومان**",
        format_number_f64(principal_irt),
        annual_rate_pct,
        months,
        format_number_f64(pmt),
        format_number_f64(total_repayment),
        format_number_f64(total_interest),
        ear_pct,
        format_number_f64(month1_principal),
        format_number_f64(month1_interest),
    );

    finalize_with_journal(
        "loan_pmt",
        summary_fa,
        serde_json::json!({
            "principal_irt": principal_irt.round(),
            "annual_rate_pct": annual_rate_pct,
            "months": months,
            "monthly_pmt_irt": pmt,
            "total_repayment_irt": total_repayment,
            "total_interest_irt": total_interest,
            "effective_annual_rate_pct": ear_pct,
            "month1_principal_irt": month1_principal,
            "month1_interest_irt": month1_interest
        }),
        Vec::new(),
    )
}

/// 8. Exact NPV & Newton-Raphson + Bisection IRR Solver (accurate to 1e-8)
pub fn solve_npv_and_irr(discount_rate_pct: f64, cash_flows: &[f64]) -> SolvedAccountingResult {
    let r = discount_rate_pct / 100.0;
    let npv_at = |rate: f64| -> f64 {
        cash_flows
            .iter()
            .enumerate()
            .map(|(t, &cf)| cf / (1.0 + rate).powi(t as i32))
            .sum()
    };
    let npv = npv_at(r);

    // Compute IRR via Newton-Raphson with safe bisection fallback
    let irr: Option<f64> = if cash_flows.len() >= 2
        && cash_flows.iter().any(|&x| x < 0.0)
        && cash_flows.iter().any(|&x| x > 0.0)
    {
        let mut guess = 0.15f64;
        let mut converged = false;
        for _ in 0..80 {
            let f = npv_at(guess);
            if f.abs() < 1e-7 {
                converged = true;
                break;
            }
            let df: f64 = cash_flows
                .iter()
                .enumerate()
                .skip(1)
                .map(|(t, &cf)| -(t as f64) * cf / (1.0 + guess).powi((t + 1) as i32))
                .sum();
            if df.abs() < 1e-12 {
                break;
            }
            let next = guess - f / df;
            if next <= -0.99 || next > 100.0 || !next.is_finite() {
                break;
            }
            if (next - guess).abs() < 1e-9 {
                guess = next;
                converged = true;
                break;
            }
            guess = next;
        }
        if converged {
            Some(guess * 100.0)
        } else {
            // Safe bisection in [-0.95, 10.0]
            let (mut lo, mut hi) = (-0.95f64, 10.0f64);
            let flo = npv_at(lo);
            if flo * npv_at(hi) <= 0.0 {
                for _ in 0..100 {
                    let mid = 0.5 * (lo + hi);
                    let fmid = npv_at(mid);
                    if fmid.abs() < 1e-7 || (hi - lo) < 1e-9 {
                        lo = mid;
                        break;
                    }
                    if flo * fmid <= 0.0 {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                Some(lo * 100.0)
            } else {
                None
            }
        }
    } else {
        None
    };

    let irr_str = irr
        .map(|x| format!("{:.2}٪", x))
        .unwrap_or_else(|| "تعریف‌نشده (نیاز به حداقل یک جریان منفی و یک جریان مثبت)".into());

    let summary_fa = format!(
        "📈 **تحلیل سرمایه‌گذاری دقیق (NPV و نرخ بازده داخلی IRR)**\n\
         • نرخ تنزیل: **{:.2}٪** | تعداد دوره‌ها: **{}**\n\
         • ✅ **ارزش فعلی خالص (NPV):** **{} تومان** ({})\n\
         • ✅ **نرخ بازده داخلی (IRR):** **{}**",
        discount_rate_pct,
        cash_flows.len(),
        format_number_f64(npv),
        if npv >= 0.0 { "پروژه از نظر مالی توجیه‌پذیر است" } else { "پروژه در این نرخ تنزیل زیان‌ده است" },
        irr_str,
    );

    finalize_with_journal(
        "npv_irr",
        summary_fa,
        serde_json::json!({
            "discount_rate_pct": discount_rate_pct,
            "npv_irt": npv.round(),
            "irr_pct": irr
        }),
        Vec::new(),
    )
}

/// 9. Exact Break-Even Point Solver
pub fn solve_breakeven(
    fixed_costs_irt: f64,
    unit_price_irt: f64,
    unit_variable_cost_irt: f64,
) -> SolvedAccountingResult {
    let cm = unit_price_irt - unit_variable_cost_irt;
    if cm <= 0.0 {
        return finalize_with_journal(
            "breakeven",
            "⚠️ حاشیه فروش هر واحد منفی یا صفر است (قیمت فروش باید بیشتر از هزینه متغیر واحد باشد).".to_string(),
            serde_json::json!({ "error": "non_positive_contribution_margin" }),
            Vec::new(),
        );
    }
    let cm_ratio = cm / unit_price_irt;
    let be_units = (fixed_costs_irt / cm).ceil();
    let be_revenue = (fixed_costs_irt / cm_ratio).round();

    let summary_fa = format!(
        "⚖️ **محاسبه دقیق نقطه سر‌به‌سر (Break-Even Analysis)**\n\
         • هزینه ثابت دوره: **{} تومان** | قیمت فروش واحد: **{} تومان** | هزینه متغیر واحد: **{} تومان**\n\
         • حاشیه فروش هر واحد (CM): **{} تومان** ({:.2}٪)\n\
         • ✅ **نقطه سر‌به‌سر تعدادی:** **{} واحد**\n\
         • ✅ **نقطه سر‌به‌سر ریالی/تومانی (فروش لازم):** **{} تومان**",
        format_number_f64(fixed_costs_irt),
        format_number_f64(unit_price_irt),
        format_number_f64(unit_variable_cost_irt),
        format_number_f64(cm),
        cm_ratio * 100.0,
        format_number_f64(be_units),
        format_number_f64(be_revenue),
    );

    finalize_with_journal(
        "breakeven",
        summary_fa,
        serde_json::json!({
            "contribution_margin_unit_irt": cm,
            "contribution_margin_ratio_pct": cm_ratio * 100.0,
            "breakeven_units": be_units,
            "breakeven_revenue_irt": be_revenue
        }),
        Vec::new(),
    )
}

/// 10. Exact Iranian Labor Law Year-End Eidi (عیدی ۶۰ روز با سقف قانونی ۹۰ روز حداقل مزد), Severance (سنوات — ماده ۲۴), & Unused Leave Buyout
pub fn solve_iran_eidi_and_severance(
    monthly_base_wage_irt: f64,
    working_days_in_year: u32,
    years_worked: f64,
    unused_leave_days: f64,
    min_monthly_wage_irt: Option<f64>,
) -> SolvedAccountingResult {
    // 1405 default base statutory monthly wage baseline ~ 10,390,000 IRT (configurable)
    let min_wage = min_monthly_wage_irt.unwrap_or(10_390_000.0);
    let cap_full_year = (min_wage * 3.0).round(); // Maximum legal Eidi = 3x monthly statutory base wage
    let floor_full_year = (min_wage * 2.0).round(); // Minimum = 2x monthly statutory base wage
    let days = (working_days_in_year.min(365)) as f64;
    let raw_full_year_eidi = (monthly_base_wage_irt * 2.0).clamp(floor_full_year, cap_full_year);
    let gross_eidi = (raw_full_year_eidi * (days / 365.0)).round();

    // Eidi Tax Exemption (Art. 91 Direct Tax Law): annual exemption equal to 1 monthly tax-exempt threshold (~24M IRT in 1405)
    let eidi_tax_exempt = 24_000_000.0;
    let eidi_tax = ((gross_eidi - eidi_tax_exempt).max(0.0) * 0.10).round();
    let net_eidi = (gross_eidi - eidi_tax).round();

    // Art. 24 Labor Law / Std 33: 1 month last base wage per year (100% tax-exempt!)
    let severance = (monthly_base_wage_irt * years_worked.max(0.0)).round();
    // Unused leave buyout: (monthly_base_wage / 30) * days (up to 9 days/year statutory)
    let leave_buyout = ((monthly_base_wage_irt / 30.0) * unused_leave_days.max(0.0)).round();
    let total_net_payable = (net_eidi + severance + leave_buyout).round();

    let mut lines = Vec::new();
    if gross_eidi + leave_buyout > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "6300".into(),
            description: format!("هزینه عیدی و پاداش ({} روز) و بازخرید مرخصی", working_days_in_year),
            debit_irt: gross_eidi + leave_buyout,
            credit_irt: 0.0,
        });
    }
    if severance > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "6320".into(),
            description: format!("هزینه/تسویه مزایای پایان خدمت — سنوات ({:.2} سال — ماده ۲۴ قانون کار)", years_worked),
            debit_irt: severance,
            credit_irt: 0.0,
        });
    }
    if eidi_tax > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "2130".into(),
            description: "مالیات تکلیفی عیدی (مازاد معافیت ۲۴ میلیونی ماده ۹۱ ق.م.م)".into(),
            debit_irt: 0.0,
            credit_irt: eidi_tax,
        });
    }
    lines.push(JournalLineCheck {
        gl_code: "1010".into(),
        description: "پرداخت خالص عیدی، سنوات و مرخصی به پرسنل".into(),
        debit_irt: 0.0,
        credit_irt: total_net_payable,
    });

    let summary_fa = format!(
        "🎁 **محاسبه دقیق عیدی، سنوات پایان خدمت (ماده ۲۴) و بازخرید مرخصی (قانون کار ایران)**\n\
         • مزد مبنای ماهانه: **{} تومان** | کارکرد سال جاری: **{} روز** | سابقه کل: **{:.2} سال**\n\
         • سقف قانونی عیدی سال کامل (۳ برابر پایه وزارت کار): **{} تومان**\n\
         • عیدی ناخالص ({} روز): **{} تومان** | مالیات عیدی: **{} تومان** | ✅ **عیدی خالص:** **{} تومان**\n\
         • ✅ **سنوات پایان خدمت (معاف از مالیات و بیمه):** **{} تومان**\n\
         • بازخرید {:.1} روز مرخصی استفاده‌نشده: **{} تومان**\n\
         • 💰 **جمع خالص قابل پرداخت:** **{} تومان**",
        format_number_f64(monthly_base_wage_irt),
        working_days_in_year,
        years_worked,
        format_number_f64(cap_full_year),
        working_days_in_year,
        format_number_f64(gross_eidi),
        format_number_f64(eidi_tax),
        format_number_f64(net_eidi),
        format_number_f64(severance),
        unused_leave_days,
        format_number_f64(leave_buyout),
        format_number_f64(total_net_payable),
    );

    finalize_with_journal(
        "iran_eidi_severance",
        summary_fa,
        serde_json::json!({
            "gross_eidi_irt": gross_eidi,
            "eidi_tax_irt": eidi_tax,
            "net_eidi_irt": net_eidi,
            "eidi_cap_irt": cap_full_year,
            "severance_irt": severance,
            "leave_buyout_irt": leave_buyout,
            "total_net_payable_irt": total_net_payable
        }),
        lines,
    )
}

/// 11. Exact Iranian Contractor Progress Invoice (`صورت‌وضعیت پیمانکاری`):
/// VAT + 10% Performance Retention (`سپرده حسن انجام کار — 2180`) + 5% Art. 38 SSO Retention (`سپرده بیمه — 2190`)!
pub fn solve_contractor_invoice_iran(
    gross_amount_irt: f64,
    vat_rate_pct: Option<f64>,
    retention_pct: Option<f64>,
    sso_withhold_pct: Option<f64>,
) -> SolvedAccountingResult {
    let vr = vat_rate_pct.unwrap_or(10.0);
    let rr = retention_pct.unwrap_or(10.0);
    let sr = sso_withhold_pct.unwrap_or(5.0);

    let gross = gross_amount_irt.round();
    let vat = (gross * (vr / 100.0)).round();
    let retention = (gross * (rr / 100.0)).round();
    let sso_withhold = (gross * (sr / 100.0)).round();
    let total_with_vat = (gross + vat).round();
    let net_payable = (total_with_vat - retention - sso_withhold).round();

    let lines = vec![
        JournalLineCheck {
            gl_code: "6100".into(),
            description: "هزینه / دارایی در جریان پیمانکاری (صورت‌وضعیت ناخالص)".into(),
            debit_irt: gross,
            credit_irt: 0.0,
        },
        JournalLineCheck {
            gl_code: "1200".into(),
            description: format!("اعتبار مالیات بر ارزش افزوده خرید / پیمانکاری ({:.1}٪)", vr),
            debit_irt: vat,
            credit_irt: 0.0,
        },
        JournalLineCheck {
            gl_code: "2180".into(),
            description: format!("سپرده حسن انجام کار پیمانکار ({:.1}٪ ناخالص)", rr),
            debit_irt: 0.0,
            credit_irt: retention,
        },
        JournalLineCheck {
            gl_code: "2190".into(),
            description: format!("سپرده بیمه تأمین اجتماعی ماده ۳۸ ({:.1}٪ ناخالص)", sr),
            debit_irt: 0.0,
            credit_irt: sso_withhold,
        },
        JournalLineCheck {
            gl_code: "1010".into(),
            description: "پرداخت خالص صورت‌وضعیت به پیمانکار".into(),
            debit_irt: 0.0,
            credit_irt: net_payable,
        },
    ];

    let summary_fa = format!(
        "🏗️ **محاسبه دقیق کسورات و خالص صورت‌وضعیت پیمانکاری ایران (ماده ۳۸ تأمین اجتماعی)**\n\
         • مبلغ ناخالص کارکرد صورت‌وضعیت: **{} تومان**\n\
         • (+) مالیات بر ارزش افزوده ({:.1}٪): **{} تومان** ← جمع با ارزش افزوده: **{} تومان**\n\
         • (-) کسور سپرده حسن انجام کار ({:.1}٪ — کد ۲۱۸۰): **{} تومان**\n\
         • (-) کسور سپرده بیمه ماده ۳۸ ({:.1}٪ — کد ۲۱۹۰): **{} تومان** *(تبصره: آزادسازی پس از ارائه مفاصاحساب بیمه ۷.۸٪ مکانیکی / ۱۶.۶۷٪ غیرمکانیکی)*\n\
         • ✅ **خالص قابل پرداخت نقدی به پیمانکار:** **{} تومان**\n\n\
         📒 **سند حسابداری کارفرما (۱۰۰٪ تراز):**\n\
         • بدهکار ۶۱۰۰ (کارکرد): {} | بدهکار ۱۲۰۰ (ارزش افزوده خرید): {}\n\
         • بستانکار ۲۱۸۰ (حسن انجام کار): {} | بستانکار ۲۱۹۰ (سپرده بیمه): {} | بستانکار ۱۰۱۰ (پرداختی خالص): {}",
        format_number_f64(gross),
        vr,
        format_number_f64(vat),
        format_number_f64(total_with_vat),
        rr,
        format_number_f64(retention),
        sr,
        format_number_f64(sso_withhold),
        format_number_f64(net_payable),
        format_number_f64(gross),
        format_number_f64(vat),
        format_number_f64(retention),
        format_number_f64(sso_withhold),
        format_number_f64(net_payable),
    );

    finalize_with_journal(
        "iran_contractor_invoice",
        summary_fa,
        serde_json::json!({
            "gross_irt": gross,
            "vat_irt": vat,
            "total_with_vat_irt": total_with_vat,
            "retention_irt": retention,
            "sso_withhold_5pct_irt": sso_withhold,
            "net_payable_irt": net_payable
        }),
        lines,
    )
}

/// 12. Exact Standard 35 (IAS 12) Book-to-Tax Reconciliation + Deferred Tax Asset (1650) & Liability (2350)
pub fn solve_deferred_tax_std35(
    accounting_profit_irt: f64,
    permanent_disallowances_irt: f64,
    tax_exempt_income_irt: f64,
    deductible_temp_diff_irt: f64,
    taxable_temp_diff_irt: f64,
    tax_rate_pct: Option<f64>,
) -> SolvedAccountingResult {
    let rate_pct = tax_rate_pct.unwrap_or(25.0);
    let r = rate_pct / 100.0;
    let taxable_income = (accounting_profit_irt + permanent_disallowances_irt - tax_exempt_income_irt
        + deductible_temp_diff_irt
        - taxable_temp_diff_irt)
        .max(0.0)
        .round();
    let current_tax = (taxable_income * r).round();
    let dta = (deductible_temp_diff_irt.max(0.0) * r).round();
    let dtl = (taxable_temp_diff_irt.max(0.0) * r).round();
    let net_tax_expense = (current_tax + dtl - dta).round();
    let etr = if accounting_profit_irt > 1.0 {
        (net_tax_expense / accounting_profit_irt) * 100.0
    } else {
        0.0
    };

    let mut lines = Vec::new();
    let total_dr = current_tax + dtl;
    let total_cr = current_tax + dtl;
    let _ = (total_dr, total_cr);
    // Clean two-block journal: Current Tax (`6500 / 2150`) + Net Deferred Tax (`1650 / 2350 / 6500`)
    if current_tax > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "6500".into(),
            description: format!("هزینه مالیات بر درآمد جاری ({:.0}٪ درآمد مشمول مالیات)", rate_pct),
            debit_irt: current_tax,
            credit_irt: 0.0,
        });
        lines.push(JournalLineCheck {
            gl_code: "2150".into(),
            description: "مالیات بر درآمد پرداختنی (ماده ۱۰۵)".into(),
            debit_irt: 0.0,
            credit_irt: current_tax,
        });
    }
    if dta > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "1650".into(),
            description: "دارایی مالیاتی انتقالی (تفاوت موقتی کاهنده — استاندارد ۳۵)".into(),
            debit_irt: dta,
            credit_irt: 0.0,
        });
        lines.push(JournalLineCheck {
            gl_code: "6500".into(),
            description: "تعدیل کاهشی هزینه مالیات از محل DTA".into(),
            debit_irt: 0.0,
            credit_irt: dta,
        });
    }
    if dtl > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "6500".into(),
            description: "هزینه مالیات انتقالی (تفاوت موقتی فزاینده — استاندارد ۳۵)".into(),
            debit_irt: dtl,
            credit_irt: 0.0,
        });
        lines.push(JournalLineCheck {
            gl_code: "2350".into(),
            description: "بدهی مالیاتی انتقالی (DTL — استاندارد ۳۵)".into(),
            debit_irt: 0.0,
            credit_irt: dtl,
        });
    }

    let summary_fa = format!(
        "🧾 **محاسبه دقیق مالیات جاری و انتقالی — استاندارد ۳۵ ایران (IAS 12)**\n\
         • سود حسابداری قبل از مالیات: **{} تومان**\n\
         • (+) هزینه‌های غیرقابل‌قبول مالیاتی (ماده ۱۴۸): **{} تومان** | (-) درآمدهای معاف: **{} تومان**\n\
         • تفاوت‌های موقتی کاهنده (ذخایر/استهلاک مازاد): **{} تومان** ← **دارایی مالیاتی انتقالی (DTA — ۱۶۵۰): {} تومان**\n\
         • تفاوت‌های موقتی فزاینده (تجدید ارزیابی/استهلاک شتابان): **{} تومان** ← **بدهی مالیاتی انتقالی (DTL — ۲۳۵۰): {} تومان**\n\
         • ✅ **درآمد مشمول مالیات قطعی:** **{} تومان**\n\
         • ✅ **مالیات جاری (۲۱۵۰):** **{} تومان** | **خالص هزینه مالیات صورت سود و زیان:** **{} تومان** (نرخ مؤثر ETR: **{:.2}٪**)",
        format_number_f64(accounting_profit_irt),
        format_number_f64(permanent_disallowances_irt),
        format_number_f64(tax_exempt_income_irt),
        format_number_f64(deductible_temp_diff_irt),
        format_number_f64(dta),
        format_number_f64(taxable_temp_diff_irt),
        format_number_f64(dtl),
        format_number_f64(taxable_income),
        format_number_f64(current_tax),
        format_number_f64(net_tax_expense),
        etr,
    );

    finalize_with_journal(
        "iran_std35_deferred_tax",
        summary_fa,
        serde_json::json!({
            "taxable_income_irt": taxable_income,
            "current_tax_irt": current_tax,
            "dta_1650_irt": dta,
            "dtl_2350_irt": dtl,
            "net_tax_expense_irt": net_tax_expense,
            "effective_tax_rate_pct": (etr * 100.0).round() / 100.0
        }),
        lines,
    )
}

/// 13. Exact Standard 16 (Revised 1400 / IAS 21) Foreign Currency Revaluation Solver
pub fn solve_fx_revaluation_std16(
    currency_code: &str,
    foreign_amount: f64,
    book_rate_irt: f64,
    closing_rate_irt: f64,
    is_asset: bool,
) -> SolvedAccountingResult {
    let book_irt = (foreign_amount * book_rate_irt).round();
    let closing_irt = (foreign_amount * closing_rate_irt).round();
    let diff = closing_irt - book_irt;
    let gain = if is_asset { diff > 0.0 } else { diff < 0.0 };
    let abs_diff = diff.abs().round();
    let item_gl = if is_asset { "1110" } else { "2100" };

    let mut lines = Vec::new();
    if abs_diff > 0.0 {
        if is_asset {
            if gain {
                lines.push(JournalLineCheck { gl_code: item_gl.into(), description: format!("تعدیل افزایشی دارایی/مطالبات {} در نرخ {}", currency_code, format_number_f64(closing_rate_irt)), debit_irt: abs_diff, credit_irt: 0.0 });
                lines.push(JournalLineCheck { gl_code: "4310".into(), description: "سود ناشی از تسعیر ارز (استاندارد ۱۶ — تجدیدنظرشده ۱۴۰۰)".into(), debit_irt: 0.0, credit_irt: abs_diff });
            } else {
                lines.push(JournalLineCheck { gl_code: "6420".into(), description: "زیان ناشی از تسعیر ارز (استاندارد ۱۶ — تجدیدنظرشده ۱۴۰۰)".into(), debit_irt: abs_diff, credit_irt: 0.0 });
                lines.push(JournalLineCheck { gl_code: item_gl.into(), description: format!("تعدیل کاهشی دارایی/مطالبات {}", currency_code), debit_irt: 0.0, credit_irt: abs_diff });
            }
        } else if gain {
            lines.push(JournalLineCheck { gl_code: item_gl.into(), description: format!("کاهش بدهی ارزی {} بابت افت نرخ ارز", currency_code), debit_irt: abs_diff, credit_irt: 0.0 });
            lines.push(JournalLineCheck { gl_code: "4310".into(), description: "سود ناشی از تسعیر ارز (استاندارد ۱۶)".into(), debit_irt: 0.0, credit_irt: abs_diff });
        } else {
            lines.push(JournalLineCheck { gl_code: "6420".into(), description: "زیان ناشی از تسعیر ارز بابت افزایش بدهی ارزی (استاندارد ۱۶)".into(), debit_irt: abs_diff, credit_irt: 0.0 });
            lines.push(JournalLineCheck { gl_code: item_gl.into(), description: format!("افزایش بدهی ارزی {}", currency_code), debit_irt: 0.0, credit_irt: abs_diff });
        }
    }

    let summary_fa = format!(
        "💱 **محاسبه دقیق تسعیر ارز پایان دوره — استاندارد ۱۶ ایران (تجدیدنظرشده ۱۴۰۰)**\n\
         • قلم پولی ({}): **{} {}** | نرخ دفتری: **{} تومان** ← ارزش دفتری: **{} تومان**\n\
         • نرخ تسعیر پایان دوره: **{} تومان** ← ارزش تجدیدشده: **{} تومان**\n\
         • ✅ **نتیجه تسعیر:** **{} به مبلغ {} تومان** ({})",
        if is_asset { "دارایی / مطالبات ارزی" } else { "بدهی ارزی" },
        format_number_f64(foreign_amount),
        currency_code,
        format_number_f64(book_rate_irt),
        format_number_f64(book_irt),
        format_number_f64(closing_rate_irt),
        format_number_f64(closing_irt),
        if gain { "سود تسعیر ارز (کد ۴۳۱۰)" } else { "زیان تسعیر ارز (کد ۶۴۲۰)" },
        format_number_f64(abs_diff),
        if abs_diff == 0.0 { "بدون تغییر نرخ" } else { "سند دوطرفه تراز صادر شد" }
    );

    finalize_with_journal(
        "iran_std16_fx",
        summary_fa,
        serde_json::json!({
            "currency": currency_code,
            "foreign_amount": foreign_amount,
            "book_value_irt": book_irt,
            "closing_value_irt": closing_irt,
            "is_gain": gain,
            "fx_diff_irt": abs_diff
        }),
        lines,
    )
}

/// 14. Side-by-Side FIFO vs WAC vs LIFO (noting LIFO prohibition under Iranian Std 8!) + Tax Impact
pub fn solve_inventory_compare_std8(
    lots: &[(f64, f64)],
    units_sold: f64,
    nrv_per_unit: Option<f64>,
) -> SolvedAccountingResult {
    let wac_res = solve_wac_lcnrv_std8(lots, units_sold, nrv_per_unit);
    let total_qty: f64 = lots.iter().map(|(q, _)| *q).sum();
    let total_cost: f64 = lots.iter().map(|(q, c)| q * c).sum();
    let sold = units_sold.clamp(0.0, total_qty);

    let mut rem_fifo = sold;
    let mut cogs_fifo = 0.0f64;
    for &(q, c) in lots {
        if rem_fifo <= 0.0 { break; }
        let take = q.min(rem_fifo);
        cogs_fifo += take * c;
        rem_fifo -= take;
    }
    cogs_fifo = cogs_fifo.round();
    let end_fifo = (total_cost - cogs_fifo).round();

    let mut rem_lifo = sold;
    let mut cogs_lifo = 0.0f64;
    for &(q, c) in lots.iter().rev() {
        if rem_lifo <= 0.0 { break; }
        let take = q.min(rem_lifo);
        cogs_lifo += take * c;
        rem_lifo -= take;
    }
    cogs_lifo = cogs_lifo.round();
    let end_lifo = (total_cost - cogs_lifo).round();

    let cogs_wac = wac_res.numbers["cogs_irt"].as_f64().unwrap_or(0.0);
    let end_wac = wac_res.numbers["ending_cost_irt"].as_f64().unwrap_or(0.0);
    let tax_diff_fifo_vs_wac = ((cogs_wac - cogs_fifo) * 0.25).round();

    let summary_fa = format!(
        "📦 **مقایسه کامل روش‌های ارزیابی موجودی کالا — استاندارد ۸ ایران (فروش {} واحد)**\n\
         • **FIFO (اولین صادره از اولین وارده — مجاز در ایران):** COGS = **{} تومان** | موجودی پایان دوره = **{} تومان**\n\
         • **میانگین موزون WAC (مجاز و پیشنهادی در ایران):** COGS = **{} تومان** | موجودی پایان دوره = **{} تومان**\n\
         • **LIFO (⛔ طبق استاندارد ۸ ایران و IAS 2 ممنوع است! صرفاً تحلیلی):** COGS = {} تومان | پایان دوره = {} تومان\n\
         • اثر تفاوت مالیاتی WAC نسبت به FIFO (با نرخ ۲۵٪): **{} تومان**",
        format_number_f64(sold),
        format_number_f64(cogs_fifo),
        format_number_f64(end_fifo),
        format_number_f64(cogs_wac),
        format_number_f64(end_wac),
        format_number_f64(cogs_lifo),
        format_number_f64(end_lifo),
        format_number_f64(tax_diff_fifo_vs_wac),
    );

    finalize_with_journal(
        "iran_std8_fifo_wac_compare",
        summary_fa,
        serde_json::json!({
            "fifo_cogs_irt": cogs_fifo,
            "fifo_ending_irt": end_fifo,
            "wac_cogs_irt": cogs_wac,
            "wac_ending_irt": end_wac,
            "lifo_cogs_irt_prohibited": cogs_lifo,
            "tax_diff_wac_vs_fifo_irt": tax_diff_fifo_vs_wac
        }),
        wac_res.journal_lines,
    )
}

/// 15. Full Corporate Valuation: CAPM Cost of Equity + WACC + Multi-Year DCF + Terminal Value
pub fn solve_wacc_and_dcf(
    equity_value_irt: f64,
    debt_value_irt: f64,
    risk_free_pct: f64,
    beta: f64,
    erp_pct: f64,
    pretax_cost_of_debt_pct: f64,
    tax_rate_pct: f64,
    projected_fcfs: &[f64],
    terminal_growth_pct: f64,
) -> SolvedAccountingResult {
    let re_pct = risk_free_pct + beta * erp_pct;
    let rd_after_tax_pct = pretax_cost_of_debt_pct * (1.0 - tax_rate_pct / 100.0);
    let total_v = (equity_value_irt + debt_value_irt).max(1.0);
    let w_e = equity_value_irt / total_v;
    let w_d = debt_value_irt / total_v;
    let wacc_pct = w_e * re_pct + w_d * rd_after_tax_pct;
    let wacc = (wacc_pct / 100.0).max(0.01);
    let g = (terminal_growth_pct / 100.0).min(wacc - 0.005);

    let mut pv_fcfs = 0.0f64;
    for (i, &fcf) in projected_fcfs.iter().enumerate() {
        let t = (i + 1) as i32;
        pv_fcfs += fcf / (1.0 + wacc).powi(t);
    }
    let last_fcf = projected_fcfs.last().copied().unwrap_or(0.0);
    let n = projected_fcfs.len().max(1) as i32;
    let terminal_value = last_fcf * (1.0 + g) / (wacc - g);
    let pv_terminal = terminal_value / (1.0 + wacc).powi(n);
    let enterprise_value = (pv_fcfs + pv_terminal).round();
    let implied_equity_value = (enterprise_value - debt_value_irt).round();

    let summary_fa = format!(
        "💎 **ارزش‌گذاری پیشرفته شرکت (CAPM + WACC + تنزیل جریانات نقدی آزاد DCF)**\n\
         • نرخ بازده مورد انتظار سهامداران (CAPM): **{:.2}٪** | هزینه بدهی پس از کسر سپر مالیاتی: **{:.2}٪**\n\
         • ✅ **میانگین موزون هزینه سرمایه (WACC):** **{:.2}٪**\n\
         • ارزش فعلی جریانات نقدی آزاد ({} سال): **{} تومان**\n\
         • ارزش فعلی ارزش پایانی (Gordon Growth با g={:.1}٪): **{} تومان**\n\
         • ✅ **ارزش کل شرکت (Enterprise Value):** **{} تومان**\n\
         • ✅ **ارزش ذاتی حقوق صاحبان سهام (EV - Debt):** **{} تومان**",
        re_pct,
        rd_after_tax_pct,
        wacc_pct,
        projected_fcfs.len(),
        format_number_f64(pv_fcfs.round()),
        terminal_growth_pct,
        format_number_f64(pv_terminal.round()),
        format_number_f64(enterprise_value),
        format_number_f64(implied_equity_value),
    );

    finalize_with_journal(
        "wacc_dcf_valuation",
        summary_fa,
        serde_json::json!({
            "cost_of_equity_capm_pct": (re_pct * 100.0).round() / 100.0,
            "after_tax_debt_cost_pct": (rd_after_tax_pct * 100.0).round() / 100.0,
            "wacc_pct": (wacc_pct * 100.0).round() / 100.0,
            "pv_fcfs_irt": pv_fcfs.round(),
            "pv_terminal_value_irt": pv_terminal.round(),
            "enterprise_value_irt": enterprise_value,
            "implied_equity_value_irt": implied_equity_value
        }),
        Vec::new(),
    )
}

/// Complete Authoritative Catalog of ALL 44 Official Iranian National Accounting Standards (audit.org.ir — 1405)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IranianStandardEntry {
    pub number: u32,
    pub title_fa: &'static str,
    pub status: &'static str, // "active" | "superseded"
    pub replaced_by: Option<&'static str>,
    pub ifrs_equiv: &'static str,
    pub key_gl_and_rule_fa: &'static str,
}

pub fn all_44_iranian_standards() -> Vec<IranianStandardEntry> {
    vec![
        IranianStandardEntry { number: 1, title_fa: "نحوه ارائه صورت‌های مالی (تجدیدنظرشده ۱۳۹۷)", status: "active", replaced_by: None, ifrs_equiv: "IAS 1", key_gl_and_rule_fa: "شامل ترازنامه، سود و زیان جامع، تغییرات حقوق مالکانه، جریان‌های نقدی و یادداشت‌ها؛ استانداردهای ۶ و ۱۴ در این استاندارد ادغام شده‌اند." },
        IranianStandardEntry { number: 2, title_fa: "صورت جریان‌های نقدی (تجدیدنظرشده ۱۳۹۷)", status: "active", replaced_by: None, ifrs_equiv: "IAS 7", key_gl_and_rule_fa: "طبقه‌بندی جریان نقد به ۳ بخش عملیاتی، سرمایه‌گذاری و تأمین مالی (سرفصل‌های ۱۰۱۰ و ۱۰۲۰)." },
        IranianStandardEntry { number: 3, title_fa: "درآمد عملیاتی", status: "superseded", replaced_by: Some("استاندارد ۴۳ (لازم‌الاجرا از ۱۴۰۴)"), ifrs_equiv: "IAS 18 (لغوشده)", key_gl_and_rule_fa: "از ۱ فروردین ۱۴۰۴ لغو و با استاندارد ۴۳ (IFRS 15) جایگزین شده است." },
        IranianStandardEntry { number: 4, title_fa: "ذخایر، بدهی‌های احتمالی و دارایی‌های احتمالی", status: "active", replaced_by: None, ifrs_equiv: "IAS 37", key_gl_and_rule_fa: "شناسایی ذخیره در صورت وجود تعهد فعلی، محتمل بودن خروج منافع و برآورد قابل اتکا (کد ۲۲۱۰)." },
        IranianStandardEntry { number: 5, title_fa: "رویدادهای بعد از تاریخ ترازنامه", status: "active", replaced_by: None, ifrs_equiv: "IAS 10", key_gl_and_rule_fa: "تفکیک رویدادهای تعدیلی (مستلزم اصلاح صورت‌های مالی) از غیرتعدیلی (افشا در یادداشت‌ها)." },
        IranianStandardEntry { number: 6, title_fa: "گزارش عملکرد مالی", status: "superseded", replaced_by: Some("ادغام‌شده در استاندارد ۱ (تجدیدنظرشده ۱۳۹۷)"), ifrs_equiv: "IAS 1", key_gl_and_rule_fa: "الزامات آن در استاندارد شماره ۱ (تجدیدنظرشده ۱۳۹۷) ادغام شده است." },
        IranianStandardEntry { number: 7, title_fa: "حسابداری مخارج تحقیق و توسعه", status: "superseded", replaced_by: Some("ادغام‌شده در استاندارد ۱۷ (دارایی‌های نامشهود)"), ifrs_equiv: "IAS 38", key_gl_and_rule_fa: "مخارج تحقیق هزینه دوره و مخارج توسعه در صورت احراز شرایط ۶گانه در استاندارد ۱۷ سرمایه‌ای می‌شود." },
        IranianStandardEntry { number: 8, title_fa: "حسابداری موجودی مواد و کالا", status: "active", replaced_by: None, ifrs_equiv: "IAS 2", key_gl_and_rule_fa: "اندازه‌گیری به اقل بهای تمام‌شده (FIFO یا میانگین موزون WAC — کد ۱۳۰۰/۵۱۰۰) و خالص ارزش فروش (LCNRV — کد ۶۴۵۰/۱۳۹۰)." },
        IranianStandardEntry { number: 9, title_fa: "حسابداری پیمان‌های بلندمدت", status: "superseded", replaced_by: Some("استاندارد ۴۳ (لازم‌الاجرا از ۱۴۰۴)"), ifrs_equiv: "IAS 11 (لغوشده)", key_gl_and_rule_fa: "از ۱ فروردین ۱۴۰۴ لغو و ذیل الگوی ۵ مرحله‌ای استاندارد ۴۳ شناسایی می‌شود." },
        IranianStandardEntry { number: 10, title_fa: "حسابداری کمک‌های بلاعوض دولت", status: "active", replaced_by: None, ifrs_equiv: "IAS 20", key_gl_and_rule_fa: "شناسایی سیستماتیک کمک‌های دولتی متناسب با مخارج مرتبط یا به‌عنوان درآمد معوق." },
        IranianStandardEntry { number: 11, title_fa: "دارایی‌های ثابت مشهود", status: "active", replaced_by: None, ifrs_equiv: "IAS 16", key_gl_and_rule_fa: "ثبت به بهای تمام‌شده (کد ۱۵۱۰) و استهلاک منظم طی عمر مفید (بدهکار ۶۴۰۰ / بستانکار ۱۵۹۰)." },
        IranianStandardEntry { number: 12, title_fa: "افشای اطلاعات اشخاص وابسته", status: "active", replaced_by: None, ifrs_equiv: "IAS 24", key_gl_and_rule_fa: "الزام به افشای معاملات و مانده حساب با مدیران، سهامداران عمده و شرکت‌های گروه." },
        IranianStandardEntry { number: 13, title_fa: "حسابداری مخارج تأمین مالی", status: "active", replaced_by: None, ifrs_equiv: "IAS 23", key_gl_and_rule_fa: "مخارج تأمین مالی مستقیم دارایی‌های واجد شرایط سرمایه‌ای و مابقی هزینه مالی دوره (کد ۶۲۰۰) می‌شود." },
        IranianStandardEntry { number: 14, title_fa: "نحوه ارائه دارایی‌های جاری و بدهی‌های جاری", status: "superseded", replaced_by: Some("ادغام‌شده در استاندارد ۱ (تجدیدنظرشده ۱۳۹۷)"), ifrs_equiv: "IAS 1", key_gl_and_rule_fa: "الزامات تفکیک جاری و غیرجاری در استاندارد شماره ۱ ادغام شده است." },
        IranianStandardEntry { number: 15, title_fa: "حسابداری سرمایه‌گذاری‌ها", status: "active", replaced_by: None, ifrs_equiv: "IAS 39/IFRS 9", key_gl_and_rule_fa: "طبقه‌بندی سرمایه‌گذاری‌های سریع‌المعامله (ارزش بازار) و بلندمدت (بهای تمام‌شده یا تجدید ارزیابی)." },
        IranianStandardEntry { number: 16, title_fa: "آثار تغییر در نرخ ارز (تجدیدنظرشده ۱۴۰۰)", status: "active", replaced_by: None, ifrs_equiv: "IAS 21", key_gl_and_rule_fa: "تسعیر اقلام پولی ارزی به نرخ پایان دوره و شناسایی سود/زیان تسعیر در سود و زیان (کد ۴۳۱۰ یا ۶۲۰۰)." },
        IranianStandardEntry { number: 17, title_fa: "دارایی‌های نامشهود", status: "active", replaced_by: None, ifrs_equiv: "IAS 38", key_gl_and_rule_fa: "نرم‌افزارها، امتیازات و حق اختراع (کد ۱۶۱۰) و استهلاک انباشته نامشهود (۱۶۹۰)." },
        IranianStandardEntry { number: 18, title_fa: "صورت‌های مالی جداگانه", status: "active", replaced_by: None, ifrs_equiv: "IAS 27", key_gl_and_rule_fa: "نحوه حسابداری سرمایه‌گذاری در فرعی، وابسته و مشارکت خاص در صورت‌های مالی جداگانه." },
        IranianStandardEntry { number: 19, title_fa: "ترکیب‌های تجاری", status: "superseded", replaced_by: Some("استاندارد ۳۸ (ترکیب‌های تجاری — IFRS 3)"), ifrs_equiv: "IFRS 3", key_gl_and_rule_fa: "با استاندارد شماره ۳۸ جایگزین شده است." },
        IranianStandardEntry { number: 20, title_fa: "سرمایه‌گذاری در واحدهای تجاری وابسته و مشارکت‌های خاص", status: "active", replaced_by: None, ifrs_equiv: "IAS 28", key_gl_and_rule_fa: "به‌کارگیری روش ارزش ویژه (Equity Method) هنگام داشتن نفوذ قابل ملاحظه (معمولاً ۲۰٪ تا ۵۰٪)." },
        IranianStandardEntry { number: 21, title_fa: "حسابداری اجاره‌ها", status: "superseded", replaced_by: Some("استاندارد ۴۴ (اجاره‌ها / IFRS 16 — لازم‌الاجرا از ۱۴۰۵)"), ifrs_equiv: "IAS 17 (لغوشده)", key_gl_and_rule_fa: "از سال ۱۴۰۵ لغو و با استاندارد ۴۴ (شناسایی دارایی حق استفاده ۱۵۵۰ و بدهی اجاره ۲۳۲۰) جایگزین شده است." },
        IranianStandardEntry { number: 22, title_fa: "گزارشگری مالی میان‌دوره‌ای (تجدیدنظرشده ۱۴۰۰)", status: "active", replaced_by: None, ifrs_equiv: "IAS 34", key_gl_and_rule_fa: "حداقل محتوای صورت‌های مالی فشرده فصلی و شش‌ماهه." },
        IranianStandardEntry { number: 23, title_fa: "حسابداری مشارکت‌های خاص", status: "superseded", replaced_by: Some("استاندارد ۴۰ (مشارکت‌ها — IFRS 11)"), ifrs_equiv: "IAS 31 (لغوشده)", key_gl_and_rule_fa: "با استاندارد شماره ۴۰ جایگزین شده است." },
        IranianStandardEntry { number: 24, title_fa: "گزارشگری مالی واحدهای تجاری در مرحله قبل از بهره‌برداری", status: "active", replaced_by: None, ifrs_equiv: "National", key_gl_and_rule_fa: "ارائه صورت مخارج قبل از بهره‌برداری و تفکیک از عملیات جاری." },
        IranianStandardEntry { number: 25, title_fa: "گزارشگری بر حسب قسمت‌های مختلف", status: "active", replaced_by: None, ifrs_equiv: "IFRS 8", key_gl_and_rule_fa: "افشای درآمد، سود و دارایی‌ها به تفکیک بخش‌های عملیاتی و جغرافیایی (مراکز هزینه)." },
        IranianStandardEntry { number: 26, title_fa: "فعالیت‌های کشاورزی", status: "active", replaced_by: None, ifrs_equiv: "IAS 41", key_gl_and_rule_fa: "اندازه‌گیری دارایی‌های زیستی و محصولات کشاورزی در نقطه برداشت." },
        IranianStandardEntry { number: 27, title_fa: "طرح‌های مزایای بازنشستگی", status: "active", replaced_by: None, ifrs_equiv: "IAS 26", key_gl_and_rule_fa: "گزارشگری مالی صندوق‌های بازنشستگی و طرح‌های مزایای معین/مشارکت معین." },
        IranianStandardEntry { number: 28, title_fa: "فعالیت‌های بیمه عمومی", status: "active", replaced_by: None, ifrs_equiv: "National/IFRS 4", key_gl_and_rule_fa: "حسابداری حق بیمه، خسارت معوق و ذخایر فنی شرکت‌های بیمه." },
        IranianStandardEntry { number: 29, title_fa: "فعالیت‌های ساخت املاک", status: "superseded", replaced_by: Some("استاندارد ۴۳ (لازم‌الاجرا از ۱۴۰۴)"), ifrs_equiv: "IFRIC 15 (لغوشده)", key_gl_and_rule_fa: "از ۱ فروردین ۱۴۰۴ لغو و ذیل استاندارد ۴۳ پوشش داده می‌شود." },
        IranianStandardEntry { number: 30, title_fa: "سود هر سهم", status: "active", replaced_by: None, ifrs_equiv: "IAS 33", key_gl_and_rule_fa: "محاسبه سود پایه هر سهم (Basic EPS) و سود تقلیل‌یافته هر سهم (Diluted EPS)." },
        IranianStandardEntry { number: 31, title_fa: "دارایی‌های غیرجاری نگهداری‌شده برای فروش و عملیات متوقف‌شده", status: "active", replaced_by: None, ifrs_equiv: "IFRS 5", key_gl_and_rule_fa: "ارائه جداگانه دارایی‌های آماده فروش به اقل ارزش دفتری و ارزش منصفانه منهای مخارج فروش و توقف استهلاک." },
        IranianStandardEntry { number: 32, title_fa: "کاهش ارزش دارایی‌ها", status: "active", replaced_by: None, ifrs_equiv: "IAS 36", key_gl_and_rule_fa: "مقایسه مبلغ دفتری با مبلغ بازیافتنی (حداکثر ارزش منصفانه خالص و ارزش اقتصادی) و ثبت زیان کاهش ارزش (کد ۶۴۵۰)." },
        IranianStandardEntry { number: 33, title_fa: "مزایای بازنشستگی کارکنان", status: "active", replaced_by: None, ifrs_equiv: "IAS 19", key_gl_and_rule_fa: "شناسایی ذخیره مزایای پایان خدمت / سنوات کارکنان (بدهکار ۶۳۲۰ / بستانکار ۲۳۱۰ — یک‌دوازدهم حقوق ماهانه)." },
        IranianStandardEntry { number: 34, title_fa: "رویه‌های حسابداری، تغییر در برآوردهای حسابداری و اشتباهات", status: "active", replaced_by: None, ifrs_equiv: "IAS 8", key_gl_and_rule_fa: "تعدیل سنواتی برای تغییر رویه و اشتباه بااهمیت (تجدید ارائه) و اعمال آینده‌نگر برای تغییر برآوردها." },
        IranianStandardEntry { number: 35, title_fa: "مالیات بر درآمد", status: "active", replaced_by: None, ifrs_equiv: "IAS 12", key_gl_and_rule_fa: "شناسایی مالیات جاری (ماده ۱۰۵ — ۲۵٪؛ کد ۶۵۰۰/۲۱۵۰) و مالیات انتقالی ناشی از تفاوت‌های موقتی." },
        IranianStandardEntry { number: 36, title_fa: "ابزارهای مالی: ارائه", status: "active", replaced_by: None, ifrs_equiv: "IAS 32", key_gl_and_rule_fa: "تفکیک بدهی مالی از ابزار حقوق مالکانه و ضوابط تهاتر دارایی و بدهی مالی." },
        IranianStandardEntry { number: 37, title_fa: "ابزارهای مالی: افشا", status: "active", replaced_by: None, ifrs_equiv: "IFRS 7", key_gl_and_rule_fa: "افشای ریسک‌های اعتباری، نقدینگی و بازار (نرخ ارز و سود) ابزارهای مالی." },
        IranianStandardEntry { number: 38, title_fa: "ترکیب‌های تجاری", status: "active", replaced_by: None, ifrs_equiv: "IFRS 3", key_gl_and_rule_fa: "به‌کارگیری روش تحصیل (Acquisition Method) و اندازه‌گیری سرقفلی (جایگزین استاندارد ۱۹)." },
        IranianStandardEntry { number: 39, title_fa: "صورت‌های مالی تلفیقی", status: "active", replaced_by: None, ifrs_equiv: "IFRS 10", key_gl_and_rule_fa: "تعریف کنترل سه‌گانه و الزامات تهیه صورت‌های مالی تلفیقی و حذف معاملات درون‌گروهی." },
        IranianStandardEntry { number: 40, title_fa: "مشارکت‌ها", status: "active", replaced_by: None, ifrs_equiv: "IFRS 11", key_gl_and_rule_fa: "تفکیک عملیات مشترک از مشارکت خاص (جایگزین استاندارد ۲۳)." },
        IranianStandardEntry { number: 41, title_fa: "افشای منافع در واحدهای تجاری دیگر", status: "active", replaced_by: None, ifrs_equiv: "IFRS 12", key_gl_and_rule_fa: "افشای قضاوت‌ها و ریسک‌های منافع در فرعی‌ها، مشارکت‌ها و واحدهای وابسته." },
        IranianStandardEntry { number: 42, title_fa: "اندازه‌گیری ارزش منصفانه (مصوب ۱۳۹۹)", status: "active", replaced_by: None, ifrs_equiv: "IFRS 13", key_gl_and_rule_fa: "سلسله‌مراتب سه‌سطحی ارزش منصفانه (سطح ۱: قیمت بازار فعال، سطح ۲: ورودی مشاهده‌پذیر، سطح ۳: غیرمشاهده‌پذیر)." },
        IranianStandardEntry { number: 43, title_fa: "درآمد حاصل از قرارداد با مشتریان (لازم‌الاجرا از ۱۴۰۴)", status: "active", replaced_by: None, ifrs_equiv: "IFRS 15", key_gl_and_rule_fa: "الگوی ۵ مرحله‌ای؛ پیش‌دریافت مشتری بدهی قراردادی است (بدهکار ۱۰۱۰ / بستانکار ۲۱۶۰) و پس از تحقق تعهد عملکردی به درآمد (۴۱۰۰) تبدیل می‌شود. جایگزین استانداردهای ۳، ۹ و ۲۹." },
        IranianStandardEntry { number: 44, title_fa: "اجاره‌ها (لازم‌الاجرا از ۱۴۰۵)", status: "active", replaced_by: None, ifrs_equiv: "IFRS 16", key_gl_and_rule_fa: "شناسایی دارایی حق استفاده (کد ۱۵۵۰) و بدهی اجاره (کد ۲۳۲۰) به ارزش فعلی اقساط (PV)؛ ثبت استهلاک حق استفاده (۶۴۰۰/۱۵۵۹) و هزینه بهره اجاره (۶۲۱۰). جایگزین استاندارد ۲۱." },
    ]
}

pub fn lookup_iranian_standard(num: u32) -> Option<IranianStandardEntry> {
    all_44_iranian_standards().into_iter().find(|s| s.number == num)
}

/// 16. Exact Iranian Quarterly Value Added Tax Return (`اظهارنامه فصلی مالیات ارزش افزوده`)
/// Computes Output VAT (2140), Pro-Rata Creditable Input VAT (1140) when enterprise has BOTH taxable & exempt sales,
/// Non-Creditable VAT Expense (6100), Prior Period Carryforward offset, and Net Payable / Refundable Carryforward!
pub fn solve_quarterly_vat_return_iran(
    sales_taxable_irt: f64,
    sales_exempt_irt: f64,
    purchases_taxable_irt: f64,
    prior_vat_credit_irt: f64,
    rate_pct: f64,
) -> SolvedAccountingResult {
    let r = rate_pct / 100.0;
    let total_sales = (sales_taxable_irt + sales_exempt_irt).max(0.0);
    let taxable_ratio = if total_sales > 0.0 {
        (sales_taxable_irt / total_sales).clamp(0.0, 1.0)
    } else {
        1.0
    };

    let output_vat = (sales_taxable_irt.max(0.0) * r).round();
    let total_input_vat = (purchases_taxable_irt.max(0.0) * r).round();
    let creditable_input_vat = (total_input_vat * taxable_ratio).round();
    let non_creditable_vat_cost = (total_input_vat - creditable_input_vat).max(0.0).round();

    let total_available_credit = creditable_input_vat + prior_vat_credit_irt.max(0.0).round();
    let net_diff = output_vat - total_available_credit;
    let (vat_payable, carryforward_credit) = if net_diff >= 0.0 {
        (net_diff.round(), 0.0)
    } else {
        (0.0, (-net_diff).round())
    };

    let mut lines = Vec::new();
    if output_vat > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "2140".into(),
            description: "بستن بدهی مالیات بر ارزش افزوده فروش فصل".into(),
            debit_irt: output_vat,
            credit_irt: 0.0,
        });
    }
    if non_creditable_vat_cost > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "6100".into(),
            description: "هزینه ارزش افزوده خرید غیرقابل‌اعتبار (سهم فروش معاف)".into(),
            debit_irt: non_creditable_vat_cost,
            credit_irt: 0.0,
        });
    }
    if carryforward_credit > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "1140".into(),
            description: "انتقال مانده بستانکاری / اعتبار ارزش افزوده به دوره بعد".into(),
            debit_irt: carryforward_credit,
            credit_irt: 0.0,
        });
    }
    if total_input_vat > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "1140".into(),
            description: "تهاتر اعتبار مالیات بر ارزش افزوده خرید فصل".into(),
            debit_irt: 0.0,
            credit_irt: total_input_vat,
        });
    }
    if prior_vat_credit_irt > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "1140".into(),
            description: "مصرف بستانکاری ارزش افزوده از دوره قبل".into(),
            debit_irt: 0.0,
            credit_irt: prior_vat_credit_irt.round(),
        });
    }
    if vat_payable > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "2150".into(),
            description: "مانده مالیات بر ارزش افزوده قطعی قابل پرداخت فصل".into(),
            debit_irt: 0.0,
            credit_irt: vat_payable,
        });
    }

    let summary_fa = format!(
        "📑 **محاسبه دقیق اظهارنامه فصلی مالیات بر ارزش افزوده (نرخ {:.1}٪)**\n\
         • فروش مشمول: **{} تومان** | فروش معاف: **{} تومان** (ضریب تسهیم مشمول: **{:.2}٪**)\n\
         • ارزش افزوده فروش (کد ۲۱۴۰): **{} تومان**\n\
         • ارزش افزوده خرید کل (کد ۱۱۴۰): **{} تومان** ← **قابل کسر (اعتبار): {} تومان** | **غیرقابل‌کسر (هزینه ۶۱۰۰): {} تومان**\n\
         • بستانکاری منتقل‌شده از فصل قبل: **{} تومان**\n\
         • ✅ **نتیجه اظهارنامه:** {}",
        rate_pct,
        format_number_f64(sales_taxable_irt),
        format_number_f64(sales_exempt_irt),
        taxable_ratio * 100.0,
        format_number_f64(output_vat),
        format_number_f64(total_input_vat),
        format_number_f64(creditable_input_vat),
        format_number_f64(non_creditable_vat_cost),
        format_number_f64(prior_vat_credit_irt.round()),
        if vat_payable > 0.0 {
            format!("مالیات قابل پرداخت: **{} تومان**", format_number_f64(vat_payable))
        } else {
            format!("بستانکاری قابل انتقال به فصل بعد: **{} تومان**", format_number_f64(carryforward_credit))
        }
    );

    finalize_with_journal(
        "iran_quarterly_vat_return",
        summary_fa,
        serde_json::json!({
            "taxable_ratio_pct": (taxable_ratio * 10000.0).round() / 100.0,
            "output_vat_irt": output_vat,
            "total_input_vat_irt": total_input_vat,
            "creditable_input_vat_irt": creditable_input_vat,
            "non_creditable_vat_cost_irt": non_creditable_vat_cost,
            "net_vat_payable_irt": vat_payable,
            "carryforward_credit_irt": carryforward_credit
        }),
        lines,
    )
}

/// 17. Exact Iranian Sayad Check Dollar-Weighted Average Maturity (`رأس‌گیری چک‌های صیادی`) using exact Jalali calendar JDN!
pub fn solve_sayad_check_rasgiri(
    checks: &[(f64, String)], // (amount_irt, due_jalali)
    base_date_jalali: &str,
    annual_discount_pct: Option<f64>,
) -> Result<SolvedAccountingResult, String> {
    if checks.is_empty() {
        return Err("حداقل یک فقره چک برای رأس‌گیری لازم است".into());
    }
    let (by, bm, bd) = crate::forensics::parse_jalali_ymd_pub(base_date_jalali)
        .ok_or("فرمت تاریخ مبنا نامعتبر است (مثال: 1405/01/01)")?;
    let base_jdn = crate::forensics::jalali_to_jdn(by, bm, bd);

    let mut total_amt = 0.0f64;
    let mut weighted_days = 0.0f64;
    for (idx, (amt, due_str)) in checks.iter().enumerate() {
        let (dy, dm, dd) = crate::forensics::parse_jalali_ymd_pub(due_str)
            .ok_or_else(|| format!("تاریخ سررسید چک {} نامعتبر است: {}", idx + 1, due_str))?;
        let d_jdn = crate::forensics::jalali_to_jdn(dy, dm, dd);
        let delta = (d_jdn - base_jdn) as f64;
        total_amt += *amt;
        weighted_days += (*amt) * delta;
    }
    if total_amt <= 0.0 {
        return Err("جمع مبالغ چک‌ها باید بزرگ‌تر از صفر باشد".into());
    }

    let avg_days = (weighted_days / total_amt).round() as i64;
    let ras_jdn = base_jdn + avg_days;
    let (ry, rm, rd) = crate::forensics::jdn_to_jalali(ras_jdn);
    let ras_date = crate::forensics::format_jalali_ymd(ry, rm, rd);

    let (present_value, discount_fee) = if let Some(rate_pct) = annual_discount_pct {
        let r = rate_pct / 100.0;
        let years = (avg_days.max(0) as f64) / 365.0;
        let pv = (total_amt / (1.0 + r * years)).round();
        (Some(pv), Some((total_amt - pv).round()))
    } else {
        (None, None)
    };

    let mut lines = Vec::new();
    if let (Some(pv), Some(fee)) = (present_value, discount_fee) {
        if fee > 0.0 {
            lines.push(JournalLineCheck {
                gl_code: "1010".into(),
                description: format!("دریافت نقدی حاصل از تنزیل چک‌های صیادی (رأس {})", ras_date),
                debit_irt: pv,
                credit_irt: 0.0,
            });
            lines.push(JournalLineCheck {
                gl_code: "6200".into(),
                description: "هزینه تنزیل / کارمزد واگذاری اسناد دریافتنی".into(),
                debit_irt: fee,
                credit_irt: 0.0,
            });
            lines.push(JournalLineCheck {
                gl_code: "1200".into(),
                description: "اسناد دریافتنی / چک‌های صیادی واگذارشده".into(),
                debit_irt: 0.0,
                credit_irt: total_amt.round(),
            });
        }
    }

    let pv_note = present_value
        .map(|pv| {
            format!(
                "\n• ارزش نقدی تنزیل‌یافته با نرخ {:.1}٪: **{} تومان** (هزینه تنزیل: **{} تومان**)",
                annual_discount_pct.unwrap_or(0.0),
                format_number_f64(pv),
                format_number_f64(discount_fee.unwrap_or(0.0))
            )
        })
        .unwrap_or_default();

    let summary_fa = format!(
        "🧾 **محاسبه دقیق رأس‌گیری چک‌های صیادی ({} فقره چک از مبنای {})**\n\
         • جمع کل مبالغ چک‌ها: **{} تومان**\n\
         • میانگین موزون فاصله زمانی از مبنا: **{} روز**\n\
         • ✅ **تاریخ دقیق رأس چک‌ها (تقویم شمسی واقعی):** **{}**{}",
        checks.len(),
        base_date_jalali,
        format_number_f64(total_amt.round()),
        avg_days,
        ras_date,
        pv_note,
    );

    Ok(finalize_with_journal(
        "iran_sayad_rasgiri",
        summary_fa,
        serde_json::json!({
            "check_count": checks.len(),
            "base_date_jalali": base_date_jalali,
            "total_amount_irt": total_amt.round(),
            "weighted_avg_days": avg_days,
            "ras_date_jalali": ras_date,
            "present_value_irt": present_value,
            "discount_fee_irt": discount_fee
        }),
        lines,
    ))
}

/// 18. Exact Standard 43 (IFRS 15 — effective 1404) Over-Time Percentage-of-Completion (PoC) + Onerous Loss Contract Solver
pub fn solve_std43_poc_contract(
    total_contract_price_irt: f64,
    cost_incurred_irt: f64,
    estimated_remaining_cost_irt: f64,
    previously_recognized_rev_irt: f64,
    billed_to_date_irt: f64,
) -> SolvedAccountingResult {
    let total_est_cost = (cost_incurred_irt + estimated_remaining_cost_irt).max(1.0);
    let pct_complete = (cost_incurred_irt / total_est_cost).clamp(0.0, 1.0);
    let cumulative_rev = (total_contract_price_irt * pct_complete).round();
    let period_rev = (cumulative_rev - previously_recognized_rev_irt).round();
    let expected_total_profit = total_contract_price_irt - total_est_cost;
    let onerous_loss_provision = if expected_total_profit < 0.0 {
        (-expected_total_profit).round()
    } else {
        0.0
    };

    let diff_asset_liab = (cumulative_rev - billed_to_date_irt).round();
    let (contract_asset, contract_liability) = if diff_asset_liab >= 0.0 {
        (diff_asset_liab, 0.0)
    } else {
        (0.0, -diff_asset_liab)
    };

    let mut lines = Vec::new();
    if period_rev > 0.0 {
        if contract_asset > 0.0 {
            lines.push(JournalLineCheck {
                gl_code: "1210".into(),
                description: "دارایی قراردادی — کار گواهی‌نشده قابل شناسایی (استاندارد ۴۳)".into(),
                debit_irt: period_rev,
                credit_irt: 0.0,
            });
        } else {
            lines.push(JournalLineCheck {
                gl_code: "2160".into(),
                description: "کاهش تعهد قراردادی (پیش‌دریافت) بابت پیشرفت تعهد عملکردی".into(),
                debit_irt: period_rev,
                credit_irt: 0.0,
            });
        }
        lines.push(JournalLineCheck {
            gl_code: "4100".into(),
            description: format!("شناسایی درآمد قرارداد بلندمدت بر مبنای {:.2}٪ پیشرفت (IFRS 15)", pct_complete * 100.0),
            debit_irt: 0.0,
            credit_irt: period_rev,
        });
    }
    if onerous_loss_provision > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "5100".into(),
            description: "زیان قرارداد زیان‌ده پیش‌بینی‌شده (استاندارد ۴ و ۴۳)".into(),
            debit_irt: onerous_loss_provision,
            credit_irt: 0.0,
        });
        lines.push(JournalLineCheck {
            gl_code: "2210".into(),
            description: "ذخیره زیان قرارداد زیان‌ده".into(),
            debit_irt: 0.0,
            credit_irt: onerous_loss_provision,
        });
    }

    let summary_fa = format!(
        "🏗️ **محاسبه درآمد قراردادها بر مبنای درصد پیشرفت کار — استاندارد ۴۳ ایران (IFRS 15)**\n\
         • مبلغ کل پیمان: **{} تومان** | کل بهای برآوردی (واقعی + آتی): **{} تومان**\n\
         • ✅ **درصد پیشرفت کار (PoC):** **{:.2}٪**\n\
         • ✅ **درآمد تجمعی تا پایان دوره:** **{} تومان** | **درآمد قابل شناسایی دوره جاری:** **{} تومان**\n\
         • وضعیت ترازنامه‌ای: **{}**{}\n\
         {}",
        format_number_f64(total_contract_price_irt),
        format_number_f64(total_est_cost),
        pct_complete * 100.0,
        format_number_f64(cumulative_rev),
        format_number_f64(period_rev),
        if contract_asset > 0.0 {
            format!("دارایی قراردادی (۱۲۱۰): {} تومان", format_number_f64(contract_asset))
        } else {
            format!("بدهی قراردادی (۲۱۶۰): {} تومان", format_number_f64(contract_liability))
        },
        if onerous_loss_provision > 0.0 {
            format!(" | ⚠️ **ذخیره قرارداد زیان‌ده: {} تومان**", format_number_f64(onerous_loss_provision))
        } else {
            String::new()
        },
        if onerous_loss_provision > 0.0 { "سند تعدیل زیان و پیشرفت صادر شد." } else { "منطبق با استاندارد ۴۳ (جایگزین استاندارد ۹)." }
    );

    finalize_with_journal(
        "iran_std43_poc_contract",
        summary_fa,
        serde_json::json!({
            "pct_complete": (pct_complete * 10000.0).round() / 100.0,
            "total_estimated_cost_irt": total_est_cost.round(),
            "cumulative_revenue_irt": cumulative_rev,
            "period_revenue_irt": period_rev,
            "contract_asset_1210_irt": contract_asset,
            "contract_liability_2160_irt": contract_liability,
            "onerous_loss_provision_irt": onerous_loss_provision
        }),
        lines,
    )
}

/// 19. Full Month-by-Month Standard 44 (IFRS 16) Lease Amortization Schedule + Current/Non-Current Split
pub fn solve_std44_full_amortization_schedule(
    monthly_payment_irt: f64,
    annual_discount_rate_pct: f64,
    term_months: u32,
) -> SolvedAccountingResult {
    let base = solve_lease_std44(monthly_payment_irt, annual_discount_rate_pct, term_months);
    let pv = base.numbers["present_value_irt"].as_f64().unwrap_or(0.0);
    let r_m = (annual_discount_rate_pct / 100.0) / 12.0;
    let n = term_months.max(1);
    let monthly_depr = (pv / (n as f64)).round();

    let mut bal = pv;
    let mut rou_nbv = pv;
    let mut rows = Vec::with_capacity(n as usize);
    let mut year1_principal = 0.0f64;

    for m in 1..=n {
        let opening = bal.round();
        let interest = (bal * r_m).round();
        let principal = if m == n {
            opening
        } else {
            (monthly_payment_irt - interest).round().min(opening)
        };
        let closing = if m == n { 0.0 } else { (opening - principal).max(0.0).round() };
        if m <= 12 {
            year1_principal += principal;
        }
        let depr = if m == n { rou_nbv.round() } else { monthly_depr.min(rou_nbv.round()) };
        rou_nbv = (rou_nbv - depr).max(0.0);

        rows.push(serde_json::json!({
            "month": m,
            "opening_liability_irt": opening,
            "payment_irt": if m == n { opening + interest } else { monthly_payment_irt.round() },
            "interest_6210_irt": interest,
            "principal_2320_irt": principal,
            "closing_liability_irt": closing,
            "rou_depr_6400_irt": depr,
            "rou_nbv_irt": rou_nbv.round()
        }));
        bal = closing;
    }

    let current_liab = year1_principal.round().min(pv);
    let non_current_liab = (pv - current_liab).max(0.0).round();

    let summary_fa = format!(
        "{}\n\n📅 **جدول مستهلک کامل ({} ماه) و تفکیک ترازنامه‌ای:**\n\
         • بدهی اجاره جاری (سررسید ۱۲ ماه آینده): **{} تومان**\n\
         • بدهی اجاره غیرجاری (کد ۲۳۲۰): **{} تومان**\n\
         • مانده بدهی در پایان ماه {}: **۰ تومان (تسویه دقیق قطعی)**",
        base.summary_fa,
        n,
        format_number_f64(current_liab),
        format_number_f64(non_current_liab),
        n
    );

    finalize_with_journal(
        "iran_std44_full_schedule",
        summary_fa,
        serde_json::json!({
            "present_value_irt": pv,
            "term_months": n,
            "current_lease_liability_12m_irt": current_liab,
            "non_current_lease_liability_irt": non_current_liab,
            "final_closing_liability_irt": 0.0,
            "schedule": rows
        }),
        base.journal_lines,
    )
}

/// 20. Exact Iranian Art. 131 + Art. 101 Freelance / Guild Progressive Annual Tax Solver
pub fn solve_art131_freelance_tax_iran(
    annual_net_profit_irt: f64,
    annual_exemption_irt: Option<f64>,
    is_partnership: bool,
) -> SolvedAccountingResult {
    // Statutory Art. 101 annual exemption default (~200M IRT base in 1405; doubled for formal joint partnership!)
    let base_exempt = annual_exemption_irt.unwrap_or(200_000_000.0);
    let exempt = if is_partnership && annual_exemption_irt.is_none() {
        base_exempt * 2.0
    } else {
        base_exempt
    };

    let taxable = (annual_net_profit_irt - exempt).max(0.0).round();
    // Art. 131 brackets (Toman): 0..400M @ 15%, 400M..800M @ 20%, >800M @ 25%
    let b1 = taxable.min(400_000_000.0);
    let b2 = (taxable - 400_000_000.0).max(0.0).min(400_000_000.0);
    let b3 = (taxable - 800_000_000.0).max(0.0);

    let tax = (b1 * 0.15 + b2 * 0.20 + b3 * 0.25).round();
    let net_after_tax = (annual_net_profit_irt - tax).round();
    let etr = if annual_net_profit_irt > 1.0 {
        (tax / annual_net_profit_irt) * 100.0
    } else {
        0.0
    };

    let mut lines = Vec::new();
    if tax > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "6500".into(),
            description: "مالیات بر درآمد سالانه مشاغل / فریلنس (ماده ۱۳۱ ق.م.م)".into(),
            debit_irt: tax,
            credit_irt: 0.0,
        });
        lines.push(JournalLineCheck {
            gl_code: "2150".into(),
            description: "بدهی مالیات مشاغل پرداختنی (تبصره ماده ۱۰۰ / اظهارنامه)".into(),
            debit_irt: 0.0,
            credit_irt: tax,
        });
    }

    let summary_fa = format!(
        "🧾 **محاسبه دقیق مالیات مشاغل و فریلنسرها (ماده ۱۳۱ و معافیت ماده ۱۰۱ ق.م.م)**\n\
         • سود خالص سالانه: **{} تومان** | معافیت ماده ۱۰۱ ({}): **{} تومان**\n\
         • درآمد مشمول مالیات: **{} تومان**\n\
         • پله ۱۵٪: {} | پله ۲۰٪: {} | پله ۲۵٪: {}\n\
         • ✅ **مالیات قطعی قابل پرداخت (ماده ۱۳۱):** **{} تومان** (نرخ مؤثر: **{:.2}٪**)\n\
         • 💰 **سود خالص پس از مالیات:** **{} تومان**",
        format_number_f64(annual_net_profit_irt.round()),
        if is_partnership { "مشارکتی ۲ برابر" } else { "انفرادی" },
        format_number_f64(exempt.round()),
        format_number_f64(taxable),
        format_number_f64((b1 * 0.15).round()),
        format_number_f64((b2 * 0.20).round()),
        format_number_f64((b3 * 0.25).round()),
        format_number_f64(tax),
        etr,
        format_number_f64(net_after_tax),
    );

    finalize_with_journal(
        "iran_art131_freelance_tax",
        summary_fa,
        serde_json::json!({
            "annual_net_profit_irt": annual_net_profit_irt.round(),
            "art101_exemption_irt": exempt.round(),
            "taxable_income_irt": taxable,
            "income_tax_irt": tax,
            "net_after_tax_irt": net_after_tax,
            "effective_tax_rate_pct": (etr * 100.0).round() / 100.0
        }),
        lines,
    )
}

/// 21. Exact Standard 32 Asset Impairment & Standard 11 PPE Disposal / Derecognition Solver
pub fn solve_std32_impairment_and_disposal(
    cost_irt: f64,
    accum_depr_irt: f64,
    fair_value_less_costs_irt: f64,
    value_in_use_irt: f64,
    disposal_proceeds_irt: Option<f64>,
) -> SolvedAccountingResult {
    let carrying_before = (cost_irt - accum_depr_irt).max(0.0).round();
    let recoverable = fair_value_less_costs_irt.max(value_in_use_irt).max(0.0).round();
    let impairment_loss = (carrying_before - recoverable).max(0.0).round();
    let carrying_after = (carrying_before - impairment_loss).round();

    let mut lines = Vec::new();
    let mut disposal_gain = 0.0f64;
    let mut disposal_loss = 0.0f64;

    if let Some(proceeds) = disposal_proceeds_irt {
        // Derecognition journal under Standard 11
        let p = proceeds.max(0.0).round();
        let diff = p - carrying_before;
        lines.push(JournalLineCheck {
            gl_code: "1010".into(),
            description: "وجوه نقد دریافتی از فروش / واگذاری دارایی ثابت".into(),
            debit_irt: p,
            credit_irt: 0.0,
        });
        if accum_depr_irt > 0.0 {
            lines.push(JournalLineCheck {
                gl_code: "1590".into(),
                description: "بستن استهلاک انباشته دارایی واگذارشده (استاندارد ۱۱)".into(),
                debit_irt: accum_depr_irt.round(),
                credit_irt: 0.0,
            });
        }
        if diff < 0.0 {
            disposal_loss = (-diff).round();
            lines.push(JournalLineCheck {
                gl_code: "6430".into(),
                description: "زیان ناشی از فروش / برکناری دارایی ثابت مشهود".into(),
                debit_irt: disposal_loss,
                credit_irt: 0.0,
            });
        } else if diff > 0.0 {
            disposal_gain = diff.round();
            lines.push(JournalLineCheck {
                gl_code: "4320".into(),
                description: "سود ناشی از فروش / واگذاری دارایی ثابت مشهود".into(),
                debit_irt: 0.0,
                credit_irt: disposal_gain,
            });
        }
        lines.push(JournalLineCheck {
            gl_code: "1510".into(),
            description: "خروج بهای تمام‌شده دارایی ثابت مشهود از دفاتر".into(),
            debit_irt: 0.0,
            credit_irt: cost_irt.round(),
        });
    } else if impairment_loss > 0.0 {
        lines.push(JournalLineCheck {
            gl_code: "6460".into(),
            description: "زیان کاهش ارزش دارایی ثابت مشهود (استاندارد ۳۲)".into(),
            debit_irt: impairment_loss,
            credit_irt: 0.0,
        });
        lines.push(JournalLineCheck {
            gl_code: "1595".into(),
            description: "ذخیره کاهش ارزش انباشته دارایی‌های ثابت".into(),
            debit_irt: 0.0,
            credit_irt: impairment_loss,
        });
    }

    let summary_fa = format!(
        "🏭 **آزمون کاهش ارزش (استاندارد ۳۲) و واگذاری دارایی ثابت (استاندارد ۱۱)**\n\
         • ارزش دفتری قبل از آزمون (NBV): **{} تومان**\n\
         • مبلغ بازیافتنی = max(ارزش منصفانه خالص {}، ارزش اقتصادی {}): **{} تومان**\n\
         • ✅ **زیان کاهش ارزش (استاندارد ۳۲):** **{} تومان** ← **ارزش دفتری تعدیل‌شده: {} تومان**{}",
        format_number_f64(carrying_before),
        format_number_f64(fair_value_less_costs_irt),
        format_number_f64(value_in_use_irt),
        format_number_f64(recoverable),
        format_number_f64(impairment_loss),
        format_number_f64(carrying_after),
        disposal_proceeds_irt
            .map(|p| format!(
                "\n• 💰 **واگذاری به مبلغ {} تومان:** {}",
                format_number_f64(p),
                if disposal_gain > 0.0 {
                    format!("سود واگذاری (۴۳۲۰): **{} تومان**", format_number_f64(disposal_gain))
                } else {
                    format!("زیان واگذاری (۶۴۳۰): **{} تومان**", format_number_f64(disposal_loss))
                }
            ))
            .unwrap_or_default()
    );

    finalize_with_journal(
        "iran_std32_impairment_disposal",
        summary_fa,
        serde_json::json!({
            "carrying_before_irt": carrying_before,
            "recoverable_amount_irt": recoverable,
            "impairment_loss_irt": impairment_loss,
            "carrying_after_irt": carrying_after,
            "disposal_gain_irt": disposal_gain,
            "disposal_loss_irt": disposal_loss
        }),
        lines,
    )
}

/// 22. Exact Modified IRR (MIRR) + Simple & Discounted Payback Period Solver (avoids non-unique multiple IRR traps!)
pub fn solve_mirr_and_payback(
    finance_rate_pct: f64,
    reinvest_rate_pct: f64,
    cash_flows: &[f64],
) -> SolvedAccountingResult {
    let n = cash_flows.len();
    let rf = finance_rate_pct / 100.0;
    let rr = reinvest_rate_pct / 100.0;
    let periods = n.saturating_sub(1).max(1) as f64;

    let mut pv_neg = 0.0f64;
    let mut fv_pos = 0.0f64;
    let mut cum_simple = 0.0f64;
    let mut cum_disc = 0.0f64;
    let mut simple_payback: Option<f64> = None;
    let mut disc_payback: Option<f64> = None;

    for (t, &cf) in cash_flows.iter().enumerate() {
        if cf < 0.0 {
            pv_neg += (-cf) / (1.0 + rf).powi(t as i32);
        } else if cf > 0.0 {
            let rem = (n.saturating_sub(1) - t) as i32;
            fv_pos += cf * (1.0 + rr).powi(rem);
        }

        let prev_s = cum_simple;
        cum_simple += cf;
        if t > 0 && simple_payback.is_none() && cum_simple >= 0.0 && cf > 0.0 {
            simple_payback = Some((t as f64 - 1.0) + (-prev_s / cf).clamp(0.0, 1.0));
        }

        let dcf = cf / (1.0 + rf).powi(t as i32);
        let prev_d = cum_disc;
        cum_disc += dcf;
        if t > 0 && disc_payback.is_none() && cum_disc >= 0.0 && dcf > 0.0 {
            disc_payback = Some((t as f64 - 1.0) + (-prev_d / dcf).clamp(0.0, 1.0));
        }
    }

    let mirr_pct = if pv_neg > 0.0 && fv_pos > 0.0 && n >= 2 {
        Some(((fv_pos / pv_neg).powf(1.0 / periods) - 1.0) * 100.0)
    } else {
        None
    };

    let summary_fa = format!(
        "📊 **تحلیل پیشرفته سرمایه: نرخ بازده داخلی تعدیل‌شده (MIRR) و دوره بازگشت سرمایه**\n\
         • نرخ تأمین مالی: **{:.2}٪** | نرخ سرمایه‌گذاری مجدد: **{:.2}٪**\n\
         • ✅ **MIRR دقیق (بدون تله چندجوابی IRR):** **{}**\n\
         • دوره بازگشت سرمایه ساده (Simple Payback): **{}**\n\
         • دوره بازگشت سرمایه تنزیل‌شده (Discounted Payback): **{}**",
        finance_rate_pct,
        reinvest_rate_pct,
        mirr_pct.map(|v| format!("{:.2}٪", v)).unwrap_or_else(|| "نامشخص".into()),
        simple_payback.map(|y| format!("{:.2} سال", y)).unwrap_or_else(|| "بازگشت ندارد".into()),
        disc_payback.map(|y| format!("{:.2} سال", y)).unwrap_or_else(|| "بازگشت ندارد".into()),
    );

    finalize_with_journal(
        "mirr_payback",
        summary_fa,
        serde_json::json!({
            "mirr_pct": mirr_pct.map(|v| (v * 10000.0).round() / 10000.0),
            "pv_negatives_irt": pv_neg.round(),
            "fv_positives_irt": fv_pos.round(),
            "simple_payback_years": simple_payback.map(|v| (v * 100.0).round() / 100.0),
            "discounted_payback_years": disc_payback.map(|v| (v * 100.0).round() / 100.0)
        }),
        Vec::new(),
    )
}
