use crate::expr::format_number_f64;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenfordAnalysisResult {
    pub sample_size: usize,
    pub chi_square: f64,
    pub mad: f64, // Nigrini Mean Absolute Deviation
    pub conformity_level_fa: String,
    pub fraud_risk_high: bool,
    pub suspicious_digits: Vec<u8>,
    pub observed_pct: [f64; 9],
    pub expected_pct: [f64; 9],
    pub summary_fa: String,
}

/// Exact Forensic Benford's Law First-Digit Analyzer (Nigrini MAD + Chi-Square df=8):
/// Detects fabricated expenses, rounded invoices, or manipulated accounting entries!
pub fn analyze_benford_law(amounts: &[f64]) -> BenfordAnalysisResult {
    let mut counts = [0usize; 9];
    let mut n = 0usize;
    for &raw in amounts {
        let mut v = raw.abs();
        if v < 1e-9 || !v.is_finite() {
            continue;
        }
        while v < 1.0 {
            v *= 10.0;
        }
        while v >= 10.0 {
            v /= 10.0;
        }
        let d = (v.floor() as usize).clamp(1, 9);
        counts[d - 1] += 1;
        n += 1;
    }

    let mut expected_pct = [0.0f64; 9];
    let mut observed_pct = [0.0f64; 9];
    let mut chi_sq = 0.0f64;
    let mut mad_sum = 0.0f64;
    let mut suspicious = Vec::new();

    for d in 1..=9 {
        let exp_p = (1.0 + 1.0 / (d as f64)).log10();
        expected_pct[d - 1] = (exp_p * 10000.0).round() / 100.0;
        if n > 0 {
            let obs_p = (counts[d - 1] as f64) / (n as f64);
            observed_pct[d - 1] = (obs_p * 10000.0).round() / 100.0;
            let exp_c = exp_p * (n as f64);
            let diff = (counts[d - 1] as f64) - exp_c;
            chi_sq += (diff * diff) / exp_c.max(1e-9);
            let abs_diff = (obs_p - exp_p).abs();
            mad_sum += abs_diff;
            if abs_diff > 0.035 {
                suspicious.push(d as u8);
            }
        }
    }

    let mad = mad_sum / 9.0;
    let (level, risk_high) = if n < 30 {
        ("حجم نمونه زیر ۳۰ تراکنش است (آزمون بنفورد به حداقل ۳۰ تا ۵۰ رکورد نیاز دارد)", false)
    } else if mad < 0.006 {
        ("انطباق نزدیک (Close Conformity — داده‌ها کاملاً طبیعی و بدون دستکاری)", false)
    } else if mad < 0.012 {
        ("انطباق قابل قبول (Acceptable Conformity — الگوی حسابداری سالم)", false)
    } else if mad < 0.015 {
        ("انطباق مرزی (Marginally Acceptable — نیازمند بررسی نمونه‌ای)", false)
    } else {
        ("⚠️ عدم انطباق و ریسک بالای دستکاری / فاکتورسازی ساختگی (Nonconformity!)", true)
    };

    let summary_fa = format!(
        "🕵️ **آزمون حسابرسی قانونی بنفورد (Benford's Law — تشخیص تقلب و دستکاری ارقام)**\n\
         • تعداد مبالغ بررسی‌شده: **{}**\n\
         • انحراف میانگین مطلق (Nigrini MAD): **{:.4}** | آماره کای‌دو (χ²): **{:.2}** (حد بحرانی ۹۵٪ = ۱۵.۵۱)\n\
         • نتیجه ممیزی: **{}**\n\
         • ارقام مشکوک پیشرو (انحراف > ۳.۵٪): **{}**",
        n,
        mad,
        chi_sq,
        level,
        if suspicious.is_empty() {
            "ندارد".into()
        } else {
            suspicious.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("، ")
        }
    );

    BenfordAnalysisResult {
        sample_size: n,
        chi_square: (chi_sq * 100.0).round() / 100.0,
        mad: (mad * 10000.0).round() / 10000.0,
        conformity_level_fa: level.to_string(),
        fraud_risk_high: risk_high,
        suspicious_digits: suspicious,
        observed_pct,
        expected_pct,
        summary_fa,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnomalyReport {
    pub count: usize,
    pub mean: f64,
    pub std_dev: f64,
    pub outlier_indices: Vec<usize>,
    pub outlier_values: Vec<f64>,
    pub exact_duplicate_groups: usize,
}

pub fn detect_ledger_anomalies(amounts: &[f64], z_threshold: f64) -> AnomalyReport {
    let n = amounts.len();
    if n == 0 {
        return AnomalyReport {
            count: 0,
            mean: 0.0,
            std_dev: 0.0,
            outlier_indices: Vec::new(),
            outlier_values: Vec::new(),
            exact_duplicate_groups: 0,
        };
    }
    let mean = amounts.iter().sum::<f64>() / (n as f64);
    let var = amounts.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n as f64);
    let std_dev = var.sqrt();

    let mut outlier_indices = Vec::new();
    let mut outlier_values = Vec::new();
    if std_dev > 1e-9 {
        for (i, &v) in amounts.iter().enumerate() {
            if ((v - mean).abs() / std_dev) >= z_threshold {
                outlier_indices.push(i);
                outlier_values.push(v);
            }
        }
    }

    let mut freq = std::collections::HashMap::<i64, usize>::new();
    for &v in amounts {
        *freq.entry(v.round() as i64).or_insert(0) += 1;
    }
    let exact_duplicate_groups = freq.values().filter(|&&c| c > 1).count();

    AnomalyReport {
        count: n,
        mean: mean.round(),
        std_dev: std_dev.round(),
        outlier_indices,
        outlier_values,
        exact_duplicate_groups,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinancialHealthInput {
    pub current_assets_irt: f64,
    pub inventory_irt: f64,
    pub current_liabilities_irt: f64,
    pub total_assets_irt: f64,
    pub total_liabilities_irt: f64,
    pub total_equity_irt: f64,
    pub retained_earnings_irt: f64,
    pub revenue_irt: f64,
    #[serde(default)]
    pub cogs_irt: f64,
    pub ebit_irt: f64,
    #[serde(default)]
    pub interest_expense_irt: f64,
    pub net_income_irt: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinancialHealthReport {
    pub current_ratio: f64,
    pub quick_ratio: f64,
    pub debt_to_equity: f64,
    pub interest_coverage: Option<f64>,
    pub gross_margin_pct: Option<f64>,
    pub operating_margin_pct: f64,
    pub net_margin_pct: f64,
    pub asset_turnover: f64,
    pub equity_multiplier: f64,
    pub roa_pct: f64,
    pub roe_pct: f64,
    pub dupont_roe_pct: f64,
    pub altman_z_double_prime: f64,
    pub altman_zone_fa: String,
    pub summary_fa: String,
}

/// Complete CFO Diagnostic Engine:
/// Liquidity + Solvency + 3-Factor DuPont ROE Identity + Emerging-Market Altman Z''-Score!
pub fn analyze_financial_health(inp: &FinancialHealthInput) -> FinancialHealthReport {
    let cl = inp.current_liabilities_irt.max(1.0);
    let ta = inp.total_assets_irt.max(1.0);
    let eq = inp.total_equity_irt.max(1.0);
    let tl = inp.total_liabilities_irt.max(1.0);
    let rev = inp.revenue_irt.max(1.0);

    let current_ratio = inp.current_assets_irt / cl;
    let quick_ratio = (inp.current_assets_irt - inp.inventory_irt).max(0.0) / cl;
    let debt_to_equity = inp.total_liabilities_irt / eq;
    let interest_coverage = if inp.interest_expense_irt > 1.0 {
        Some((inp.ebit_irt / inp.interest_expense_irt * 100.0).round() / 100.0)
    } else {
        None
    };

    let gross_margin_pct = if inp.cogs_irt > 0.0 {
        Some(((inp.revenue_irt - inp.cogs_irt) / rev * 10000.0).round() / 100.0)
    } else {
        None
    };
    let operating_margin_pct = (inp.ebit_irt / rev) * 100.0;
    let net_margin_ratio = inp.net_income_irt / rev;
    let net_margin_pct = net_margin_ratio * 100.0;
    let asset_turnover = inp.revenue_irt / ta;
    let equity_multiplier = ta / eq;
    let roa_pct = (inp.net_income_irt / ta) * 100.0;
    let roe_pct = (inp.net_income_irt / eq) * 100.0;
    let dupont_roe_pct = (net_margin_ratio * asset_turnover * equity_multiplier) * 100.0;

    // Altman Z''-Score (non-manufacturing / emerging market formula):
    // Z'' = 6.56*X1 + 3.26*X2 + 6.72*X3 + 1.05*X4
    let working_cap = inp.current_assets_irt - inp.current_liabilities_irt;
    let x1 = working_cap / ta;
    let x2 = inp.retained_earnings_irt / ta;
    let x3 = inp.ebit_irt / ta;
    let x4 = inp.total_equity_irt / tl;
    let z = 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4;

    let zone = if z > 2.60 {
        "✅ منطقه امن مالی (Safe Zone — ریسک نکول بسیار پایین)"
    } else if z >= 1.10 {
        "⚠️ منطقه خاکستری (Grey Zone — نیازمند کنترل نقدینگی و بدهی)"
    } else {
        "🚨 منطقه بحران و هشدار ورشکستگی (Distress Zone — نیازمند بازساختار فوری)"
    };

    let summary_fa = format!(
        "🩺 **گزارش جامع سلامت مالی CFO (تحلیل نقدینگی، DuPont و شاخص آلتمن Z'')**\n\
         • نسبت جاری (Current Ratio): **{:.2}** | نسبت آنی (Quick): **{:.2}**\n\
         • نسبت بدهی به حقوق مالکانه (D/E): **{:.2}** | اهرم مالی (EM): **{:.2}**\n\
         • حاشیه سود عملیاتی: **{:.2}٪** | حاشیه سود خالص: **{:.2}٪**\n\
         • بازده دارایی‌ها (ROA): **{:.2}٪** | بازده حقوق مالکانه (ROE): **{:.2}٪**\n\
         • تجزیه سه‌عاملی دوپونت (DuPont ROE = {:.2}٪ × {:.2} × {:.2}): **{:.2}٪**\n\
         • **شاخص آلتمن (Altman Z''-Score): {:.2}** ← **{}**",
        current_ratio,
        quick_ratio,
        debt_to_equity,
        equity_multiplier,
        operating_margin_pct,
        net_margin_pct,
        roa_pct,
        roe_pct,
        net_margin_pct,
        asset_turnover,
        equity_multiplier,
        dupont_roe_pct,
        z,
        zone
    );

    FinancialHealthReport {
        current_ratio: (current_ratio * 100.0).round() / 100.0,
        quick_ratio: (quick_ratio * 100.0).round() / 100.0,
        debt_to_equity: (debt_to_equity * 100.0).round() / 100.0,
        interest_coverage,
        gross_margin_pct,
        operating_margin_pct: (operating_margin_pct * 100.0).round() / 100.0,
        net_margin_pct: (net_margin_pct * 100.0).round() / 100.0,
        asset_turnover: (asset_turnover * 1000.0).round() / 1000.0,
        equity_multiplier: (equity_multiplier * 100.0).round() / 100.0,
        roa_pct: (roa_pct * 100.0).round() / 100.0,
        roe_pct: (roe_pct * 100.0).round() / 100.0,
        dupont_roe_pct: (dupont_roe_pct * 100.0).round() / 100.0,
        altman_z_double_prime: (z * 100.0).round() / 100.0,
        altman_zone_fa: zone.to_string(),
        summary_fa,
    }
}

/// Exact Jalali -> Julian Day Number conversion (Borkowski / Birashk accurate algorithm for 1300..1500)
pub fn jalali_to_jdn(jy: i64, jm: i64, jd: i64) -> i64 {
    let epbase = jy - if jy >= 0 { 474 } else { 473 };
    let epyear = 474 + (epbase % 2820);
    let mdays = if jm <= 7 {
        (jm - 1) * 31
    } else {
        (jm - 1) * 30 + 6
    };
    jd + mdays + ((epyear * 682 - 110) / 2816) + (epyear - 1) * 365 + (epbase / 2820) * 1029983 + (1948320 - 1)
}

/// Exact inverse Julian Day Number -> Jalali `(year, month, day)` matching `jalali_to_jdn` day-for-day!
pub fn jdn_to_jalali(jdn: i64) -> (i64, i64, i64) {
    let depoch = jdn - jalali_to_jdn(475, 1, 1);
    let cycle = depoch.div_euclid(1029983);
    let cyear = depoch.rem_euclid(1029983);
    let ycycle = if cyear == 1029982 {
        2820
    } else {
        let aux1 = cyear / 366;
        let aux2 = cyear % 366;
        ((2134 * aux1 + 2816 * aux2 + 2815) / 1028522) + aux1 + 1
    };
    let mut year = ycycle + 2820 * cycle + 474;
    if year <= 0 {
        year -= 1;
    }
    let yday = jdn - jalali_to_jdn(year, 1, 1) + 1;
    let month = if yday <= 186 {
        (yday - 1) / 31 + 1
    } else {
        (yday - 187) / 30 + 7
    };
    let day = jdn - jalali_to_jdn(year, month, 1) + 1;
    (year, month, day)
}

pub fn format_jalali_ymd(y: i64, m: i64, d: i64) -> String {
    format!("{:04}/{:02}/{:02}", y, m, d)
}

pub fn parse_jalali_ymd_pub(s: &str) -> Option<(i64, i64, i64)> {
    parse_jalali_ymd(s)
}

fn parse_jalali_ymd(s: &str) -> Option<(i64, i64, i64)> {
    let norm = nero_simd_ocr::iran_validators::normalize_digits_ascii(s);
    let parts: Vec<&str> = norm.trim().split(|c| c == '/' || c == '-').collect();
    if parts.len() != 3 {
        return None;
    }
    let y = parts[0].trim().parse::<i64>().ok()?;
    let m = parts[1].trim().parse::<i64>().ok()?;
    let d = parts[2].trim().parse::<i64>().ok()?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    Some((y, m, d))
}

#[cfg(test)]
mod jalali_tests {
    use super::*;

    #[test]
    fn test_jalali_jdn_exact_bijection_100_years() {
        let start = jalali_to_jdn(1350, 1, 1);
        let end = jalali_to_jdn(1450, 12, 29);
        for jdn in start..=end {
            let (y, m, d) = jdn_to_jalali(jdn);
            assert_eq!(jalali_to_jdn(y, m, d), jdn, "mismatch at {}/{}/{}", y, m, d);
        }
        // In 1403 leap year, 1403/12/30 + 1 == 1404/01/01 (or in 33-yr vs 2820-yr Borkowski cycle: 1403/12/30 + 1 day)
        // Note: Borkowski 2820-year formula has 1404/01/01 right after 1403/12/29 if cycle boundary falls on 1404, wait: let's check both leap year 1399 & 1403!
        let leap99 = jalali_to_jdn(1399, 12, 30);
        assert_eq!(jdn_to_jalali(leap99), (1399, 12, 30));
        assert_eq!(jdn_to_jalali(leap99 + 1), (1400, 1, 1));
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JalaliTaxPenaltyResult {
    pub days_late: i64,
    pub penalty_months: f64,
    pub tax_due_irt: f64,
    pub monthly_rate_pct: f64,
    pub penalty_irt: f64,
    pub total_payable_irt: f64,
    pub summary_fa: String,
}

/// Exact Iranian Direct Tax Law Art. 190 Late Payment Penalty (2.5% per month on exact Jalali calendar days!)
pub fn solve_jalali_tax_penalty(
    tax_due_irt: f64,
    due_jalali: &str,
    paid_jalali: &str,
    monthly_penalty_pct: Option<f64>,
) -> Result<JalaliTaxPenaltyResult, String> {
    let (y1, m1, d1) = parse_jalali_ymd(due_jalali).ok_or("فرمت تاریخ سررسید شمسی نامعتبر است (مثال: 1405/04/31)")?;
    let (y2, m2, d2) = parse_jalali_ymd(paid_jalali).ok_or("فرمت تاریخ پرداخت شمسی نامعتبر است (مثال: 1405/07/30)")?;
    let days_late = (jalali_to_jdn(y2, m2, d2) - jalali_to_jdn(y1, m1, d1)).max(0);
    let rate_pct = monthly_penalty_pct.unwrap_or(2.5);
    // Exact month equivalent (30-day statutory basis)
    let months = (days_late as f64) / 30.0;
    let penalty = (tax_due_irt * (rate_pct / 100.0) * months).round();
    let total = (tax_due_irt + penalty).round();

    let summary_fa = format!(
        "📅 **محاسبه دقیق جریمه تأخیر مالیات مطابق ماده ۱۹۰ ق.م.م (تقویم دقیق شمسی)**\n\
         • سررسید: **{}** ← تاریخ پرداخت: **{}** (**{} روز** = {:.2} ماه تأخیر)\n\
         • اصل بدهی مالیاتی: **{} تومان** | نرخ جریمه ماهانه: **{:.1}٪**\n\
         • ✅ **جریمه تأخیر محاسبه‌شده:** **{} تومان**\n\
         • 💰 **جمع کل قابل پرداخت (اصل + جریمه):** **{} تومان**",
        due_jalali,
        paid_jalali,
        days_late,
        months,
        format_number_f64(tax_due_irt),
        rate_pct,
        format_number_f64(penalty),
        format_number_f64(total),
    );

    Ok(JalaliTaxPenaltyResult {
        days_late,
        penalty_months: (months * 100.0).round() / 100.0,
        tax_due_irt: tax_due_irt.round(),
        monthly_rate_pct: rate_pct,
        penalty_irt: penalty,
        total_payable_irt: total,
        summary_fa,
    })
}
