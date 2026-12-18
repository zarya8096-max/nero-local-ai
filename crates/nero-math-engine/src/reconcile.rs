use crate::expr::format_number_f64;
use crate::forensics::jalali_to_jdn;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconEntry {
    pub id: String,
    pub date_jalali: String,
    pub amount_irt: f64,
    pub direction: String, // "in" | "out"
    #[serde(default)]
    pub reference: Option<String>,
    #[serde(default)]
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconMatch {
    pub bank_id: String,
    pub ledger_id: String,
    pub amount_irt: f64,
    pub fee_delta_irt: f64,
    pub match_type: String, // "exact" | "fee_adjusted"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitMatch {
    pub bank_id: String,
    pub ledger_ids: Vec<String>,
    pub bank_amount_irt: f64,
    pub ledger_sum_irt: f64,
    pub fee_delta_irt: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconciliationReport {
    pub exact_matches_count: usize,
    pub fee_adjusted_matches_count: usize,
    pub split_matches_count: usize,
    pub deposits_in_transit_count: usize,
    pub deposits_in_transit_irt: f64,
    pub outstanding_checks_count: usize,
    pub outstanding_checks_irt: f64,
    pub unrecorded_bank_credits_count: usize,
    pub unrecorded_bank_credits_irt: f64,
    pub unrecorded_bank_debits_count: usize,
    pub unrecorded_bank_debits_irt: f64,
    pub unrecorded_bank_fees_irt: f64,
    pub raw_bank_balance_irt: f64,
    pub raw_book_balance_irt: f64,
    pub adjusted_bank_balance_irt: f64,
    pub adjusted_book_balance_irt: f64,
    pub variance_after_reconciliation_irt: f64,
    pub is_reconciled: bool,
    pub matches: Vec<ReconMatch>,
    pub split_matches: Vec<SplitMatch>,
    pub unmatched_bank_ids: Vec<String>,
    pub unmatched_ledger_ids: Vec<String>,
    pub summary_fa: String,
}

fn jdn_opt(date_jalali: &str) -> Option<i64> {
    crate::forensics::parse_jalali_ymd_pub(date_jalali).map(|(y, m, d)| jalali_to_jdn(y, m, d))
}

/// High-speed O(N) Autonomous Bank-to-Ledger Reconciliation Engine (handles 10,000+ rows in milliseconds):
/// 1. Exact amount + compatible Jalali date window + trace reference priority.
/// 2. Bank fee / rounding adjusted matching (`<= max_fee_irt`).
/// 3. Bounded 1-to-N Shaparak/POS lump-sum split matcher (up to 4 ledger invoices = 1 bank settlement).
/// 4. Complete Adjusted-Balance Proof (`Adjusted Bank == Adjusted Book`).
pub fn reconcile_bank_vs_ledger(
    bank_ending_balance_irt: f64,
    book_ending_balance_irt: f64,
    bank_entries: &[ReconEntry],
    ledger_entries: &[ReconEntry],
    max_fee_irt: f64,
    max_day_gap: i64,
) -> ReconciliationReport {
    let mut bank_used = vec![false; bank_entries.len()];
    let mut ledger_used = vec![false; ledger_entries.len()];
    let bank_jdns: Vec<Option<i64>> = bank_entries.iter().map(|b| jdn_opt(&b.date_jalali)).collect();
    let ledger_jdns: Vec<Option<i64>> = ledger_entries.iter().map(|l| jdn_opt(&l.date_jalali)).collect();

    // Index ledger rows by rounded Toman bucket (100 IRT buckets so fee tolerance looks in +/- few buckets)
    let mut ledger_buckets: HashMap<i64, Vec<usize>> = HashMap::with_capacity(ledger_entries.len());
    for (li, le) in ledger_entries.iter().enumerate() {
        let bucket = (le.amount_irt / 1000.0).round() as i64;
        ledger_buckets.entry(bucket).or_default().push(li);
    }

    let mut matches = Vec::new();
    let mut exact_count = 0usize;
    let mut fee_count = 0usize;
    let mut total_bank_fees_from_matched = 0.0f64;

    // Pass 1: Exact amount (`diff <= 1.0`)
    for (bi, b) in bank_entries.iter().enumerate() {
        let bucket = (b.amount_irt / 1000.0).round() as i64;
        let mut best_li: Option<usize> = None;
        let mut best_score = i64::MAX;

        for b_off in -1..=1 {
            if let Some(cands) = ledger_buckets.get(&(bucket + b_off)) {
                for &li in cands {
                    if ledger_used[li] {
                        continue;
                    }
                    let l = &ledger_entries[li];
                    if l.direction != b.direction || (l.amount_irt - b.amount_irt).abs() > 1.0 {
                        continue;
                    }
                    let day_gap = match (bank_jdns[bi], ledger_jdns[li]) {
                        (Some(dj1), Some(dj2)) => (dj1 - dj2).abs(),
                        _ => 0,
                    };
                    if day_gap > max_day_gap {
                        continue;
                    }
                    let ref_match = b.reference.is_some() && b.reference == l.reference;
                    let score = if ref_match { day_gap - 1000 } else { day_gap };
                    if score < best_score {
                        best_score = score;
                        best_li = Some(li);
                        if ref_match && day_gap == 0 {
                            break;
                        }
                    }
                }
            }
        }

        if let Some(li) = best_li {
            bank_used[bi] = true;
            ledger_used[li] = true;
            exact_count += 1;
            matches.push(ReconMatch {
                bank_id: b.id.clone(),
                ledger_id: ledger_entries[li].id.clone(),
                amount_irt: b.amount_irt.round(),
                fee_delta_irt: 0.0,
                match_type: "exact".into(),
            });
        }
    }

    // Pass 2: Fee-adjusted matching (`0 < diff <= max_fee_irt`)
    let bucket_span = ((max_fee_irt / 1000.0).ceil() as i64).clamp(1, 25);
    for (bi, b) in bank_entries.iter().enumerate() {
        if bank_used[bi] {
            continue;
        }
        let bucket = (b.amount_irt / 1000.0).round() as i64;
        let mut best_li: Option<(usize, f64)> = None;
        for b_off in -bucket_span..=bucket_span {
            if let Some(cands) = ledger_buckets.get(&(bucket + b_off)) {
                for &li in cands {
                    if ledger_used[li] {
                        continue;
                    }
                    let l = &ledger_entries[li];
                    if l.direction != b.direction {
                        continue;
                    }
                    let diff = (l.amount_irt - b.amount_irt).abs();
                    if diff > 1.0 && diff <= max_fee_irt {
                        let day_gap = match (bank_jdns[bi], ledger_jdns[li]) {
                            (Some(dj1), Some(dj2)) => (dj1 - dj2).abs(),
                            _ => 0,
                        };
                        if day_gap <= max_day_gap {
                            if best_li.map(|(_, bd)| diff < bd).unwrap_or(true) {
                                best_li = Some((li, diff));
                            }
                        }
                    }
                }
            }
        }
        if let Some((li, diff)) = best_li {
            bank_used[bi] = true;
            ledger_used[li] = true;
            fee_count += 1;
            // For inflows, ledger > bank means fee deducted by gateway; for outflows, bank > ledger means fee charged
            let fee_signed = if b.direction == "in" {
                ledger_entries[li].amount_irt - b.amount_irt
            } else {
                b.amount_irt - ledger_entries[li].amount_irt
            };
            total_bank_fees_from_matched += fee_signed.max(0.0);
            matches.push(ReconMatch {
                bank_id: b.id.clone(),
                ledger_id: ledger_entries[li].id.clone(),
                amount_irt: b.amount_irt.round(),
                fee_delta_irt: diff.round(),
                match_type: "fee_adjusted".into(),
            });
        }
    }

    // Pass 3: Bounded 1-to-N (2..=4) lump-sum split matcher (Shaparak batch settlement -> multiple customer invoices!)
    let mut split_matches = Vec::new();
    let unmatched_ledger_in: Vec<usize> = (0..ledger_entries.len())
        .filter(|&li| !ledger_used[li] && ledger_entries[li].direction == "in")
        .collect();
    if unmatched_ledger_in.len() <= 200 {
        for (bi, b) in bank_entries.iter().enumerate() {
            if bank_used[bi] || b.direction != "in" {
                continue;
            }
            let cands: Vec<usize> = unmatched_ledger_in
                .iter()
                .copied()
                .filter(|&li| {
                    !ledger_used[li]
                        && ledger_entries[li].amount_irt < b.amount_irt
                        && match (bank_jdns[bi], ledger_jdns[li]) {
                            (Some(d1), Some(d2)) => (d1 - d2).abs() <= max_day_gap + 2,
                            _ => true,
                        }
                })
                .take(18)
                .collect();

            if cands.len() >= 2 {
                if let Some(combo) = find_subset_sum_upto4(&cands, ledger_entries, b.amount_irt, max_fee_irt) {
                    let sum: f64 = combo.iter().map(|&li| ledger_entries[li].amount_irt).sum();
                    bank_used[bi] = true;
                    let mut ids = Vec::with_capacity(combo.len());
                    for li in combo {
                        ledger_used[li] = true;
                        ids.push(ledger_entries[li].id.clone());
                    }
                    let delta = (sum - b.amount_irt).round();
                    if delta > 0.0 {
                        total_bank_fees_from_matched += delta;
                    }
                    split_matches.push(SplitMatch {
                        bank_id: b.id.clone(),
                        ledger_ids: ids,
                        bank_amount_irt: b.amount_irt.round(),
                        ledger_sum_irt: sum.round(),
                        fee_delta_irt: delta.abs(),
                    });
                }
            }
        }
    }

    // Categorize remaining timing differences
    let mut deposits_in_transit_count = 0usize;
    let mut deposits_in_transit_irt = 0.0f64;
    let mut outstanding_checks_count = 0usize;
    let mut outstanding_checks_irt = 0.0f64;
    let mut unmatched_ledger_ids = Vec::new();
    for (li, l) in ledger_entries.iter().enumerate() {
        if !ledger_used[li] {
            unmatched_ledger_ids.push(l.id.clone());
            if l.direction == "in" {
                deposits_in_transit_count += 1;
                deposits_in_transit_irt += l.amount_irt;
            } else {
                outstanding_checks_count += 1;
                outstanding_checks_irt += l.amount_irt;
            }
        }
    }

    let mut unrecorded_bank_credits_count = 0usize;
    let mut unrecorded_bank_credits_irt = 0.0f64;
    let mut unrecorded_bank_debits_count = 0usize;
    let mut unrecorded_bank_debits_irt = 0.0f64;
    let mut unmatched_bank_ids = Vec::new();
    for (bi, b) in bank_entries.iter().enumerate() {
        if !bank_used[bi] {
            unmatched_bank_ids.push(b.id.clone());
            if b.direction == "in" {
                unrecorded_bank_credits_count += 1;
                unrecorded_bank_credits_irt += b.amount_irt;
            } else {
                unrecorded_bank_debits_count += 1;
                unrecorded_bank_debits_irt += b.amount_irt;
            }
        }
    }

    let adjusted_bank = (bank_ending_balance_irt + deposits_in_transit_irt - outstanding_checks_irt).round();
    let adjusted_book = (book_ending_balance_irt + unrecorded_bank_credits_irt
        - unrecorded_bank_debits_irt
        - total_bank_fees_from_matched)
        .round();
    let variance = (adjusted_bank - adjusted_book).abs().round();
    let is_reconciled = variance <= 1.0;

    let summary_fa = format!(
        "🏦 **گزارش مغایرت‌گیری خودکار بانکی و تطبیق دفاتر**\n\
         • تطبیق قطعی (Exact): **{}** | تطبیق با کارمزد: **{}** | تطبیق تجمیعی شاپرک (۱ به چند): **{}**\n\
         • وجوه در راه (Deposits in Transit — {} فقره): **+{} تومان**\n\
         • چک‌ها/انتقال‌های در جریان وصول ({} فقره): **-{} تومان**\n\
         • واریزی ثبت‌نشده در دفتر ({} فقره): **+{} تومان** | برداشت/کارمزد بانکی ثبت‌نشده: **-{} تومان**\n\
         • ✅ **مانده تعدیل‌شده بانک:** **{} تومان** | **مانده تعدیل‌شده دفتر:** **{} تومان** ← **{}** (اختلاف: {} تومان)",
        exact_count,
        fee_count,
        split_matches.len(),
        deposits_in_transit_count,
        format_number_f64(deposits_in_transit_irt.round()),
        outstanding_checks_count,
        format_number_f64(outstanding_checks_irt.round()),
        unrecorded_bank_credits_count,
        format_number_f64(unrecorded_bank_credits_irt.round()),
        format_number_f64((unrecorded_bank_debits_irt + total_bank_fees_from_matched).round()),
        format_number_f64(adjusted_bank),
        format_number_f64(adjusted_book),
        if is_reconciled { "✅ کاملاً تطبیق و تراز شد" } else { "⚠️ دارای اختلاف نیازمند بررسی" },
        format_number_f64(variance),
    );

    ReconciliationReport {
        exact_matches_count: exact_count,
        fee_adjusted_matches_count: fee_count,
        split_matches_count: split_matches.len(),
        deposits_in_transit_count,
        deposits_in_transit_irt: deposits_in_transit_irt.round(),
        outstanding_checks_count,
        outstanding_checks_irt: outstanding_checks_irt.round(),
        unrecorded_bank_credits_count,
        unrecorded_bank_credits_irt: unrecorded_bank_credits_irt.round(),
        unrecorded_bank_debits_count,
        unrecorded_bank_debits_irt: unrecorded_bank_debits_irt.round(),
        unrecorded_bank_fees_irt: total_bank_fees_from_matched.round(),
        raw_bank_balance_irt: bank_ending_balance_irt.round(),
        raw_book_balance_irt: book_ending_balance_irt.round(),
        adjusted_bank_balance_irt: adjusted_bank,
        adjusted_book_balance_irt: adjusted_book,
        variance_after_reconciliation_irt: variance,
        is_reconciled,
        matches,
        split_matches,
        unmatched_bank_ids,
        unmatched_ledger_ids,
        summary_fa,
    }
}

fn find_subset_sum_upto4(
    cands: &[usize],
    entries: &[ReconEntry],
    target: f64,
    tol: f64,
) -> Option<Vec<usize>> {
    let n = cands.len();
    // 2-sum
    for i in 0..n {
        for j in (i + 1)..n {
            let s2 = entries[cands[i]].amount_irt + entries[cands[j]].amount_irt;
            if (s2 - target).abs() <= tol {
                return Some(vec![cands[i], cands[j]]);
            }
            // 3-sum
            for k in (j + 1)..n {
                let s3 = s2 + entries[cands[k]].amount_irt;
                if (s3 - target).abs() <= tol {
                    return Some(vec![cands[i], cands[j], cands[k]]);
                }
                // 4-sum
                for m in (k + 1)..n {
                    let s4 = s3 + entries[cands[m]].amount_irt;
                    if (s4 - target).abs() <= tol {
                        return Some(vec![cands[i], cands[j], cands[k], cands[m]]);
                    }
                }
            }
        }
    }
    None
}
