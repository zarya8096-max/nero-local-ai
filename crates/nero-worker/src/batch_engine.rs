use crate::classifier::{classify_iranian_financial_text, LiveAppCatalog};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use nero_simd_ocr::iran_validators::normalize_digits_ascii;
use nero_simd_ocr::persian_fast::fast_parse_persian_financial_text;
use nero_simd_ocr::simd_img::enhance_receipt_image_bytes;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NamedImageInput {
    pub filename: String,
    pub image_base64: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BulkBatchRequest {
    #[serde(default)]
    pub raw_texts: Vec<String>,
    pub csv_content: Option<String>,
    #[serde(default)]
    pub images: Vec<NamedImageInput>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrganizedWorkItem {
    pub fingerprint: String,
    pub kind: String, // "income" | "expense" | "transfer"
    pub amount_toman: f64,
    pub original_unit: String,
    pub raw_amount_was_rial: bool,
    pub title: String,
    pub merchant: Option<String>,
    pub bank_name: Option<String>,
    pub to_bank_name: Option<String>,
    pub jalali_date: Option<String>,
    pub category_hint: String,
    pub gl_code: String,
    pub matched_account_id: Option<String>,
    pub matched_to_account_id: Option<String>,
    pub matched_category_id: Option<String>,
    pub source_file: Option<String>,
    pub raw_excerpt: String,
    pub confidence: f32,
    pub needs_llm_review: bool,
    pub simd_processing_us: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enhanced_image_base64: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchWorkReport {
    pub total_raw_inputs: usize,
    pub organized_count: usize,
    pub duplicates_removed: usize,
    pub transfers_paired: usize,
    pub images_simd_enhanced: usize,
    pub needs_llm_count: usize,
    pub total_income_irt: f64,
    pub total_expense_irt: f64,
    pub total_transfer_irt: f64,
    pub elapsed_us: u64,
    pub throughput_items_per_sec: f64,
    pub items: Vec<OrganizedWorkItem>,
}

pub fn build_tx_fingerprint(kind: &str, amount_toman: f64, jalali_date: Option<&str>, bank_name: Option<&str>, title: &str) -> String {
    let prefix: String = title.chars().filter(|c| !c.is_whitespace()).take(18).collect();
    format!(
        "{}|{}|{}|{}|{}",
        kind,
        amount_toman.round() as i64,
        jalali_date.unwrap_or("-"),
        bank_name.unwrap_or("-"),
        prefix
    )
}

/// Splits pasted multi-SMS dumps (empty lines, `---`, `===`, or consecutive SMS lines) into clean individual chunks!
pub fn split_bulk_persian_sms_blob(blob: &str) -> Vec<String> {
    let trimmed = blob.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut cur = String::new();

    for line in trimmed.lines() {
        let l = line.trim();
        let is_sep = l.is_empty() || l.starts_with("---") || l.starts_with("===") || l.starts_with("***");
        if is_sep {
            if !cur.trim().is_empty() {
                chunks.push(cur.trim().to_string());
                cur.clear();
            }
            continue;
        }
        // Heuristic: if current buffer already has an amount/date AND this new line starts a fresh bank SMS ("بانک " / "برداشت" / "واریز"), flush!
        let cur_has_num = cur.chars().filter(|c| c.is_ascii_digit() || ('۰'..='۹').contains(c)).count() >= 5;
        let line_starts_sms = (l.starts_with("بانک ") || l.starts_with("بلوبانک") || l.starts_with("واریز") || l.starts_with("برداشت"))
            && cur_has_num
            && cur.lines().count() >= 2;
        if line_starts_sms {
            chunks.push(cur.trim().to_string());
            cur.clear();
        }
        if !cur.is_empty() {
            cur.push('\n');
        }
        cur.push_str(l);
    }
    if !cur.trim().is_empty() {
        chunks.push(cur.trim().to_string());
    }
    chunks
}

fn parse_csv_line(line: &str, delim: char) -> Vec<String> {
    let mut cols = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    for ch in line.chars() {
        if ch == '"' {
            in_quotes = !in_quotes;
        } else if ch == delim && !in_quotes {
            cols.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    cols.push(cur.trim().to_string());
    cols
}

fn parse_num_cell(s: &str) -> f64 {
    let ascii = normalize_digits_ascii(s);
    let clean: String = ascii.chars().filter(|c| c.is_ascii_digit() || *c == '.').collect();
    clean.parse::<f64>().unwrap_or(0.0)
}

/// Parses Iranian bank CSV exports (`تاریخ`, `شرح`, `بدهکار`/`برداشت`, `بستانکار`/`واریز`, `مبلغ`) with automatic Rial->Toman detection.
pub fn parse_iranian_bank_csv(csv: &str, catalog: Option<&LiveAppCatalog>) -> Vec<OrganizedWorkItem> {
    let lines: Vec<&str> = csv.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    if lines.len() < 2 {
        return Vec::new();
    }
    let delim = if lines[0].contains(';') && !lines[0].contains(',') { ';' } else if lines[0].contains('\t') { '\t' } else { ',' };
    let headers: Vec<String> = parse_csv_line(lines[0], delim).into_iter().map(|h| h.replace('\u{feff}', "").to_lowercase()).collect();

    let date_idx = headers.iter().position(|h| h.contains("تاریخ") || h.contains("date"));
    let desc_idx = headers.iter().position(|h| h.contains("شرح") || h.contains("توضیح") || h.contains("desc") || h.contains("title") || h.contains("بابت"));
    let debit_idx = headers.iter().position(|h| h.contains("بدهکار") || h.contains("برداشت") || h.contains("debit") || h.contains("withdraw"));
    let credit_idx = headers.iter().position(|h| h.contains("بستانکار") || h.contains("واریز") || h.contains("credit") || h.contains("deposit"));
    let amt_idx = headers.iter().position(|h| h == "مبلغ" || h == "amount" || h.contains("مبلغ"));
    let header_rial = headers.iter().any(|h| h.contains("ریال") || h.contains("irr"));
    let header_toman = headers.iter().any(|h| h.contains("تومان") || h.contains("irt"));

    lines[1..]
        .par_iter()
        .filter_map(|line| {
            let cols = parse_csv_line(line, delim);
            let date_val = date_idx.and_then(|i| cols.get(i)).cloned().filter(|s| !s.is_empty()).map(|d| normalize_digits_ascii(&d));
            let desc_val = desc_idx.and_then(|i| cols.get(i)).cloned().unwrap_or_else(|| line.to_string());

            let dr = debit_idx.and_then(|i| cols.get(i)).map(|s| parse_num_cell(s)).unwrap_or(0.0);
            let cr = credit_idx.and_then(|i| cols.get(i)).map(|s| parse_num_cell(s)).unwrap_or(0.0);
            let (kind, raw_amt) = if cr > 0.0 && dr == 0.0 {
                ("income", cr)
            } else if dr > 0.0 {
                ("expense", dr)
            } else if let Some(ai) = amt_idx {
                let v = cols.get(ai).map(|s| parse_num_cell(s)).unwrap_or(0.0);
                let is_inc = line.contains("واریز") || line.contains("بستانکار") || line.contains('+');
                (if is_inc { "income" } else { "expense" }, v)
            } else {
                return None;
            };
            if raw_amt <= 0.0 {
                return None;
            }
            let is_rial = header_rial && !header_toman;
            let amt_toman = if is_rial { (raw_amt / 10.0).round() } else { raw_amt.round() };
            let cls = classify_iranian_financial_text(&desc_val, kind, None, "هزینه جاری", if kind == "income" { "4100" } else { "6100" }, catalog);
            let fp = build_tx_fingerprint(kind, amt_toman, date_val.as_deref(), None, &cls.clean_title);

            Some(OrganizedWorkItem {
                fingerprint: fp,
                kind: kind.to_string(),
                amount_toman: amt_toman,
                original_unit: if is_rial { "IRR".into() } else { "IRT".into() },
                raw_amount_was_rial: is_rial,
                title: cls.clean_title,
                merchant: cls.merchant,
                bank_name: None,
                to_bank_name: None,
                jalali_date: date_val,
                category_hint: cls.category_hint,
                gl_code: cls.gl_code,
                matched_account_id: cls.matched_account_id,
                matched_to_account_id: None,
                matched_category_id: cls.matched_category_id,
                source_file: Some("statement.csv".into()),
                raw_excerpt: line.chars().take(180).collect(),
                confidence: cls.confidence,
                needs_llm_review: false,
                simd_processing_us: None,
                enhanced_image_base64: None,
            })
        })
        .collect()
}

/// Multi-core parallel bulk batch organizer:
/// 1. Splits multi-SMS blobs & CSV statements.
/// 2. Runs parallel SIMD preprocessing across ALL receipt/POS images AND parallel text extraction across ALL SMS messages using `rayon`.
/// 3. Deduplicates against both batch duplicates AND live app ledger fingerprints.
/// 4. Automatically pairs matching card-to-card / Paya `(expense, income)` legs into a single `transfer` so balances are never double-counted!
pub fn process_bulk_batch(
    req: &BulkBatchRequest,
    catalog: Option<&LiveAppCatalog>,
    existing_fingerprints: &HashSet<String>,
) -> BatchWorkReport {
    let t0 = Instant::now();

    // Expand any giant pasted SMS blobs cleanly
    let expanded_texts: Vec<String> = req
        .raw_texts
        .iter()
        .flat_map(|t| split_bulk_persian_sms_blob(t))
        .collect();

    // Stage 1: Multi-Core Parallel Text / SMS Parsing + Classification
    let text_items: Vec<OrganizedWorkItem> = expanded_texts
        .par_iter()
        .map(|txt| {
            if let Some(parsed) = fast_parse_persian_financial_text(txt) {
                let cls = classify_iranian_financial_text(
                    txt,
                    &parsed.kind,
                    parsed.bank_name.as_deref(),
                    &parsed.suggested_category,
                    &parsed.suggested_gl_code,
                    catalog,
                );
                let fp = build_tx_fingerprint(
                    &parsed.kind,
                    parsed.amount_toman,
                    parsed.jalali_date.as_deref(),
                    parsed.bank_name.as_deref(),
                    &cls.clean_title,
                );
                OrganizedWorkItem {
                    fingerprint: fp,
                    kind: parsed.kind,
                    amount_toman: parsed.amount_toman,
                    original_unit: if parsed.raw_amount_was_rial { "IRR".into() } else { "IRT".into() },
                    raw_amount_was_rial: parsed.raw_amount_was_rial,
                    title: cls.clean_title,
                    merchant: cls.merchant,
                    bank_name: parsed.bank_name,
                    to_bank_name: None,
                    jalali_date: parsed.jalali_date,
                    category_hint: cls.category_hint,
                    gl_code: cls.gl_code,
                    matched_account_id: cls.matched_account_id,
                    matched_to_account_id: None,
                    matched_category_id: cls.matched_category_id,
                    source_file: None,
                    raw_excerpt: txt.chars().take(180).collect(),
                    confidence: cls.confidence,
                    needs_llm_review: false,
                    simd_processing_us: None,
                    enhanced_image_base64: None,
                }
            } else {
                // Ambiguous note needing optional LLM review
                OrganizedWorkItem {
                    fingerprint: build_tx_fingerprint("expense", 0.0, None, None, txt),
                    kind: "expense".into(),
                    amount_toman: 0.0,
                    original_unit: "IRT".into(),
                    raw_amount_was_rial: false,
                    title: txt.lines().next().unwrap_or("متن نیازمند بررسی").chars().take(50).collect(),
                    merchant: None,
                    bank_name: None,
                    to_bank_name: None,
                    jalali_date: None,
                    category_hint: "نیازمند بررسی هوشمند".into(),
                    gl_code: "6100".into(),
                    matched_account_id: None,
                    matched_to_account_id: None,
                    matched_category_id: None,
                    source_file: None,
                    raw_excerpt: txt.chars().take(180).collect(),
                    confidence: 0.35,
                    needs_llm_review: true,
                    simd_processing_us: None,
                    enhanced_image_base64: None,
                }
            }
        })
        .collect();

    // Stage 2: CSV Statement Parsing
    let csv_items = req
        .csv_content
        .as_deref()
        .map(|c| parse_iranian_bank_csv(c, catalog))
        .unwrap_or_default();

    // Stage 3: Multi-Core Parallel SIMD Image Preprocessing (Shadow Flat-Fielding + Unsharp + AVX2/NEON Otsu)
    let image_items: Vec<OrganizedWorkItem> = req
        .images
        .par_iter()
        .filter_map(|img_in| {
            let cleaned = img_in.image_base64.split("base64,").last().unwrap_or(&img_in.image_base64).trim();
            let raw_bytes = B64.decode(cleaned).ok()?;
            let rep = enhance_receipt_image_bytes(&raw_bytes).ok()?;
            let enhanced_b64 = B64.encode(&rep.enhanced_png_bytes);
            Some(OrganizedWorkItem {
                fingerprint: format!("img|{}|{}x{}", img_in.filename, rep.output_width, rep.output_height),
                kind: "expense".into(),
                amount_toman: 0.0,
                original_unit: "IRT".into(),
                raw_amount_was_rial: false,
                title: format!("رسید تصویری ({})", img_in.filename),
                merchant: None,
                bank_name: None,
                to_bank_name: None,
                jalali_date: None,
                category_hint: "رسید تصویری (آماده Vision OCR)".into(),
                gl_code: "6100".into(),
                matched_account_id: catalog.and_then(|c| c.accounts.first()).map(|a| a.id.clone()),
                matched_to_account_id: None,
                matched_category_id: None,
                source_file: Some(img_in.filename.clone()),
                raw_excerpt: format!("SIMD {} ({}x{}, {}µs)", rep.simd_backend, rep.output_width, rep.output_height, rep.processing_us),
                confidence: 0.50,
                needs_llm_review: true,
                simd_processing_us: Some(rep.processing_us),
                enhanced_image_base64: Some(enhanced_b64),
            })
        })
        .collect();

    let images_simd_enhanced = image_items.len();
    let total_raw_inputs = expanded_texts.len() + csv_items.len() + req.images.len();

    // Combine all parsed candidates
    let mut combined = Vec::with_capacity(text_items.len() + csv_items.len() + image_items.len());
    combined.extend(text_items);
    combined.extend(csv_items);
    combined.extend(image_items);

    // Stage 4: Exact Deduplication (within batch + against live app transactions!)
    let mut seen = existing_fingerprints.clone();
    let mut deduped = Vec::with_capacity(combined.len());
    let mut duplicates_removed = 0usize;

    for item in combined {
        if item.needs_llm_review && item.source_file.is_some() {
            // Keep distinct images even if raw text wasn't parsed yet
            if seen.insert(item.fingerprint.clone()) {
                deduped.push(item);
            } else {
                duplicates_removed += 1;
            }
            continue;
        }
        if !item.needs_llm_review && item.amount_toman <= 0.0 {
            continue;
        }
        if seen.insert(item.fingerprint.clone()) {
            deduped.push(item);
        } else {
            duplicates_removed += 1;
        }
    }

    // Stage 5: Card-to-Card & Interbank Transfer-Pair Matcher!
    // Matches an `expense` on Bank A and an `income` on Bank B (different accounts) of the same amount (<= 1,500 IRT fee delta) on the same date into one clean `transfer`!
    let mut consumed = vec![false; deduped.len()];
    let mut exp_by_amt: HashMap<i64, Vec<usize>> = HashMap::new();
    for (idx, it) in deduped.iter().enumerate() {
        if it.kind == "expense" && !it.needs_llm_review && it.amount_toman >= 10_000.0 {
            exp_by_amt.entry((it.amount_toman / 1_000.0).round() as i64).or_default().push(idx);
        }
    }

    let mut paired_transfers = Vec::new();
    let mut transfers_paired = 0usize;

    for inc_idx in 0..deduped.len() {
        if consumed[inc_idx] || deduped[inc_idx].kind != "income" || deduped[inc_idx].needs_llm_review {
            continue;
        }
        let inc_amt = deduped[inc_idx].amount_toman;
        if inc_amt < 10_000.0 {
            continue;
        }
        let bucket = (inc_amt / 1_000.0).round() as i64;
        let mut matched_exp: Option<usize> = None;
        'bucket_loop: for b in (bucket - 2)..=(bucket + 2) {
            if let Some(cands) = exp_by_amt.get(&b) {
                for &exp_idx in cands {
                    if consumed[exp_idx] { continue; }
                    let exp = &deduped[exp_idx];
                    let inc = &deduped[inc_idx];
                    let diff = (exp.amount_toman - inc.amount_toman).abs();
                    // Identical or within small Card-to-Card / Paya transfer fee (<= 1,500 IRT), AND distinct banks/accounts, AND compatible date!
                    let same_date = match (&exp.jalali_date, &inc.jalali_date) {
                        (Some(d1), Some(d2)) => d1 == d2,
                        _ => true,
                    };
                    let distinct_bank = match (&exp.bank_name, &inc.bank_name) {
                        (Some(b1), Some(b2)) => b1 != b2,
                        _ => false,
                    };
                    if diff <= 1_500.0 && same_date && distinct_bank {
                        matched_exp = Some(exp_idx);
                        break 'bucket_loop;
                    }
                }
            }
        }
        if let Some(exp_idx) = matched_exp {
            consumed[exp_idx] = true;
            consumed[inc_idx] = true;
            let exp = &deduped[exp_idx];
            let inc = &deduped[inc_idx];
            let from_b = exp.bank_name.clone().unwrap_or_else(|| "حساب مبدا".into());
            let to_b = inc.bank_name.clone().unwrap_or_else(|| "حساب مقصد".into());
            let mut from_acc = exp.matched_account_id.clone();
            let mut to_acc = inc.matched_account_id.clone();
            if from_acc.is_some() && from_acc == to_acc {
                if let Some(cat) = catalog {
                    // Pick a distinct real IRT account when one bank didn't exist by exact name in the live app
                    if inc.bank_name.as_deref().map(|b| !b.contains("بلو")).unwrap_or(true) {
                        if let Some(alt) = cat.accounts.iter().find(|a| Some(&a.id) != from_acc.as_ref() && (a.currency == "IRT" || a.currency.is_empty())) {
                            to_acc = Some(alt.id.clone());
                        }
                    } else if let Some(alt) = cat.accounts.iter().find(|a| Some(&a.id) != to_acc.as_ref() && (a.currency == "IRT" || a.currency.is_empty())) {
                        from_acc = Some(alt.id.clone());
                    }
                }
            }
            paired_transfers.push(OrganizedWorkItem {
                fingerprint: build_tx_fingerprint("transfer", inc.amount_toman, inc.jalali_date.as_deref(), Some(&from_b), &to_b),
                kind: "transfer".into(),
                amount_toman: inc.amount_toman,
                original_unit: "IRT".into(),
                raw_amount_was_rial: exp.raw_amount_was_rial || inc.raw_amount_was_rial,
                title: format!("انتقال بین‌بانکی ({} ← {})", from_b, to_b),
                merchant: Some("انتقال بین حساب‌های خود".into()),
                bank_name: Some(from_b),
                to_bank_name: Some(to_b),
                jalali_date: inc.jalali_date.clone().or_else(|| exp.jalali_date.clone()),
                category_hint: "انتقال بین حساب‌ها".into(),
                gl_code: "1010".into(),
                matched_account_id: from_acc,
                matched_to_account_id: to_acc,
                matched_category_id: None,
                source_file: None,
                raw_excerpt: format!("جفت‌شده خودکار از ۲ پیامک: {} ↔ {}", exp.raw_excerpt, inc.raw_excerpt).chars().take(180).collect(),
                confidence: 0.96,
                needs_llm_review: false,
                simd_processing_us: None,
                enhanced_image_base64: None,
            });
            transfers_paired += 1;
        }
    }

    let mut final_items: Vec<OrganizedWorkItem> = deduped
        .into_iter()
        .enumerate()
        .filter_map(|(i, it)| if consumed[i] { None } else { Some(it) })
        .collect();
    final_items.extend(paired_transfers);

    let mut total_income = 0.0f64;
    let mut total_expense = 0.0f64;
    let mut total_transfer = 0.0f64;
    let mut needs_llm = 0usize;
    for it in &final_items {
        if it.needs_llm_review { needs_llm += 1; }
        match it.kind.as_str() {
            "income" => total_income += it.amount_toman,
            "transfer" => total_transfer += it.amount_toman,
            _ => total_expense += it.amount_toman,
        }
    }

    let elapsed_us = t0.elapsed().as_micros().max(1) as u64;
    let throughput = (total_raw_inputs as f64) * 1_000_000.0 / (elapsed_us as f64);

    BatchWorkReport {
        total_raw_inputs,
        organized_count: final_items.len(),
        duplicates_removed,
        transfers_paired,
        images_simd_enhanced,
        needs_llm_count: needs_llm,
        total_income_irt: total_income.round(),
        total_expense_irt: total_expense.round(),
        total_transfer_irt: total_transfer.round(),
        elapsed_us,
        throughput_items_per_sec: (throughput * 10.0).round() / 10.0,
        items: final_items,
    }
}

/// Generates `n_sms` realistic varied Iranian bank SMS messages (including intentional duplicates and card-to-card pairs)
/// and benchmarks full multi-core `process_bulk_batch` throughput!
pub fn run_worker_throughput_benchmark(n_sms: usize) -> Value {
    let n = n_sms.max(50);
    let mut raw_texts = Vec::with_capacity(n);
    for i in 0..n {
        let day = (i % 28) + 1;
        let date = format!("1405/06/{:02}", day);
        match i % 6 {
            0 => raw_texts.push(format!("بانک ملت\nبرداشت خرید از اسنپ‌فود مبلغ {},000,000 ریال\nتاریخ {}", 1 + (i % 9), date)),
            1 => raw_texts.push(format!("بانک سامان\nخرید از دیجی‌کالا مبلغ {},500,000 ریال\nتاریخ {}", 2 + (i % 8), date)),
            2 => raw_texts.push(format!("بانک ملی\nواریز تسویه شاپرکی زرین‌پال مبلغ {},000,000 ریال\nتاریخ {}", 5 + (i % 15), date)),
            3 => raw_texts.push(format!("بانک پاسارگاد\nبرداشت اسنپ مبلغ {}50,000 ریال\nتاریخ {}", 1 + (i % 9), date)),
            4 => raw_texts.push(format!("بانک ملت\nبرداشت مبلغ 50,000,000 ریال\nتاریخ {}", date)), // paired leg A
            _ => raw_texts.push(format!("بلوبانک\nواریز مبلغ 50,000,000 ریال\nتاریخ {}", date)),    // paired leg B
        }
    }
    let req = BulkBatchRequest { raw_texts, csv_content: None, images: Vec::new() };
    let rep = process_bulk_batch(&req, None, &HashSet::new());
    json!({
        "ok": true,
        "cpu_threads": rayon::current_num_threads(),
        "total_raw_sms": rep.total_raw_inputs,
        "organized_count": rep.organized_count,
        "duplicates_removed": rep.duplicates_removed,
        "transfers_paired": rep.transfers_paired,
        "elapsed_us": rep.elapsed_us,
        "elapsed_ms": ((rep.elapsed_us as f64 / 1000.0) * 100.0).round() / 100.0,
        "throughput_sms_per_sec": rep.throughput_items_per_sec
    })
}
