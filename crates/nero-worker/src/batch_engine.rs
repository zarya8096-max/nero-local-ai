use crate::classifier::{classify_with_compiled, classify_with_compiled_norm, CompiledCatalog, LiveAppCatalog};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use nero_math_engine::jalali_to_jdn;
use nero_simd_ocr::iran_validators::normalize_digits_ascii;
use nero_simd_ocr::persian_fast::{extract_jalali_date, fast_parse_normalized, normalize_persian_digits};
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
    #[serde(default)]
    pub trace_id: Option<String>,
    #[serde(default)]
    pub detected_fee_irt: Option<f64>,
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

pub fn build_tx_fingerprint(
    kind: &str,
    amount_toman: f64,
    jalali_date: Option<&str>,
    bank_name: Option<&str>,
    title: &str,
) -> String {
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
        let cur_has_num = cur
            .chars()
            .filter(|c| c.is_ascii_digit() || ('۰'..='۹').contains(c))
            .count()
            >= 5;
        let line_starts_sms = (l.starts_with("بانک ")
            || l.starts_with("بلوبانک")
            || l.starts_with("ویپاد")
            || l.starts_with("واریز")
            || l.starts_with("برداشت"))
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

pub fn parse_iranian_bank_csv(csv: &str, catalog: Option<&LiveAppCatalog>) -> Vec<OrganizedWorkItem> {
    let cc = catalog.map(CompiledCatalog::compile);
    parse_iranian_bank_csv_compiled(csv, cc.as_ref())
}

/// Parses Iranian bank CSV exports (`تاریخ`, `شرح`, `بدهکار`/`برداشت`, `بستانکار`/`واریز`, `مبلغ`, `پیگیری`, `بانک`) with Rial->Toman detection.
pub fn parse_iranian_bank_csv_compiled(
    csv: &str,
    compiled_cat: Option<&CompiledCatalog>,
) -> Vec<OrganizedWorkItem> {
    let lines: Vec<&str> = csv.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
    if lines.len() < 2 {
        return Vec::new();
    }
    let delim = if lines[0].contains(';') && !lines[0].contains(',') {
        ';'
    } else if lines[0].contains('\t') {
        '\t'
    } else {
        ','
    };
    let headers: Vec<String> = parse_csv_line(lines[0], delim)
        .into_iter()
        .map(|h| normalize_persian_digits(&h.replace('\u{feff}', "")))
        .collect();

    let date_idx = headers.iter().position(|h| h.contains("تاریخ") || h.contains("date"));
    let desc_idx = headers
        .iter()
        .position(|h| h.contains("شرح") || h.contains("توضیح") || h.contains("desc") || h.contains("title") || h.contains("بابت"));
    let debit_idx = headers
        .iter()
        .position(|h| h.contains("بدهکار") || h.contains("برداشت") || h.contains("debit") || h.contains("withdraw"));
    let credit_idx = headers
        .iter()
        .position(|h| h.contains("بستانکار") || h.contains("واریز") || h.contains("credit") || h.contains("deposit"));
    let amt_idx = headers.iter().position(|h| h == "مبلغ" || h == "amount" || h.contains("مبلغ"));
    let trace_idx = headers
        .iter()
        .position(|h| h.contains("پیگیری") || h.contains("ارجاع") || h.contains("trace") || h.contains("ref"));
    let bank_idx = headers.iter().position(|h| h.contains("بانک") || h.contains("حساب") || h.contains("bank"));
    let header_rial = headers.iter().any(|h| h.contains("ریال") || h.contains("irr"));
    let header_toman = headers.iter().any(|h| h.contains("تومان") || h.contains("irt"));

    lines[1..]
        .par_iter()
        .filter_map(|line| {
            let cols = parse_csv_line(line, delim);
            let date_val = date_idx
                .and_then(|i| cols.get(i))
                .filter(|s| !s.is_empty())
                .and_then(|d| {
                    let norm = normalize_persian_digits(d);
                    extract_jalali_date(&norm).or_else(|| Some(norm))
                });
            let desc_val = desc_idx.and_then(|i| cols.get(i)).cloned().unwrap_or_else(|| line.to_string());
            let trace_val = trace_idx
                .and_then(|i| cols.get(i))
                .map(|s| normalize_digits_ascii(s.trim()))
                .filter(|s| !s.is_empty());
            let bank_val = bank_idx
                .and_then(|i| cols.get(i))
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());

            let dr = debit_idx.and_then(|i| cols.get(i)).map(|s| parse_num_cell(s)).unwrap_or(0.0);
            let cr = credit_idx.and_then(|i| cols.get(i)).map(|s| parse_num_cell(s)).unwrap_or(0.0);
            let (kind, raw_amt) = if cr > 0.0 && dr == 0.0 {
                ("income", cr)
            } else if dr > 0.0 {
                ("expense", dr)
            } else if let Some(ai) = amt_idx {
                let raw_cell = cols.get(ai).map(|s| s.as_str()).unwrap_or("");
                let v = parse_num_cell(raw_cell);
                let is_neg = raw_cell.trim().starts_with('-');
                let is_inc = !is_neg && (line.contains("واریز") || line.contains("بستانکار") || raw_cell.contains('+'));
                (if is_inc { "income" } else { "expense" }, v)
            } else {
                return None;
            };
            if raw_amt <= 0.0 {
                return None;
            }
            let is_rial = header_rial && !header_toman;
            let amt_toman = if is_rial {
                (raw_amt / 10.0).round()
            } else {
                raw_amt.round()
            };
            let cls = classify_with_compiled(
                &desc_val,
                kind,
                bank_val.as_deref(),
                "هزینه جاری",
                if kind == "income" { "4100" } else { "6100" },
                compiled_cat,
            );
            let fp = build_tx_fingerprint(kind, amt_toman, date_val.as_deref(), bank_val.as_deref(), &cls.clean_title);

            Some(OrganizedWorkItem {
                fingerprint: fp,
                kind: kind.to_string(),
                amount_toman: amt_toman,
                original_unit: if is_rial { "IRR".into() } else { "IRT".into() },
                raw_amount_was_rial: is_rial,
                title: cls.clean_title,
                merchant: cls.merchant,
                bank_name: bank_val,
                to_bank_name: None,
                jalali_date: date_val,
                trace_id: trace_val,
                detected_fee_irt: None,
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

fn jalali_jdn_opt(date_s: Option<&str>) -> Option<i64> {
    date_s.and_then(nero_math_engine::parse_jalali_ymd_pub).map(|(y, m, d)| jalali_to_jdn(y, m, d))
}

/// Multi-core v5.0 parallel bulk batch organizer:
/// 1. Splits multi-SMS blobs & CSV statements.
/// 2. Runs single-pass Aho-Corasick + pre-compiled catalog across ALL CPU cores via `rayon` (3x+ faster!).
/// 3. Dual-key Exact + Cross-Source (SMS ↔ CSV / TraceID) deduplication!
/// 4. Same-day AND next-day Paya/Satna Interbank Transfer-Pair Matcher with realistic fee tolerance up to 25,000 IRT!
pub fn process_bulk_batch(
    req: &BulkBatchRequest,
    catalog: Option<&LiveAppCatalog>,
    existing_fingerprints: &HashSet<String>,
) -> BatchWorkReport {
    let t0 = Instant::now();
    let compiled_cat = catalog.map(CompiledCatalog::compile);

    let expanded_texts: Vec<String> = req
        .raw_texts
        .par_iter()
        .flat_map(|t| {
            let tr = t.trim();
            if tr.is_empty() {
                Vec::new()
            } else if !tr.contains("\n\n")
                && !tr.contains("---")
                && !tr.contains("===")
                && !tr.contains("***")
                && tr.lines().count() <= 6
            {
                vec![tr.to_string()]
            } else {
                split_bulk_persian_sms_blob(tr)
            }
        })
        .collect();

    // Stage 1: Multi-Core Parallel Aho-Corasick Text / SMS Parsing + Classification (single normalization per SMS!)
    let text_items: Vec<OrganizedWorkItem> = expanded_texts
        .par_iter()
        .map(|txt| {
            let norm = normalize_persian_digits(txt);
            if let Some(parsed) = fast_parse_normalized(&norm) {
                let cls = classify_with_compiled_norm(
                    &norm,
                    txt,
                    &parsed.kind,
                    parsed.bank_name.as_deref(),
                    &parsed.suggested_category,
                    &parsed.suggested_gl_code,
                    compiled_cat.as_ref(),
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
                    trace_id: parsed.trace_id,
                    detected_fee_irt: None,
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
                    trace_id: None,
                    detected_fee_irt: None,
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
        .map(|c| parse_iranian_bank_csv_compiled(c, compiled_cat.as_ref()))
        .unwrap_or_default();

    // Stage 3: Multi-Core Parallel SIMD Image Preprocessing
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
                trace_id: None,
                detected_fee_irt: None,
                category_hint: "رسید تصویری (آماده Vision OCR)".into(),
                gl_code: "6100".into(),
                matched_account_id: compiled_cat.as_ref().and_then(|c| c.first_irt_account_id()),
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

    let mut combined = Vec::with_capacity(text_items.len() + csv_items.len() + image_items.len());
    combined.extend(text_items);
    combined.extend(csv_items);
    combined.extend(image_items);

    // Stage 4: Dual-Key Exact + Cross-Source (TraceID & SMS<->CSV) Deduplication!
    let mut seen_fp = existing_fingerprints.clone();
    let mut seen_trace: HashSet<String> = HashSet::new();
    let mut seen_cross_src: HashSet<String> = HashSet::new();
    let has_csv = req.csv_content.is_some();

    let mut deduped = Vec::with_capacity(combined.len());
    let mut duplicates_removed = 0usize;

    for item in combined {
        if item.needs_llm_review && item.source_file.is_some() {
            if seen_fp.insert(item.fingerprint.clone()) {
                deduped.push(item);
            } else {
                duplicates_removed += 1;
            }
            continue;
        }
        if !item.needs_llm_review && item.amount_toman <= 0.0 {
            continue;
        }
        if !seen_fp.insert(item.fingerprint.clone()) {
            duplicates_removed += 1;
            continue;
        }
        if let Some(ref tr) = item.trace_id {
            let tk = format!("tr|{}|{}|{}", item.kind, item.amount_toman.round() as i64, tr);
            if !seen_trace.insert(tk) {
                duplicates_removed += 1;
                continue;
            }
        }
        // Only cross-source dedup CSV row against already-ingested SMS row (exact kind + amount + date)
        if has_csv && item.jalali_date.is_some() {
            let ck = format!(
                "xs|{}|{}|{}",
                item.kind,
                item.amount_toman.round() as i64,
                item.jalali_date.as_deref().unwrap_or("-")
            );
            if item.source_file.as_deref() == Some("statement.csv") && seen_cross_src.contains(&ck) {
                duplicates_removed += 1;
                continue;
            }
            seen_cross_src.insert(ck);
        }
        deduped.push(item);
    }

    // Stage 5: Card-to-Card & Next-Day Paya/Satna Transfer-Pair Matcher (fee tolerance up to 25,000 IRT!)
    let mut consumed = vec![false; deduped.len()];
    let item_jdns: Vec<Option<i64>> = deduped.iter().map(|it| jalali_jdn_opt(it.jalali_date.as_deref())).collect();
    let mut exp_by_amt: HashMap<i64, Vec<usize>> = HashMap::new();
    for (idx, it) in deduped.iter().enumerate() {
        if it.kind == "expense" && !it.needs_llm_review && it.amount_toman >= 10_000.0 {
            exp_by_amt
                .entry((it.amount_toman / 1_000.0).round() as i64)
                .or_default()
                .push(idx);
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
        let max_fee = (inc_amt * 0.01).clamp(1_500.0, 25_000.0);
        let max_bucket_off = ((max_fee / 1_000.0).ceil() as i64).clamp(2, 26);
        let bucket = (inc_amt / 1_000.0).round() as i64;
        let mut matched_exp: Option<usize> = None;

        'bucket_loop: for b in (bucket - 2)..=(bucket + max_bucket_off) {
            if let Some(cands) = exp_by_amt.get(&b) {
                for &exp_idx in cands {
                    if consumed[exp_idx] {
                        continue;
                    }
                    let exp = &deduped[exp_idx];
                    let inc = &deduped[inc_idx];
                    // Expense is sender (can be slightly higher due to fee: 0 <= exp - inc <= max_fee) OR exact tolerance <= 1500
                    let delta = exp.amount_toman - inc.amount_toman;
                    let fee_ok = (delta >= -100.0 && delta <= max_fee) || delta.abs() <= 1_500.0;
                    if !fee_ok {
                        continue;
                    }
                    // Allow same-day OR next-day Paya/Satna settlement (0 <= jdn_inc - jdn_exp <= 1)
                    let date_ok = match (item_jdns[exp_idx], item_jdns[inc_idx]) {
                        (Some(j_exp), Some(j_inc)) => (0..=1).contains(&(j_inc - j_exp)),
                        _ => true,
                    };
                    let distinct_bank = match (&exp.bank_name, &inc.bank_name) {
                        (Some(b1), Some(b2)) => b1 != b2,
                        _ => false,
                    };
                    if date_ok && distinct_bank {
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
                if let Some(ref cat) = compiled_cat {
                    if inc.bank_name.as_deref().map(|b| !b.contains("بلو")).unwrap_or(true) {
                        if let Some(alt) = cat.find_alt_irt_account_id(from_acc.as_deref()) {
                            to_acc = Some(alt);
                        }
                    } else if let Some(alt) = cat.find_alt_irt_account_id(to_acc.as_deref()) {
                        from_acc = Some(alt);
                    }
                }
            }
            let fee_irt = (exp.amount_toman - inc.amount_toman).max(0.0).round();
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
                trace_id: inc.trace_id.clone().or_else(|| exp.trace_id.clone()),
                detected_fee_irt: if fee_irt > 0.0 { Some(fee_irt) } else { None },
                category_hint: "انتقال بین حساب‌ها".into(),
                gl_code: "1010".into(),
                matched_account_id: from_acc,
                matched_to_account_id: to_acc,
                matched_category_id: None,
                source_file: None,
                raw_excerpt: format!("جفت‌شده خودکار از ۲ پیامک: {} ↔ {}", exp.raw_excerpt, inc.raw_excerpt)
                    .chars()
                    .take(180)
                    .collect(),
                confidence: 0.97,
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
        if it.needs_llm_review {
            needs_llm += 1;
        }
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

/// Generates `n_sms` realistic varied Iranian bank SMS messages and benchmarks full multi-core throughput!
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
            4 => raw_texts.push(format!("بانک ملت\nبرداشت مبلغ 50,000,000 ریال\nتاریخ {}", date)),
            _ => raw_texts.push(format!("بلوبانک\nواریز مبلغ 50,000,000 ریال\nتاریخ {}", date)),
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
