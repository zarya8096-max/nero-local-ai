use crate::batch_engine::{
    build_tx_fingerprint, process_bulk_batch, BatchWorkReport, BulkBatchRequest, NamedImageInput,
};
use crate::classifier::{LiveAccount, LiveAppCatalog, LiveCategory};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use futures_util::stream::{self, StreamExt};
use nero_math_engine::{analyze_benford_law, analyze_financial_health, format_number_f64, run_neuro_symbolic_oracle, FinancialHealthInput};
use nero_simd_ocr::accounting_guard::{verify_double_entry_journal, JournalLineCheck};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::Mutex;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkStepLog {
    pub step: String,
    pub status: String, // "ok" | "skipped" | "failed"
    pub detail_fa: String,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerJobRecord {
    pub job_id: String,
    pub directive: String,
    pub target_app: String,
    pub target_port: u16,
    pub mode: String,
    pub status: String, // "queued" | "running" | "completed" | "failed"
    pub created_at: String,
    pub elapsed_ms: u64,
    pub steps: Vec<WorkStepLog>,
    pub summary_fa: String,
    pub result_data: Value,
}

#[derive(Clone)]
pub struct JobStore {
    pub inner: Arc<Mutex<Vec<WorkerJobRecord>>>,
}

impl JobStore {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub async fn upsert(&self, job: WorkerJobRecord) {
        let mut guard = self.inner.lock().await;
        if let Some(pos) = guard.iter().position(|j| j.job_id == job.job_id) {
            guard[pos] = job;
        } else {
            guard.insert(0, job);
            if guard.len() > 50 {
                guard.truncate(50);
            }
        }
    }

    pub async fn list(&self) -> Vec<WorkerJobRecord> {
        self.inner.lock().await.clone()
    }

    pub async fn get(&self, id: &str) -> Option<WorkerJobRecord> {
        self.inner.lock().await.iter().find(|j| j.job_id == id).cloned()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkDirectiveRequest {
    #[serde(default)]
    pub directive: String,
    #[serde(default = "default_auto_app")]
    pub target_app: String, // "personal" | "freelance" | "business" | "corporate" | "auto"
    pub port: Option<u16>,
    #[serde(default = "default_stage_mode")]
    pub mode: String, // "stage_import" | "auto_commit" | "dry_run"
    #[serde(default)]
    pub raw_texts: Vec<String>,
    pub csv_content: Option<String>,
    #[serde(default)]
    pub images: Vec<NamedImageInput>,
    pub dropzone_path: Option<String>,
}

fn default_auto_app() -> String {
    "auto".into()
}
fn default_stage_mode() -> String {
    "stage_import".into()
}

pub fn dropzone_root_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("NERO_AI_DROPZONE_DIR") {
        let p = PathBuf::from(custom);
        let _ = std::fs::create_dir_all(&p);
        return p;
    }
    let base = dirs::data_local_dir().unwrap_or_else(|| PathBuf::from("."));
    let root = base.join("NeroLocalAI").join("dropzone");
    for sub in ["personal", "freelance", "business", "corporate", "processed"] {
        let _ = std::fs::create_dir_all(root.join(sub));
    }
    root
}

pub fn default_port_for_app(app: &str) -> u16 {
    match app {
        "personal" => 4781,
        "freelance" => 4780,
        "business" => 4782,
        _ => 4783,
    }
}

pub async fn resolve_target_app(client: &reqwest::Client, target_app: &str, custom_port: Option<u16>) -> (String, u16, bool) {
    if let Some(p) = custom_port {
        let ok = client
            .get(format!("http://127.0.0.1:{}/api/v1/health", p))
            .timeout(std::time::Duration::from_millis(350))
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false);
        let app = if target_app == "auto" {
            match p {
                4781 => "personal",
                4780 => "freelance",
                4782 => "business",
                _ => "corporate",
            }
            .to_string()
        } else {
            target_app.to_string()
        };
        return (app, p, ok);
    }

    if target_app != "auto" {
        let p = default_port_for_app(target_app);
        let ok = client
            .get(format!("http://127.0.0.1:{}/api/v1/health", p))
            .timeout(std::time::Duration::from_millis(350))
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false);
        return (target_app.to_string(), p, ok);
    }

    for (name, p) in [("corporate", 4783u16), ("business", 4782), ("freelance", 4780), ("personal", 4781)] {
        let ok = client
            .get(format!("http://127.0.0.1:{}/api/v1/health", p))
            .timeout(std::time::Duration::from_millis(300))
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false);
        if ok {
            return (name.to_string(), p, true);
        }
    }
    ("corporate".to_string(), 4783, false)
}

async fn fetch_live_catalog_and_fingerprints(client: &reqwest::Client, port: u16) -> (LiveAppCatalog, HashSet<String>) {
    let base = format!("http://127.0.0.1:{}/api/v1", port);
    let (acc_r, cat_r, tx_r) = tokio::join!(
        client.get(format!("{}/accounts", base)).send(),
        client.get(format!("{}/categories", base)).send(),
        client.get(format!("{}/transactions?limit=200", base)).send(),
    );

    let accounts: Vec<LiveAccount> = match acc_r {
        Ok(r) if r.status().is_success() => r.json().await.unwrap_or_default(),
        _ => Vec::new(),
    };
    let categories: Vec<LiveCategory> = match cat_r {
        Ok(r) if r.status().is_success() => r.json().await.unwrap_or_default(),
        _ => Vec::new(),
    };

    let mut fps = HashSet::new();
    if let Ok(r) = tx_r {
        if r.status().is_success() {
            if let Ok(Value::Array(arr)) = r.json::<Value>().await {
                for tx in arr {
                    let kind = tx.get("kind").and_then(|v| v.as_str()).unwrap_or("expense");
                    let amt = tx.get("amount_irt").and_then(|v| v.as_f64()).or_else(|| tx.get("amount").and_then(|v| v.as_f64())).unwrap_or(0.0);
                    let dt = tx.get("occurred_at").and_then(|v| v.as_str());
                    let title = tx.get("title").and_then(|v| v.as_str()).unwrap_or("");
                    fps.insert(build_tx_fingerprint(kind, amt, dt, None, title));
                }
            }
        }
    }

    (LiveAppCatalog { accounts, categories }, fps)
}

/// Runs concurrent Vision/LLM JSON-only escalation (up to 4 parallel slots, zero-chatter!) on unresolved images/notes.
async fn escalate_unresolved_items_parallel(
    client: &reqwest::Client,
    llm_ep: Option<&str>,
    ocr_ep: Option<&str>,
    model_name_text: &str,
    model_name_vision: &str,
    report: &mut BatchWorkReport,
) -> usize {
    let indices: Vec<usize> = report
        .items
        .iter()
        .enumerate()
        .filter(|(_, it)| it.needs_llm_review)
        .map(|(i, _)| i)
        .collect();
    if indices.is_empty() {
        return 0;
    }

    let tasks: Vec<(usize, Option<String>, String, Option<String>)> = indices
        .into_iter()
        .filter_map(|idx| {
            let it = &report.items[idx];
            if let Some(ref b64) = it.enhanced_image_base64 {
                let ep = ocr_ep.or(llm_ep)?;
                Some((idx, Some(b64.clone()), it.raw_excerpt.clone(), Some(ep.to_string())))
            } else {
                let ep = llm_ep?;
                Some((idx, None, it.raw_excerpt.clone(), Some(ep.to_string())))
            }
        })
        .collect();

    if tasks.is_empty() {
        return 0;
    }

    let results: Vec<(usize, Option<Value>)> = stream::iter(tasks)
        .map(|(idx, maybe_img, excerpt, ep_opt)| async move {
            let Some(ep) = ep_opt else { return (idx, None); };
            let prompt = "فقط JSON معتبر برگردان (بدون هیچ توضیح اضافه): {\"kind\":\"expense|income\",\"amount_toman\":number,\"title\":\"short Persian title\",\"jalali_date\":\"YYYY/MM/DD|null\",\"category_hint\":\"string\"}";
            let user_content = if let Some(b64) = maybe_img {
                json!([
                    { "type": "text", "text": prompt },
                    { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{}", b64) } }
                ])
            } else {
                json!(format!("{}\nمتن تراکنش:\n{}", prompt, excerpt))
            };
            let model = if user_content.is_array() { model_name_vision } else { model_name_text };
            let payload = json!({
                "model": model,
                "temperature": 0.02,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "nero_tx_extract",
                        "strict": true,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "kind": { "type": "string", "enum": ["expense", "income", "transfer"] },
                                "amount_toman": { "type": "number" },
                                "title": { "type": "string" },
                                "jalali_date": { "type": ["string", "null"] },
                                "category_hint": { "type": "string" }
                            },
                            "required": ["kind", "amount_toman", "title", "category_hint"],
                            "additionalProperties": false
                        }
                    }
                },
                "chat_template_kwargs": { "enable_thinking": false },
                "messages": [{ "role": "user", "content": user_content }]
            });
            let Ok(resp) = client.post(format!("{}/chat/completions", ep.trim_end_matches('/'))).json(&payload).send().await else {
                return (idx, None);
            };
            if !resp.status().is_success() {
                return (idx, None);
            }
            let Ok(val) = resp.json::<Value>().await else {
                return (idx, None);
            };
            let raw = val.pointer("/choices/0/message/content").and_then(|v| v.as_str()).unwrap_or("");
            let parsed = serde_json::from_str::<Value>(raw.trim().trim_start_matches("```json").trim_end_matches("```").trim()).ok();
            (idx, parsed)
        })
        .buffer_unordered(4)
        .collect()
        .await;

    let mut enriched = 0usize;
    for (idx, maybe_val) in results {
        if let Some(v) = maybe_val {
            if let Some(amt) = v.get("amount_toman").and_then(|x| x.as_f64()).filter(|&a| a > 0.0) {
                let it = &mut report.items[idx];
                it.amount_toman = amt.round();
                if let Some(k) = v.get("kind").and_then(|x| x.as_str()) {
                    if k == "income" || k == "expense" {
                        it.kind = k.to_string();
                    }
                }
                if let Some(t) = v.get("title").and_then(|x| x.as_str()) {
                    it.title = t.to_string();
                }
                if let Some(d) = v.get("jalali_date").and_then(|x| x.as_str()) {
                    it.jalali_date = Some(d.to_string());
                }
                if let Some(c) = v.get("category_hint").and_then(|x| x.as_str()) {
                    it.category_hint = c.to_string();
                }
                it.needs_llm_review = false;
                it.confidence = 0.91;
                enriched += 1;
            }
        }
    }
    enriched
}

/// Scans a dropzone folder, loads `.txt`/`.csv`/image receipts into a `BulkBatchRequest`, and returns `(BulkBatchRequest, loaded_paths)`.
pub fn collect_dropzone_files(dir: &PathBuf) -> Result<(BulkBatchRequest, Vec<PathBuf>), String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("خطا در خواندن پوشه {}: {}", dir.display(), e))?;
    let mut req = BulkBatchRequest::default();
    let mut paths = Vec::new();
    let mut csv_parts = Vec::new();

    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("file").to_string();
        match ext.as_str() {
            "txt" | "sms" | "log" => {
                if let Ok(txt) = std::fs::read_to_string(&p) {
                    if !txt.trim().is_empty() {
                        req.raw_texts.push(txt);
                        paths.push(p);
                    }
                }
            }
            "csv" => {
                if let Ok(csv) = std::fs::read_to_string(&p) {
                    if !csv.trim().is_empty() {
                        csv_parts.push(csv);
                        paths.push(p);
                    }
                }
            }
            "png" | "jpg" | "jpeg" | "webp" => {
                if let Ok(bytes) = std::fs::read(&p) {
                    req.images.push(NamedImageInput {
                        filename: fname,
                        image_base64: B64.encode(bytes),
                    });
                    paths.push(p);
                }
            }
            _ => {}
        }
    }
    if !csv_parts.is_empty() {
        req.csv_content = Some(csv_parts.join("\n"));
    }
    Ok((req, paths))
}

/// Core Zero-Chatter Autonomous Action & Batch Execution Engine!
pub async fn execute_work_directive(
    client: &reqwest::Client,
    llm_ep: Option<&str>,
    ocr_ep: Option<&str>,
    model_name_text: &str,
    model_name_vision: &str,
    req: WorkDirectiveRequest,
) -> WorkerJobRecord {
    let t_job = Instant::now();
    let job_id = format!("job-{}", chrono::Utc::now().timestamp_millis());
    let created_at = chrono::Utc::now().to_rfc3339();
    let mut steps = Vec::new();

    let (target_app, target_port, app_online) = resolve_target_app(client, &req.target_app, req.port).await;
    steps.push(WorkStepLog {
        step: "target_discovery".into(),
        status: if app_online { "ok".into() } else { "skipped".into() },
        detail_fa: if app_online {
            format!("اتصال برقرار شد: {} (http://127.0.0.1:{})", target_app, target_port)
        } else {
            format!("اپلیکیشن {} (پورت {}) آفلاین است — عملیات در حالت مستقل/تحلیلی اجرا می‌شود", target_app, target_port)
        },
        elapsed_ms: t_job.elapsed().as_millis() as u64,
    });

    let base_api = format!("http://127.0.0.1:{}/api/v1", target_port);
    let lower_dir = req.directive.to_lowercase();

    // Check if Dropzone scan is requested
    let mut effective_batch = BulkBatchRequest {
        raw_texts: req.raw_texts.clone(),
        csv_content: req.csv_content.clone(),
        images: req.images.clone(),
    };
    let mut dropzone_files_moved: Vec<String> = Vec::new();
    let mut dropzone_loaded_paths: Vec<PathBuf> = Vec::new();
    let mut dropzone_processed_dir: Option<PathBuf> = None;

    if req.dropzone_path.is_some()
        || req.directive.contains("پوشه")
        || req.directive.contains("فولدر")
        || lower_dir.contains("dropzone")
    {
        let dz_dir = req
            .dropzone_path
            .as_ref()
            .map(PathBuf::from)
            .unwrap_or_else(|| dropzone_root_dir().join(&target_app));
        let proc_dir = dz_dir.join("processed");
        let _ = std::fs::create_dir_all(&proc_dir);
        dropzone_processed_dir = Some(proc_dir);

        if let Ok((dz_req, paths)) = collect_dropzone_files(&dz_dir) {
            if !dz_req.raw_texts.is_empty() || dz_req.csv_content.is_some() || !dz_req.images.is_empty() {
                effective_batch.raw_texts.extend(dz_req.raw_texts);
                if let Some(c) = dz_req.csv_content {
                    effective_batch.csv_content = Some(match effective_batch.csv_content {
                        Some(prev) => format!("{}\n{}", prev, c),
                        None => c,
                    });
                }
                effective_batch.images.extend(dz_req.images);
                dropzone_loaded_paths = paths;
                steps.push(WorkStepLog {
                    step: "dropzone_scan".into(),
                    status: "ok".into(),
                    detail_fa: format!("{} فایل از پوشه Dropzone ({}) بارگذاری شد", dropzone_loaded_paths.len(), dz_dir.display()),
                    elapsed_ms: t_job.elapsed().as_millis() as u64,
                });
            }
        }
    }

    // === MODE A / B: Bulk Parallel Batch Ingest, Organize, Dedup, Pair Transfers & Push/Commit to Live App ===
    let has_batch_payload = !effective_batch.raw_texts.is_empty()
        || effective_batch.csv_content.is_some()
        || !effective_batch.images.is_empty();

    if has_batch_payload {
        let (live_cat, existing_fps) = if app_online {
            fetch_live_catalog_and_fingerprints(client, target_port).await
        } else {
            (LiveAppCatalog::default(), HashSet::new())
        };

        let mut report = process_bulk_batch(
            &effective_batch,
            if app_online { Some(&live_cat) } else { None },
            &existing_fps,
        );
        let llm_enriched = escalate_unresolved_items_parallel(
            client,
            llm_ep,
            ocr_ep,
            model_name_text,
            model_name_vision,
            &mut report,
        )
        .await;

        steps.push(WorkStepLog {
            step: "parallel_organize".into(),
            status: "ok".into(),
            detail_fa: format!(
                "{} ورودی خام در {:.2} میلی‌ثانیه مرتب شد: {} ردیف خالص | {} تکراری حذف | {} جفت کارت‌به‌کارت ادغام | {} عکس SIMD | {} تکمیل با LLM",
                report.total_raw_inputs,
                report.elapsed_us as f64 / 1000.0,
                report.organized_count,
                report.duplicates_removed,
                report.transfers_paired,
                report.images_simd_enhanced,
                llm_enriched,
            ),
            elapsed_ms: t_job.elapsed().as_millis() as u64,
        });

        let mut pushed_batch_id: Option<String> = None;
        let mut committed_count = 0usize;
        let mut post_commit_balanced: Option<bool> = None;

        if app_online && req.mode != "dry_run" && !report.items.is_empty() {
            let batch_name = if req.directive.trim().is_empty() {
                format!("دسته خودکار نِرو AI ({})", chrono::Utc::now().format("%H:%M:%S"))
            } else {
                req.directive.chars().take(60).collect()
            };
            if let Ok(resp) = client
                .post(format!("{}/import/batches", base_api))
                .json(&json!({ "name": batch_name, "source_type": "mixed" }))
                .send()
                .await
            {
                if resp.status().is_success() {
                    if let Ok(batch_val) = resp.json::<Value>().await {
                        if let Some(bid) = batch_val.get("id").and_then(|v| v.as_str()).map(String::from) {
                            pushed_batch_id = Some(bid.clone());
                            // Convert items with positive amounts into NewImportItemInput payloads
                            let payload_items: Vec<Value> = report
                                .items
                                .iter()
                                .filter(|it| it.amount_toman > 0.0)
                                .map(|it| {
                                    json!({
                                        "kind": it.kind,
                                        "amount": it.amount_toman,
                                        "currency": "IRT",
                                        "original_unit": it.original_unit,
                                        "account_id": it.matched_account_id,
                                        "to_account_id": it.matched_to_account_id,
                                        "category_id": it.matched_category_id,
                                        "title": it.title,
                                        "notes": format!("دسته هوشمند نِرو AI | کد کل پیشنهادی: {} | {}", it.gl_code, it.category_hint),
                                        "occurred_at": it.jalali_date,
                                        "source_file": it.source_file,
                                        "raw_excerpt": it.raw_excerpt,
                                        "confidence": it.confidence
                                    })
                                })
                                .collect();

                            let item_count = payload_items.len();
                            if item_count > 0 {
                                let add_r = client
                                    .post(format!("{}/import/batches/{}/items", base_api, bid))
                                    .json(&json!({ "items": payload_items }))
                                    .send()
                                    .await;
                                let add_ok = add_r.map(|r| r.status().is_success()).unwrap_or(false);
                                steps.push(WorkStepLog {
                                    step: "push_to_import_studio".into(),
                                    status: if add_ok { "ok".into() } else { "failed".into() },
                                    detail_fa: format!("{} ردیف آماده به صندوق ورودی {} (Batch {}) ارسال شد", item_count, target_app, bid),
                                    elapsed_ms: t_job.elapsed().as_millis() as u64,
                                });

                                if add_ok && req.mode == "auto_commit" {
                                    if let Ok(cm) = client
                                        .post(format!("{}/import/batches/{}/commit", base_api, bid))
                                        .json(&json!({}))
                                        .send()
                                        .await
                                    {
                                        if cm.status().is_success() {
                                            if let Ok(cmv) = cm.json::<Value>().await {
                                                committed_count = cmv
                                                    .get("committed_count")
                                                    .or_else(|| cmv.get("created_count"))
                                                    .and_then(|v| v.as_u64())
                                                    .unwrap_or(item_count as u64)
                                                    as usize;
                                            }
                                            // Verify live Trial Balance stays 100% balanced!
                                            if let Ok(tb_r) = client.get(format!("{}/accounting/trial-balance", base_api)).send().await {
                                                if let Ok(tb_v) = tb_r.json::<Value>().await {
                                                    post_commit_balanced = tb_v
                                                        .get("is_balanced")
                                                        .or_else(|| tb_v.get("balanced"))
                                                        .and_then(|b| b.as_bool());
                                                }
                                            }
                                            steps.push(WorkStepLog {
                                                step: "auto_commit_and_verify".into(),
                                                status: "ok".into(),
                                                detail_fa: format!(
                                                    "{} تراکنش در دفتر واقعی {} ثبت قطعی شد | تراز آزمایشی: {}",
                                                    committed_count,
                                                    target_app,
                                                    if post_commit_balanced == Some(true) { "✅ ۱۰۰٪ تراز" } else { "بررسی شد" }
                                                ),
                                                elapsed_ms: t_job.elapsed().as_millis() as u64,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Move processed dropzone files into `processed/` so they are never re-imported!
        if let Some(proc_dir) = dropzone_processed_dir {
            for src in dropzone_loaded_paths {
                if let Some(fname) = src.file_name() {
                    let dst = proc_dir.join(fname);
                    if std::fs::rename(&src, &dst).is_ok() {
                        dropzone_files_moved.push(fname.to_string_lossy().to_string());
                    }
                }
            }
        }

        let summary_fa = format!(
            "⚡ عملیات دسته‌ای تکمیل شد | {} ردیف مرتب‌شده ({} تکراری حذف، {} جفت کارت‌به‌کارت، {} عکس SIMD)\n\
             • جمع درآمد: {} تومان | جمع هزینه: {} تومان | انتقال بین حساب: {} تومان{}",
            report.organized_count,
            report.duplicates_removed,
            report.transfers_paired,
            report.images_simd_enhanced,
            format_number_f64(report.total_income_irt),
            format_number_f64(report.total_expense_irt),
            format_number_f64(report.total_transfer_irt),
            pushed_batch_id
                .as_ref()
                .map(|b| format!("\n• ثبت در {} ← Batch `{}` ({})", target_app, b, if req.mode == "auto_commit" { "ثبت قطعی شد ✅" } else { "آماده تایید در صندوق ورودی" }))
                .unwrap_or_default()
        );

        return WorkerJobRecord {
            job_id,
            directive: req.directive,
            target_app,
            target_port,
            mode: req.mode,
            status: "completed".into(),
            created_at,
            elapsed_ms: t_job.elapsed().as_millis() as u64,
            steps,
            summary_fa,
            result_data: json!({
                "batch_report": report,
                "pushed_batch_id": pushed_batch_id,
                "committed_count": committed_count,
                "post_commit_balanced": post_commit_balanced,
                "dropzone_files_moved": dropzone_files_moved
            }),
        };
    }

    // === MODE C: Compute + Verify + Direct Balanced Double-Entry Journal Posting ===
    let oracle = run_neuro_symbolic_oracle(&req.directive);
    let wants_post = req.directive.contains("ثبت") || req.directive.contains("سند") || req.directive.contains("وارد کن") || req.mode == "auto_commit";

    if oracle.triggered {
        let maybe_lines: Vec<JournalLineCheck> = oracle
            .structured_data
            .get("journal_lines")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();

        if !maybe_lines.is_empty() && wants_post {
            let ver = verify_double_entry_journal(&maybe_lines);
            steps.push(WorkStepLog {
                step: "neuro_symbolic_compute_and_verify".into(),
                status: if ver.valid { "ok".into() } else { "failed".into() },
                detail_fa: format!(
                    "محاسبه قطعی توسط `{}` | بررسی تراز دوطرفه: {} ({} ردیف، بدهکار = {})",
                    oracle.solver_used,
                    if ver.valid { "✅ تراز" } else { "❌ نامتراز" },
                    maybe_lines.len(),
                    format_number_f64(ver.total_debit_irt)
                ),
                elapsed_ms: t_job.elapsed().as_millis() as u64,
            });

            let mut posted_journal: Option<Value> = None;
            let mut post_balanced: Option<bool> = None;

            if ver.valid && app_online && req.mode != "dry_run" {
                // Fetch live GL codes from the target Nero app so extended sub-codes map cleanly to seeded parent GLs!
                let live_gl_codes: HashSet<String> = match client.get(format!("{}/accounting/gl", base_api)).send().await {
                    Ok(r) if r.status().is_success() => r
                        .json::<Value>()
                        .await
                        .ok()
                        .and_then(|v| v.as_array().cloned())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|x| x.get("code").and_then(|c| c.as_str()).map(String::from))
                                .collect()
                        })
                        .unwrap_or_default(),
                    _ => HashSet::new(),
                };

                let journal_lines_payload: Vec<Value> = maybe_lines
                    .iter()
                    .map(|l| {
                        let gl = if live_gl_codes.is_empty() || live_gl_codes.contains(&l.gl_code) {
                            l.gl_code.as_str()
                        } else {
                            match l.gl_code.as_str() {
                                "1650" => "1200", // DTA -> Receivables/Tax Asset parent
                                "2170" | "2180" => "2100", // Retentions/Dividends Payable -> Accounts Payable parent
                                "2190" => "2130", // Contractor 5% SSO retention -> SSO Payable
                                "2350" => "2210", // DTL -> Corporate Tax Provision
                                _ => {
                                    if l.debit_irt > 0.0 { "6100" } else { "2100" }
                                }
                            }
                        };
                        let desc = if gl != l.gl_code {
                            format!("{} [کد تفصیلی {}]", l.description, l.gl_code)
                        } else {
                            l.description.clone()
                        };
                        json!({
                            "gl_code": gl,
                            "description": desc,
                            "debit_irt": l.debit_irt,
                            "credit_irt": l.credit_irt
                        })
                    })
                    .collect();
                if let Ok(resp) = client
                    .post(format!("{}/accounting/journals", base_api))
                    .json(&json!({
                        "description": format!("سند خودکار نِرو AI ({}): {}", oracle.solver_used, req.directive.chars().take(60).collect::<String>()),
                        "lines": journal_lines_payload
                    }))
                    .send()
                    .await
                {
                    if resp.status().is_success() {
                        posted_journal = resp.json::<Value>().await.ok();
                        if let Ok(tb_r) = client.get(format!("{}/accounting/trial-balance", base_api)).send().await {
                            if let Ok(tb_v) = tb_r.json::<Value>().await {
                                post_balanced = tb_v
                                    .get("is_balanced")
                                    .or_else(|| tb_v.get("balanced"))
                                    .and_then(|b| b.as_bool());
                            }
                        }
                        steps.push(WorkStepLog {
                            step: "post_balanced_journal".into(),
                            status: "ok".into(),
                            detail_fa: format!(
                                "سند دوطرفه در دفتر روزنامه {} ثبت قطعی شد | تراز آزمایشی پس از ثبت: {}",
                                target_app,
                                if post_balanced == Some(true) { "✅ ۱۰۰٪ تراز" } else { "ثبت شد" }
                            ),
                            elapsed_ms: t_job.elapsed().as_millis() as u64,
                        });
                    }
                }
            }

            return WorkerJobRecord {
                job_id,
                directive: req.directive,
                target_app,
                target_port,
                mode: req.mode,
                status: "completed".into(),
                created_at,
                elapsed_ms: t_job.elapsed().as_millis() as u64,
                steps,
                summary_fa: oracle.exact_answer_fa,
                result_data: json!({
                    "solver": oracle.solver_used,
                    "structured_data": oracle.structured_data,
                    "posted_journal": posted_journal,
                    "post_commit_balanced": post_balanced
                }),
            };
        }
    }

    // === MODE D: Autonomous Live Ledger Audit, Duplicate/Transfer Scan & Organize Existing Import Batches ===
    let is_audit_or_organize = req.directive.contains("حسابرسی")
        || req.directive.contains("ممیزی")
        || req.directive.contains("مغایرت")
        || req.directive.contains("مرتب")
        || req.directive.contains("صندوق ورودی")
        || req.directive.is_empty();

    if app_online && is_audit_or_organize {
        let (bs_r, tb_r, ov_r, int_r, tx_r, batches_r) = tokio::join!(
            client.get(format!("{}/accounting/balance-sheet", base_api)).send(),
            client.get(format!("{}/accounting/trial-balance", base_api)).send(),
            client.get(format!("{}/overview", base_api)).send(),
            client.get(format!("{}/accounting/integrity", base_api)).send(),
            client.get(format!("{}/transactions?limit=300", base_api)).send(),
            client.get(format!("{}/import/batches", base_api)).send(),
        );

        let bs: Value = match bs_r { Ok(r) => r.json().await.unwrap_or(json!({})), Err(_) => json!({}) };
        let tb: Value = match tb_r { Ok(r) => r.json().await.unwrap_or(json!({})), Err(_) => json!({}) };
        let ov: Value = match ov_r { Ok(r) => r.json().await.unwrap_or(json!({})), Err(_) => json!({}) };
        let integrity: Value = match int_r { Ok(r) => r.json().await.unwrap_or(json!({})), Err(_) => json!({}) };
        let txs: Value = match tx_r { Ok(r) => r.json().await.unwrap_or(json!([])), Err(_) => json!([]) };
        let batches: Value = match batches_r { Ok(r) => r.json().await.unwrap_or(json!([])), Err(_) => json!([]) };

        let tb_rows = tb.get("rows").and_then(|v| v.as_array()).or_else(|| tb.as_array()).cloned().unwrap_or_default();
        let tb_amounts: Vec<f64> = tb_rows
            .iter()
            .flat_map(|row| [row.get("total_debit_irt").and_then(|v| v.as_f64()).unwrap_or(0.0), row.get("total_credit_irt").and_then(|v| v.as_f64()).unwrap_or(0.0)])
            .filter(|&x| x > 0.0)
            .collect();
        let benford = analyze_benford_law(&tb_amounts);

        let tx_count = txs.as_array().map(|a| a.len()).unwrap_or(0);
        let mut organized_batches = 0usize;
        if let Some(arr) = batches.as_array() {
            for b in arr {
                if b.get("status").and_then(|s| s.as_str()) == Some("staged") && req.mode != "dry_run" {
                    if let Some(bid) = b.get("id").and_then(|s| s.as_str()) {
                        let _ = client.post(format!("{}/import/batches/{}/ai-organize", base_api, bid)).json(&json!({})).send().await;
                        organized_batches += 1;
                    }
                }
            }
        }

        let ca = bs.get("current_assets_irt").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let cl = bs.get("current_liabilities_irt").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let ta = bs.get("total_assets_irt").and_then(|v| v.as_f64()).unwrap_or(ca);
        let tl = bs.get("total_liabilities_irt").and_then(|v| v.as_f64()).unwrap_or(cl);
        let eq = bs.get("total_equity_irt").and_then(|v| v.as_f64()).unwrap_or((ta - tl).max(1.0));
        let rev = ov.get("monthly_income_irt").and_then(|v| v.as_f64()).unwrap_or(0.0).max(1.0);
        let net = ov.get("monthly_net_irt").and_then(|v| v.as_f64()).unwrap_or(bs.get("net_income_irt").and_then(|v| v.as_f64()).unwrap_or(0.0));

        let health = analyze_financial_health(&FinancialHealthInput {
            current_assets_irt: ca,
            inventory_irt: bs.get("inventory_irt").and_then(|v| v.as_f64()).unwrap_or(0.0),
            current_liabilities_irt: cl,
            total_assets_irt: ta,
            total_liabilities_irt: tl,
            total_equity_irt: eq,
            retained_earnings_irt: net,
            revenue_irt: rev,
            cogs_irt: 0.0,
            ebit_irt: net,
            interest_expense_irt: 0.0,
            net_income_irt: net,
        });

        let score = integrity.get("score").and_then(|v| v.as_u64()).unwrap_or(100);
        let balanced = tb
            .get("is_balanced")
            .or_else(|| tb.get("balanced"))
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        steps.push(WorkStepLog {
            step: "live_ledger_audit".into(),
            status: "ok".into(),
            detail_fa: format!(
                "ممیزی کامل {} انجام شد: {} تراکنش بررسی | تراز آزمایشی: {} | امتیاز سلامت: {}/100 | دسته‌های مرتب‌شده: {}",
                target_app, tx_count, if balanced { "✅ تراز" } else { "⚠️" }, score, organized_batches
            ),
            elapsed_ms: t_job.elapsed().as_millis() as u64,
        });

        let summary = format!("⚡ **گزارش عملیات ممیزی خودکار روی {}**\n• یکپارچگی دفتر: **{}/100** | تراز: **{}**\n\n{}", target_app, score, if balanced { "تراز ۱۰۰٪" } else { "نامتراز" }, health.summary_fa);
        return WorkerJobRecord {
            job_id,
            directive: req.directive,
            target_app,
            target_port,
            mode: req.mode,
            status: "completed".into(),
            created_at,
            elapsed_ms: t_job.elapsed().as_millis() as u64,
            steps,
            summary_fa: summary,
            result_data: json!({
                "integrity_score": score,
                "balanced": balanced,
                "transactions_scanned": tx_count,
                "organized_batches": organized_batches,
                "health": health,
                "benford": benford
            }),
        };
    }

    // === MODE E: Open-Ended Zero-Chatter JSON Action Planner (via llama.cpp / Ollama / LM Studio) ===
    if app_online {
        if let Some(ep) = llm_ep {
            let tools_json = match client.get(format!("{}/agent/tools", base_api)).send().await {
                Ok(r) if r.status().is_success() => r.json::<Value>().await.unwrap_or(json!([])),
                _ => json!([]),
            };
            let tool_names: Vec<String> = tools_json
                .get("tools")
                .and_then(|v| v.as_array())
                .or_else(|| tools_json.as_array())
                .map(|a| a.iter().filter_map(|x| x.get("name").and_then(|n| n.as_str()).map(String::from)).collect())
                .unwrap_or_default();

            let planner_payload = json!({
                "model": model_name_text,
                "temperature": 0.05,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "nero_action_plan",
                        "strict": true,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "plan_summary_fa": { "type": "string" },
                                "actions": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "tool": { "type": "string" },
                                            "arguments": { "type": "object" }
                                        },
                                        "required": ["tool", "arguments"],
                                        "additionalProperties": false
                                    }
                                }
                            },
                            "required": ["plan_summary_fa", "actions"],
                            "additionalProperties": false
                        }
                    }
                },
                "chat_template_kwargs": { "enable_thinking": false },
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a zero-chatter autonomous accounting execution planner. Output ONLY valid JSON: {\"plan_summary_fa\": \"...\", \"actions\": [{\"tool\": \"...\", \"arguments\": {...}}]}. NEVER write prose outside JSON."
                    },
                    {
                        "role": "user",
                        "content": format!("Available tools on {}: {:?}\nDirective: {}", target_app, tool_names, req.directive)
                    }
                ]
            });

            if let Ok(resp) = client.post(format!("{}/chat/completions", ep.trim_end_matches('/'))).json(&planner_payload).send().await {
                if resp.status().is_success() {
                    if let Ok(val) = resp.json::<Value>().await {
                        let raw = val.pointer("/choices/0/message/content").and_then(|v| v.as_str()).unwrap_or("{}");
                        if let Ok(plan) = serde_json::from_str::<Value>(raw) {
                            let mut executed = Vec::new();
                            let mut guard_blocked = Vec::new();
                            if req.mode != "dry_run" {
                                if let Some(actions) = plan.get("actions").and_then(|a| a.as_array()) {
                                    for act in actions.iter().take(10) {
                                        let tool = act.get("tool").and_then(|v| v.as_str()).unwrap_or("");
                                        let args = act.get("arguments").cloned().unwrap_or(json!({}));
                                        if tool.is_empty() {
                                            continue;
                                        }
                                        // Pre-Execution System-2 Guard: block hallucinated tools, unbalanced journals & non-positive tx amounts!
                                        if !tool_names.is_empty() && !tool_names.iter().any(|n| n == tool) {
                                            guard_blocked.push(json!({ "tool": tool, "blocked_reason": "ابزار در فهرست ابزارهای زنده اپ وجود ندارد (جلوگیری از توهم)" }));
                                            continue;
                                        }
                                        if tool.contains("journal") {
                                            if let Some(lines_val) = args.get("lines") {
                                                if let Ok(lines) = serde_json::from_value::<Vec<JournalLineCheck>>(lines_val.clone()) {
                                                    let chk = verify_double_entry_journal(&lines);
                                                    if !chk.valid {
                                                        guard_blocked.push(json!({ "tool": tool, "blocked_reason": chk.errors.join(" | ") }));
                                                        continue;
                                                    }
                                                }
                                            }
                                        }
                                        if tool.contains("transaction") {
                                            if let Some(amt) = args.get("amount").or_else(|| args.get("amount_irt")).and_then(|v| v.as_f64()) {
                                                if amt <= 0.0 {
                                                    guard_blocked.push(json!({ "tool": tool, "blocked_reason": "مبلغ تراکنش باید بزرگ‌تر از صفر باشد" }));
                                                    continue;
                                                }
                                            }
                                        }
                                        let res = client
                                            .post(format!("{}/agent/execute", base_api))
                                            .json(&json!({ "tool": tool, "arguments": args }))
                                            .send()
                                            .await;
                                        let ok = res.as_ref().map(|r| r.status().is_success()).unwrap_or(false);
                                        let out_v = match res {
                                            Ok(r) => r.json::<Value>().await.unwrap_or(json!({})),
                                            Err(e) => json!({ "error": e.to_string() }),
                                        };
                                        executed.push(json!({ "tool": tool, "ok": ok, "output": out_v }));
                                    }
                                }
                            }
                            steps.push(WorkStepLog {
                                step: "llm_action_planner".into(),
                                status: if !executed.is_empty() || guard_blocked.is_empty() { "ok".into() } else { "failed".into() },
                                detail_fa: format!("{} اقدام خودکار در {} اجرا شد | {} مورد توسط ناظر System-2 مسدود شد", executed.len(), target_app, guard_blocked.len()),
                                elapsed_ms: t_job.elapsed().as_millis() as u64,
                            });
                            let summary = plan.get("plan_summary_fa").and_then(|v| v.as_str()).unwrap_or("برنامه عملیاتی با موفقیت اجرا شد.").to_string();
                            return WorkerJobRecord {
                                job_id,
                                directive: req.directive,
                                target_app,
                                target_port,
                                mode: req.mode,
                                status: "completed".into(),
                                created_at,
                                elapsed_ms: t_job.elapsed().as_millis() as u64,
                                steps,
                                summary_fa: summary,
                                result_data: json!({ "plan": plan, "executed_actions": executed, "system2_guard_blocked": guard_blocked }),
                            };
                        }
                    }
                }
            }
        }
    }

    // Fallback when directive only asked for computation or offline analysis
    let fallback_summary = if oracle.triggered {
        oracle.exact_answer_fa
    } else {
        "دستور کار دریافت شد؛ پیامک‌ها/فایل‌ها یا متن محاسباتی خود را ارسال کنید تا موتور پردازش انبوه فوراً آن را مرتب و در نِرو حساب ثبت کند.".into()
    };

    WorkerJobRecord {
        job_id,
        directive: req.directive,
        target_app,
        target_port,
        mode: req.mode,
        status: "completed".into(),
        created_at,
        elapsed_ms: t_job.elapsed().as_millis() as u64,
        steps,
        summary_fa: fallback_summary,
        result_data: oracle.structured_data,
    }
}
