use crate::catalog::{curated_model_catalog, models_dir};
use crate::hardware::detect_hardware;
use crate::runtime::RuntimeManager;
use axum::{
    extract::State,
    http::StatusCode,
    response::{Html, IntoResponse, Json},
    routing::{get, post},
    Router,
};
use base64::{engine::general_purpose::STANDARD as B64, Engine};
use nero_simd_ocr::{
    edition_system_prompt, enhance_receipt_image_bytes, fast_parse_persian_financial_text,
    verify_double_entry_journal, JournalLineCheck,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;
use tower_http::cors::CorsLayer;

const DASHBOARD_HTML: &str = include_str!("dashboard.html");

#[derive(Clone)]
pub struct AppState {
    pub runtime: Arc<RuntimeManager>,
}

pub fn build_router(runtime: Arc<RuntimeManager>) -> Router {
    let state = AppState { runtime };
    Router::new()
        .route("/", get(serve_dashboard))
        // OpenAI-compatible Local Gateway (plugs straight into ALL 4 Nero Hesab Apps!)
        .route("/v1/models", get(list_openai_models))
        .route("/v1/chat/completions", post(chat_completions))
        // Specialized High-Speed Persian OCR & Accounting Guard APIs
        .route("/v1/ocr/receipt", post(ocr_receipt_handler))
        .route("/v1/accounting/verify-journal", post(verify_journal_handler))
        // Management & Telemetry APIs
        .route("/api/v1/health", get(health_handler))
        .route("/api/v1/hardware", get(hardware_handler))
        .route("/api/v1/catalog", get(catalog_handler))
        .route("/api/v1/apps-status", get(apps_status_handler))
        .route("/api/v1/models/download", post(download_model_handler))
        .route("/api/v1/downloads", get(downloads_handler))
        .route("/api/v1/runtime/start", post(start_runtime_handler))
        .route("/api/v1/runtime/stop", post(stop_runtime_handler))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn serve_dashboard() -> Html<&'static str> {
    Html(DASHBOARD_HTML)
}

async fn health_handler(State(state): State<AppState>) -> Json<Value> {
    let hw = detect_hardware();
    let backend = state.runtime.status().await;
    Json(json!({
        "status": "ok",
        "service": "nero-local-ai",
        "version": env!("CARGO_PKG_VERSION"),
        "simd_backend": hw.simd_backend,
        "models_dir": models_dir().display().to_string(),
        "backend": backend
    }))
}

async fn hardware_handler() -> Json<Value> {
    Json(json!(detect_hardware()))
}

async fn catalog_handler() -> Json<Value> {
    Json(json!(curated_model_catalog()))
}

async fn apps_status_handler(State(state): State<AppState>) -> Json<Value> {
    let apps = [
        ("personal", "نِرو شخصی (Nero Personal)", 4781u16),
        ("freelance", "نِرو فریلنس (Nero Freelance)", 4780u16),
        ("business", "نِرو بیزینس (Nero Business)", 4782u16),
        ("corporate", "نِرو شرکتی (Nero Corporate)", 4783u16),
    ];
    let mut out = Vec::with_capacity(4);
    for (id, name_fa, port) in apps {
        let online = state
            .runtime
            .client
            .get(format!("http://127.0.0.1:{}/api/v1/health", port))
            .timeout(std::time::Duration::from_millis(350))
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false);
        out.push(json!({
            "id": id,
            "name_fa": name_fa,
            "port": port,
            "online": online
        }));
    }
    Json(json!(out))
}

async fn list_openai_models(State(state): State<AppState>) -> Json<Value> {
    let ts = chrono::Utc::now().timestamp();
    let virtual_models = [
        ("nero-accounting-auto", "روتر هوشمند دو-مدله (حسابداری Qwen3 + OCR بینایی Qwen2.5-VL)"),
        ("nero-ocr-vision", "موتور تخصصی SIMD + Vision OCR رسید و فاکتور فارسی"),
        ("nero-personal-ai", "مدل محلی نِرو شخصی (ساده و روزمره)"),
        ("nero-freelance-ai", "مدل محلی نِرو فریلنس (پروژه و چندارزی)"),
        ("nero-business-ai", "مدل محلی نِرو بیزینس (بازرگانی: استاندارد ۱، ۲، ۸، ۴۳)"),
        ("nero-corporate-cfo", "مدل محلی نِرو شرکتی (کامل ۴۴ استاندارد ایران + ماده ۱۴۰)"),
    ];
    let mut data: Vec<Value> = virtual_models
        .iter()
        .map(|(id, desc)| {
            json!({
                "id": id,
                "object": "model",
                "created": ts,
                "owned_by": "nero-local-ai",
                "description": desc
            })
        })
        .collect();
    let st = state.runtime.status().await;
    for m in st.ollama_models {
        data.push(json!({
            "id": m,
            "object": "model",
            "created": ts,
            "owned_by": "ollama-bridge"
        }));
    }
    Json(json!({ "object": "list", "data": data }))
}

fn payload_has_image(body: &Value) -> bool {
    body.get("messages")
        .and_then(|m| m.as_array())
        .map(|msgs| {
            msgs.iter().any(|msg| {
                msg.get("content")
                    .and_then(|c| c.as_array())
                    .map(|parts| {
                        parts.iter().any(|p| {
                            p.get("type").and_then(|t| t.as_str()) == Some("image_url")
                                || p.get("image_url").is_some()
                        })
                    })
                    .unwrap_or(false)
            })
        })
        .unwrap_or(false)
}

/// Applies native AVX2/NEON SIMD contrast enhancement to any embedded base64 data-URL receipt images BEFORE forwarding to Vision LLM!
fn preprocess_multimodal_images_in_place(body: &mut Value) -> usize {
    let mut enhanced = 0usize;
    if let Some(msgs) = body.get_mut("messages").and_then(|m| m.as_array_mut()) {
        for msg in msgs {
            if let Some(parts) = msg.get_mut("content").and_then(|c| c.as_array_mut()) {
                for part in parts {
                    if let Some(url) = part
                        .get("image_url")
                        .and_then(|iu| iu.get("url"))
                        .and_then(|u| u.as_str())
                        .map(String::from)
                    {
                        if let Some(idx) = url.find("base64,") {
                            let b64_part = &url[idx + 7..];
                            if let Ok(raw) = B64.decode(b64_part) {
                                if let Ok(rep) = enhance_receipt_image_bytes(&raw) {
                                    let new_url = format!("data:image/png;base64,{}", B64.encode(&rep.enhanced_png_bytes));
                                    if let Some(obj) = part.get_mut("image_url").and_then(|v| v.as_object_mut()) {
                                        obj.insert("url".into(), json!(new_url));
                                        enhanced += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    enhanced
}

/// OpenAI-compatible `/v1/chat/completions` serving ALL 4 Nero Hesab apps:
/// - Automatically detects multimodal receipt images -> runs AVX2/NEON SIMD enhancement -> routes to Vision OCR model!
/// - Injects edition-appropriate Iranian Accounting Standards grounding (keeps Personal simple, Corporate full 44 standards)!
/// - Routes seamlessly to native `llama.cpp` -> Ollama bridge -> built-in zero-latency deterministic Persian Accounting engine!
async fn chat_completions(
    State(state): State<AppState>,
    Json(mut body): Json<Value>,
) -> impl IntoResponse {
    let req_model = body
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or("nero-accounting-auto")
        .to_string();
    let has_img = payload_has_image(&body) || req_model == "nero-ocr-vision";
    let simd_enhanced_count = if has_img {
        preprocess_multimodal_images_in_place(&mut body)
    } else {
        0
    };

    // Inject edition-specific Iranian Accounting prompt if caller didn't supply a system prompt
    if let Some(msgs) = body.get_mut("messages").and_then(|m| m.as_array_mut()) {
        let has_sys = msgs
            .first()
            .and_then(|m| m.get("role"))
            .and_then(|r| r.as_str())
            == Some("system");
        if !has_sys {
            let prompt_key = if has_img { "ocr" } else { req_model.as_str() };
            msgs.insert(0, json!({ "role": "system", "content": edition_system_prompt(prompt_key) }));
        }
    }

    let st = state.runtime.status().await;
    let target_ep = if has_img {
        st.ocr_endpoint.as_ref().or(st.accounting_endpoint.as_ref())
    } else {
        st.accounting_endpoint.as_ref()
    };

    if let Some(ep) = target_ep {
        let mut fwd = body.clone();
        // Map virtual model alias to concrete Ollama model if bridging through Ollama
        if st.active_backend == "ollama_bridge" {
            let chosen = if has_img {
                st.ollama_models
                    .iter()
                    .find(|m| m.contains("vl") || m.contains("vision") || m.contains("gemma3") || m.contains("ocr"))
                    .cloned()
                    .unwrap_or_else(|| "qwen2.5vl:7b".to_string())
            } else {
                st.ollama_models
                    .iter()
                    .find(|m| m.contains("qwen3") || m.contains("qwen2.5") || m.contains("gemma3"))
                    .cloned()
                    .or_else(|| st.ollama_models.first().cloned())
                    .unwrap_or_else(|| "qwen3:8b".to_string())
            };
            if let Some(obj) = fwd.as_object_mut() {
                obj.insert("model".into(), json!(chosen));
            }
        }

        if let Ok(resp) = state
            .runtime
            .client
            .post(format!("{}/chat/completions", ep.trim_end_matches('/')))
            .json(&fwd)
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(mut out) = resp.json::<Value>().await {
                    if let Some(obj) = out.as_object_mut() {
                        obj.insert("nero_backend".into(), json!(st.active_backend));
                        obj.insert("nero_simd_enhanced_images".into(), json!(simd_enhanced_count));
                    }
                    return (StatusCode::OK, Json(out));
                }
            }
        }
    }

    // Ultra-fast Built-In Deterministic Persian Accounting & OCR Fallback (works instantaneously before any GGUF is downloaded!)
    let user_text_owned = body
        .get("messages")
        .and_then(|m| m.as_array())
        .and_then(|arr| arr.iter().rev().find(|x| x.get("role").and_then(|r| r.as_str()) == Some("user")))
        .and_then(|m| m.get("content"))
        .map(|c| {
            if let Some(s) = c.as_str() {
                s.to_string()
            } else if let Some(parts) = c.as_array() {
                parts
                    .iter()
                    .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                    .collect::<Vec<_>>()
                    .join("\n")
            } else {
                String::new()
            }
        })
        .unwrap_or_default();
    let user_text = user_text_owned.as_str();

    let reply = if let Some(parsed) = fast_parse_persian_financial_text(user_text) {
        format!(
            "تحلیل سریع موتور بومی نِرو ({}):\n• نوع: {}\n• مبلغ: {:.0} تومان{}\n• دسته‌بندی پیشنهادی: {} (کد کل: {})\n{}",
            nero_simd_ocr::active_simd_backend(),
            if parsed.kind == "income" { "درآمد / واریز" } else { "هزینه / برداشت" },
            parsed.amount_toman,
            if parsed.raw_amount_was_rial { " (تبدیل خودکار از ریال)" } else { "" },
            parsed.suggested_category,
            parsed.suggested_gl_code,
            "برای فعال‌سازی استدلال کامل LLM و خواندن عکس رسیدها، از داشبورد http://127.0.0.1:4790 مدل Qwen3-8B و Qwen2.5-VL-7B را با ۱ کلیک دانلود و اجرا کنید."
        )
    } else if user_text.contains("۴۳") || user_text.contains("43") || user_text.contains("پیش‌دریافت") {
        "مطابق استاندارد حسابداری شماره ۴۳ ایران (لازم‌الاجرا از ۱۴۰۴ — معادل IFRS 15):\n۱. هنگام دریافت پیش‌پرداخت: بدهکار بانک (۱۰۱۰) / بستانکار پیش‌دریافت مشتریان ـ تعهد قراردادی (۲۱۶۰) — پیش‌دریافت در این مرحله درآمد نیست!\n۲. پس از تحقق تعهد عملکردی (مرحله ۵): بدهکار پیش‌دریافت مشتریان (۲۱۶۰) / بستانکار درآمد فروش کالا و خدمات (۴۱۰۰).\n(سند کاملاً تراز است — جهت فعال‌سازی مدل عصبی محلی، Qwen3-8B را در http://127.0.0.1:4790 دانلود کنید.)".to_string()
    } else if user_text.contains("۴۴") || user_text.contains("44") || user_text.contains("اجاره") {
        "مطابق استاندارد حسابداری شماره ۴۴ ایران (اجاره‌ها — معادل IFRS 16، لازم‌الاجرا از ۱۴۰۵):\nارزش فعلی اقساط اجاره (PV) محاسبه شده و به‌عنوان بدهکار دارایی حق استفاده (۱۵۵۰) و بستانکار بدهی اجاره (۲۳۲۰) ثبت می‌شود؛ سپس ماهانه استهلاک دارایی حق استفاده (۶۴۰۰/۱۵۵۹) و هزینه مالی بهره اجاره (۶۲۱۰) شناسایی می‌گردد.".to_string()
    } else if user_text.contains("۱۴۰") || user_text.contains("اندوخته") {
        "مطابق ماده ۱۴۰ لایحه قانونی قانون تجارت: هر سال ۵٪ (یک‌بیستم) از سود خالص شرکت به حساب اندوخته قانونی (۳۱۵۰) منتقل می‌شود تا زمانی که مانده اندوخته به ۱۰٪ سرمایه ثبت‌شده برسد؛ باقی‌مانده سود به سود انباشته (۳۲۰۰) انتقال می‌یابد.".to_string()
    } else {
        format!(
            "موتور محلی نِرو AI آماده و فعال است (شتاب سخت‌افزاری: {}). برای پاسخ‌گویی عصبی کامل و OCR تصاویر فاکتور روی سخت‌افزار خودتان، از صفحه http://127.0.0.1:4790 یکی از مدل‌های پیشنهادی Qwen3 (حسابداری) و Qwen2.5-VL (OCR) را دانلود کنید یا Ollama را روشن نمایید.",
            nero_simd_ocr::active_simd_backend()
        )
    };

    (
        StatusCode::OK,
        Json(json!({
            "id": format!("chatcmpl-nero-{}", chrono::Utc::now().timestamp_millis()),
            "object": "chat.completion",
            "created": chrono::Utc::now().timestamp(),
            "model": req_model,
            "nero_backend": "simd_deterministic_builtin",
            "nero_simd_enhanced_images": simd_enhanced_count,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": reply },
                "finish_reason": "stop"
            }]
        })),
    )
}

#[derive(Deserialize)]
struct OcrReceiptRequest {
    image_base64: Option<String>,
    text: Option<String>,
}

async fn ocr_receipt_handler(
    State(state): State<AppState>,
    Json(req): Json<OcrReceiptRequest>,
) -> impl IntoResponse {
    let mut simd_report: Option<Value> = None;
    let mut enhanced_b64: Option<String> = None;

    if let Some(ref raw_b64) = req.image_base64 {
        let cleaned = raw_b64
            .split("base64,")
            .last()
            .unwrap_or(raw_b64)
            .trim();
        match B64.decode(cleaned) {
            Ok(bytes) => match enhance_receipt_image_bytes(&bytes) {
                Ok(rep) => {
                    enhanced_b64 = Some(B64.encode(&rep.enhanced_png_bytes));
                    simd_report = Some(json!({
                        "simd_backend": rep.simd_backend,
                        "original_size": [rep.original_width, rep.original_height],
                        "output_size": [rep.output_width, rep.output_height],
                        "otsu_threshold": rep.otsu_threshold,
                        "mean_luminance": rep.mean_luminance,
                        "processing_us": rep.processing_us
                    }));
                }
                Err(e) => {
                    return (StatusCode::BAD_REQUEST, Json(json!({ "error": e })));
                }
            },
            Err(e) => {
                return (StatusCode::BAD_REQUEST, Json(json!({ "error": format!("Base64 نامعتبر: {}", e) })));
            }
        }
    }

    let fast_parsed = req.text.as_deref().and_then(fast_parse_persian_financial_text);

    // If Vision LLM endpoint is active and image was provided, forward SIMD-enhanced image to Vision OCR model!
    let mut vision_llm_result: Option<Value> = None;
    if let Some(ref eb64) = enhanced_b64 {
        let st = state.runtime.status().await;
        if let Some(ep) = st.ocr_endpoint.as_ref() {
            let model_name = if st.active_backend == "ollama_bridge" {
                st.ollama_models
                    .iter()
                    .find(|m| m.contains("vl") || m.contains("vision") || m.contains("gemma3"))
                    .cloned()
                    .unwrap_or_else(|| "qwen2.5vl:7b".to_string())
            } else {
                "nero-ocr-vision".to_string()
            };
            let payload = json!({
                "model": model_name,
                "temperature": 0.05,
                "messages": [
                    { "role": "system", "content": edition_system_prompt("ocr") },
                    {
                        "role": "user",
                        "content": [
                            { "type": "text", "text": "این تصویر رسید/فاکتور ایرانی را دقیقاً استخراج کن و فقط JSON معتبر بده." },
                            { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{}", eb64) } }
                        ]
                    }
                ]
            });
            if let Ok(resp) = state
                .runtime
                .client
                .post(format!("{}/chat/completions", ep.trim_end_matches('/')))
                .json(&payload)
                .send()
                .await
            {
                if resp.status().is_success() {
                    if let Ok(val) = resp.json::<Value>().await {
                        vision_llm_result = val
                            .pointer("/choices/0/message/content")
                            .cloned();
                    }
                }
            }
        }
    }

    (
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "simd_preprocessing": simd_report,
            "fast_text_extraction": fast_parsed,
            "vision_llm_extraction": vision_llm_result,
            "has_enhanced_image": enhanced_b64.is_some()
        })),
    )
}

#[derive(Deserialize)]
struct VerifyJournalReq {
    lines: Vec<JournalLineCheck>,
}

async fn verify_journal_handler(Json(req): Json<VerifyJournalReq>) -> Json<Value> {
    Json(json!(verify_double_entry_journal(&req.lines)))
}

#[derive(Deserialize)]
struct ModelIdReq {
    model_id: String,
}

async fn download_model_handler(
    State(state): State<AppState>,
    Json(req): Json<ModelIdReq>,
) -> impl IntoResponse {
    match state.runtime.spawn_download(req.model_id.clone()) {
        Ok(()) => (
            StatusCode::ACCEPTED,
            Json(json!({ "ok": true, "message": format!("دانلود مدل {} در پس‌زمینه شروع شد", req.model_id) })),
        ),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "ok": false, "error": e }))),
    }
}

async fn downloads_handler(State(state): State<AppState>) -> Json<Value> {
    let map = state.runtime.downloads.lock().await;
    Json(json!(map.values().cloned().collect::<Vec<_>>()))
}

async fn start_runtime_handler(
    State(state): State<AppState>,
    Json(req): Json<ModelIdReq>,
) -> impl IntoResponse {
    match state.runtime.start_llama_model(&req.model_id).await {
        Ok(msg) => (StatusCode::OK, Json(json!({ "ok": true, "message": msg }))),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "ok": false, "error": e }))),
    }
}

async fn stop_runtime_handler(State(state): State<AppState>) -> Json<Value> {
    state.runtime.stop_all().await;
    Json(json!({ "ok": true, "message": "موتورهای محلی llama.cpp متوقف شدند" }))
}
