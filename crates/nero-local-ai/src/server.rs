use crate::catalog::{curated_model_catalog, models_dir};
use crate::hardware::detect_hardware;
use crate::runtime::RuntimeManager;
use axum::{
    extract::State,
    http::StatusCode,
    response::{Html, IntoResponse},
    routing::{get, post},
    Json, Router,
};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use nero_math_engine::{
    all_44_iranian_standards, eval_expression, execute_native_math_tool,
    native_math_tool_definitions, run_neuro_symbolic_oracle,
};
use nero_simd_ocr::{
    accounting_guard::{edition_system_prompt, verify_double_entry_journal, JournalLineCheck},
    active_simd_backend, enhance_receipt_image_bytes, fast_parse_persian_financial_text,
    run_simd_benchmark,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Instant;
use tower_http::cors::{Any, CorsLayer};

const DASHBOARD_HTML: &str = include_str!("dashboard.html");

#[derive(Clone)]
pub struct AppState {
    pub runtime: Arc<RuntimeManager>,
}

pub fn build_router(state: AppState) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    Router::new()
        // Built-in RTL Persian Control Panel & Live Math/Accounting Lab
        .route("/", get(|| async { Html(DASHBOARD_HTML) }))
        // Engine Health, Hardware, Catalog, Speed Benchmarks & 4-App Live Probe
        .route("/api/v1/health", get(health_handler))
        .route("/api/v1/hardware", get(hardware_handler))
        .route("/api/v1/catalog", get(catalog_handler))
        .route("/api/v1/benchmark", get(benchmark_handler))
        .route("/api/v1/apps-status", get(apps_status_handler))
        .route("/api/v1/models/download", post(download_model_handler))
        .route("/api/v1/downloads", get(downloads_status_handler))
        .route("/api/v1/runtime/start", post(start_runtime_handler))
        .route("/api/v1/runtime/stop", post(stop_runtime_handler))
        // OpenAI-Compatible Unified Neuro-Symbolic Endpoints (used by ALL 4 Nero Hesab Apps!)
        .route("/v1/models", get(openai_models_handler))
        .route("/v1/chat/completions", post(openai_chat_completions_handler))
        // Direct SIMD Vision OCR, Exact 128-bit Math, 9 Iranian Solvers & 44 Standards Guard
        .route("/v1/ocr/receipt", post(ocr_receipt_handler))
        .route("/v1/accounting/verify-journal", post(verify_journal_handler))
        .route("/v1/math/eval", post(math_eval_handler))
        .route("/v1/math/solve", post(math_solve_handler))
        .route("/v1/math/oracle", post(math_oracle_handler))
        .route("/v1/standards", get(standards_handler))
        .layer(cors)
        .with_state(state)
}

async fn health_handler(State(state): State<AppState>) -> Json<Value> {
    let st = state.runtime.status().await;
    Json(json!({
        "status": "ok",
        "service": "nero-local-ai",
        "version": env!("CARGO_PKG_VERSION"),
        "architecture": "neuro-symbolic-v2 (exact-128bit-math + 44-standards-oracle + simd-ocr + llama.cpp-turbo)",
        "simd_backend": active_simd_backend(),
        "models_dir": models_dir().display().to_string(),
        "backend": st
    }))
}

async fn hardware_handler() -> Json<Value> {
    Json(json!(detect_hardware()))
}

async fn catalog_handler() -> Json<Value> {
    Json(json!(curated_model_catalog()))
}

async fn standards_handler() -> Json<Value> {
    let list = all_44_iranian_standards();
    let active = list.iter().filter(|s| s.status == "active").count();
    let superseded = list.len() - active;
    Json(json!({
        "authority": "سازمان حسابرسی (audit.org.ir — تا ۱۴۰۵)",
        "total": list.len(),
        "active": active,
        "superseded": superseded,
        "standards": list
    }))
}

async fn benchmark_handler() -> Json<Value> {
    // 1. Live SIMD 2.07MP image pipeline benchmark (AVX2/NEON vs Scalar)
    let simd_bench = run_simd_benchmark();

    // 2. Live 10,000-op Exact 128-bit Fixed-Point Math Engine benchmark
    let iterations = 10_000u64;
    let t_math = Instant::now();
    let mut acc = 0.0f64;
    for i in 0..iterations {
        if let Ok(r) = eval_expression("(45000000 + 12500000) * 1.10 - 3200000") {
            acc += r.value + (i as f64) * 0.0;
        }
    }
    let math_us = t_math.elapsed().as_micros().max(1) as u64;
    let math_ops_per_sec = ((iterations as f64) * 1_000_000.0 / (math_us as f64)).round();

    Json(json!({
        "ok": true,
        "simd": simd_bench,
        "exact_math_128bit": {
            "iterations": iterations,
            "total_us": math_us,
            "avg_us_per_eval": ((math_us as f64 / iterations as f64) * 100.0).round() / 100.0,
            "ops_per_sec": math_ops_per_sec,
            "sample_verified_value": (acc / iterations as f64).round()
        }
    }))
}

/// Probes ALL 4 Nero Hesab desktop apps simultaneously so the user sees live connection health!
async fn apps_status_handler(State(state): State<AppState>) -> Json<Value> {
    let apps = [
        ("personal", "نِرو شخصی (Nero Personal)", 4781u16),
        ("freelance", "نِرو فریلنسر (Nero Freelance)", 4780u16),
        ("business", "نِرو کسب‌وکار (Nero Business)", 4782u16),
        ("corporate", "نِرو شرکتی (Nero Corporate ERP)", 4783u16),
    ];
    let mut results = Vec::new();
    for (id, title, port) in apps {
        let url = format!("http://127.0.0.1:{}/api/v1/health", port);
        let online = state
            .runtime
            .client
            .get(&url)
            .timeout(std::time::Duration::from_millis(350))
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false);
        results.push(json!({
            "id": id,
            "title": title,
            "port": port,
            "online": online
        }));
    }
    Json(json!(results))
}

async fn openai_models_handler() -> Json<Value> {
    let now = chrono::Utc::now().timestamp();
    let virtual_models = [
        "nero-accounting-auto",
        "nero-math-pro",
        "nero-ocr-vision",
        "nero-personal-ai",
        "nero-freelance-ai",
        "nero-business-ai",
        "nero-corporate-cfo",
    ];
    let data: Vec<Value> = virtual_models
        .iter()
        .map(|id| {
            json!({
                "id": id,
                "object": "model",
                "created": now,
                "owned_by": "nero-local-ai-v2"
            })
        })
        .collect();
    Json(json!({ "object": "list", "data": data }))
}

fn infer_edition_from_model(model: &str) -> &'static str {
    let m = model.to_lowercase();
    if m.contains("ocr") || m.contains("vl") || m.contains("vision") {
        "ocr"
    } else if m.contains("personal") {
        "personal"
    } else if m.contains("freelance") {
        "freelance"
    } else if m.contains("business") {
        "business"
    } else if m.contains("corporate") || m.contains("cfo") || m.contains("math") {
        "corporate"
    } else {
        "auto"
    }
}

/// Extracts the latest user message text from either plain string or OpenAI multimodal array content.
fn extract_latest_user_text(body: &Value) -> String {
    body.get("messages")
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
        .unwrap_or_default()
}

/// Separates `<think>...</think>` reasoning blocks (Qwen3 / DeepSeek-R1) into clean `reasoning_content` + crisp Persian `content`!
fn split_thinking_tags(raw: &str) -> (Option<String>, String) {
    if let (Some(start), Some(end)) = (raw.find("<think>"), raw.find("</think>")) {
        if end > start + 7 {
            let thought = raw[start + 7..end].trim().to_string();
            let rest = format!("{}{}", &raw[..start], &raw[end + 8..]).trim().to_string();
            let final_content = if rest.is_empty() { thought.clone() } else { rest };
            return (Some(thought), final_content);
        }
    }
    (None, raw.to_string())
}

/// Selects the strongest available Ollama/LM Studio model automatically (prioritizing MoE & Math/Reasoning models!).
fn pick_best_bridge_model(models: &[String], has_img: bool, prefer_math: bool) -> String {
    if has_img {
        return models
            .iter()
            .find(|m| {
                let l = m.to_lowercase();
                l.contains("qwen3-vl") || l.contains("qwen3vl")
            })
            .or_else(|| {
                models.iter().find(|m| {
                    let l = m.to_lowercase();
                    l.contains("vl") || l.contains("vision") || l.contains("gemma3") || l.contains("ocr")
                })
            })
            .cloned()
            .unwrap_or_else(|| "qwen2.5vl:7b".to_string());
    }
    if prefer_math {
        if let Some(m) = models.iter().find(|m| {
            let l = m.to_lowercase();
            l.contains("30b-a3b") || l.contains("deepseek-r1") || l.contains("qwen3:14b") || l.contains("qwen3:32b")
        }) {
            return m.clone();
        }
    }
    models
        .iter()
        .find(|m| {
            let l = m.to_lowercase();
            l.contains("qwen3") || l.contains("deepseek-r1") || l.contains("gemma3") || l.contains("qwen2.5")
        })
        .or_else(|| models.first())
        .cloned()
        .unwrap_or_else(|| "qwen3:8b".to_string())
}

/// Unified OpenAI `/v1/chat/completions` — Neuro-Symbolic V2 Pipeline:
/// 1. Native AVX2/NEON SIMD image enhancement on multimodal receipt/invoice inputs.
/// 2. Sub-millisecond Neuro-Symbolic Exact 128-bit Math & 44-Standards Oracle pre-computation.
/// 3. Native autonomous multi-turn math tool loop (up to 4 rounds) when local LLM is online + `<think>` separation.
/// 4. Instant 100%-exact Persian Neuro-Symbolic answer even before any GGUF weights are downloaded!
async fn openai_chat_completions_handler(
    State(state): State<AppState>,
    Json(mut body): Json<Value>,
) -> impl IntoResponse {
    let t_start = Instant::now();
    let req_model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("nero-accounting-auto")
        .to_string();
    let edition = infer_edition_from_model(&req_model);
    let user_text = extract_latest_user_text(&body);

    // Phase 1: Native AVX2/NEON SIMD enhancement on any embedded base64 receipt/invoice images
    let mut has_img = false;
    let mut simd_enhanced_count = 0usize;
    if let Some(msgs) = body.get_mut("messages").and_then(|m| m.as_array_mut()) {
        for msg in msgs.iter_mut() {
            if let Some(parts) = msg.get_mut("content").and_then(|c| c.as_array_mut()) {
                for part in parts.iter_mut() {
                    if let Some(url_str) = part
                        .get("image_url")
                        .and_then(|iu| iu.get("url"))
                        .and_then(|u| u.as_str())
                        .map(String::from)
                    {
                        has_img = true;
                        if let Some(b64_part) = url_str.split("base64,").nth(1) {
                            if let Ok(raw_bytes) = B64.decode(b64_part.trim()) {
                                if let Ok(rep) = enhance_receipt_image_bytes(&raw_bytes) {
                                    let enhanced_url = format!(
                                        "data:image/png;base64,{}",
                                        B64.encode(&rep.enhanced_png_bytes)
                                    );
                                    if let Some(iu) = part.get_mut("image_url").and_then(|v| v.as_object_mut()) {
                                        iu.insert("url".into(), json!(enhanced_url));
                                        simd_enhanced_count += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Phase 2: Sub-millisecond Neuro-Symbolic Exact Math & Accounting Oracle!
    let oracle = run_neuro_symbolic_oracle(&user_text);

    // Inject edition-scoped + anti-hallucination math grounding system prompt
    if let Some(msgs) = body.get_mut("messages").and_then(|m| m.as_array_mut()) {
        let mut sys_prompt = edition_system_prompt(if has_img { "ocr" } else { edition }).to_string();
        sys_prompt.push_str(
            "\nقانون طلایی ریاضیات نِرو: هرگز ضرب، تقسیم، مالیات، ارزش فعلی (PV) یا تراز سند را در ذهن حدس نزن! \
             اگر بلوک [NERO_EXACT_MATH_ORACLE] وجود دارد دقیقاً از ارقام تاییدشده آن استفاده کن، و برای هر محاسبه اضافی ابزار nero_exact_calc را صدا بزن."
        );
        if oracle.triggered {
            sys_prompt.push_str("\n\n");
            sys_prompt.push_str(&oracle.llm_grounding_block);
        }

        let has_system = msgs
            .first()
            .and_then(|m| m.get("role"))
            .and_then(|r| r.as_str())
            == Some("system");
        if has_system {
            if let Some(existing) = msgs[0].get("content").and_then(|c| c.as_str()).map(String::from) {
                if !existing.contains("NERO_EXACT_MATH_ORACLE") && oracle.triggered {
                    msgs[0]["content"] = json!(format!("{}\n\n{}", existing, oracle.llm_grounding_block));
                }
            }
        } else {
            msgs.insert(0, json!({ "role": "system", "content": sys_prompt }));
        }
    }

    // Phase 3: Forward to Native llama.cpp Turbo / Ollama / LM Studio with Autonomous Math Tool Loop!
    let st = state.runtime.status().await;
    let target_ep = if has_img {
        st.ocr_endpoint.as_ref().or(st.accounting_endpoint.as_ref())
    } else {
        st.accounting_endpoint.as_ref()
    };

    if let Some(ep) = target_ep {
        let mut fwd = body.clone();
        let caller_supplied_tools = fwd.get("tools").and_then(|t| t.as_array()).map(|a| !a.is_empty()).unwrap_or(false);
        let enable_internal_math_loop = !caller_supplied_tools && !has_img;

        if enable_internal_math_loop {
            if let Some(obj) = fwd.as_object_mut() {
                obj.insert("tools".into(), json!(native_math_tool_definitions()));
                obj.insert("tool_choice".into(), json!("auto"));
                // Lower temperature slightly on math/accounting questions for surgical precision
                if oracle.triggered && obj.get("temperature").is_none() {
                    obj.insert("temperature".into(), json!(0.15));
                }
            }
        }

        // Map virtual model alias to best installed model on Ollama / LM Studio bridges
        if st.active_backend == "ollama_bridge" {
            let chosen = pick_best_bridge_model(&st.ollama_models, has_img, oracle.triggered || req_model.contains("math"));
            if let Some(obj) = fwd.as_object_mut() {
                obj.insert("model".into(), json!(chosen));
            }
        } else if st.active_backend == "lm_studio_bridge" && !st.lm_studio_models.is_empty() {
            let chosen = pick_best_bridge_model(&st.lm_studio_models, has_img, oracle.triggered || req_model.contains("math"));
            if let Some(obj) = fwd.as_object_mut() {
                obj.insert("model".into(), json!(chosen));
            }
        }

        let mut internal_math_calls = 0usize;
        let max_rounds = if enable_internal_math_loop { 4 } else { 1 };

        for _round in 0..max_rounds {
            let resp = match state
                .runtime
                .client
                .post(format!("{}/chat/completions", ep.trim_end_matches('/')))
                .json(&fwd)
                .send()
                .await
            {
                Ok(r) if r.status().is_success() => r,
                _ => break,
            };

            let Ok(mut out) = resp.json::<Value>().await else {
                break;
            };

            // Check if the local LLM invoked any of our internal exact Rust math/accounting tools
            let tool_calls = out
                .pointer("/choices/0/message/tool_calls")
                .and_then(|v| v.as_array())
                .cloned();

            if enable_internal_math_loop {
                if let Some(calls) = tool_calls.filter(|c| !c.is_empty()) {
                    if let Some(msgs) = fwd.get_mut("messages").and_then(|m| m.as_array_mut()) {
                        // Append assistant message with tool_calls
                        if let Some(asst_msg) = out.pointer("/choices/0/message").cloned() {
                            msgs.push(asst_msg);
                        }
                        let mut executed_any = false;
                        for tc in &calls {
                            let tc_id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("call_nero");
                            let fn_name = tc.pointer("/function/name").and_then(|v| v.as_str()).unwrap_or("");
                            let raw_args = tc.pointer("/function/arguments").and_then(|v| v.as_str()).unwrap_or("{}");
                            let parsed_args: Value = serde_json::from_str(raw_args).unwrap_or(json!({}));
                            let tool_res = match execute_native_math_tool(fn_name, &parsed_args) {
                                Ok(v) => v,
                                Err(e) => json!({ "error": e }),
                            };
                            msgs.push(json!({
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "name": fn_name,
                                "content": serde_json::to_string(&tool_res).unwrap_or_default()
                            }));
                            internal_math_calls += 1;
                            executed_any = true;
                        }
                        if executed_any {
                            continue;
                        }
                    }
                }
            }

            // Cleanly split `<think>...</think>` into `reasoning_content` for Qwen3 / DeepSeek-R1
            if let Some(msg_obj) = out.pointer_mut("/choices/0/message").and_then(|v| v.as_object_mut()) {
                if let Some(raw_content) = msg_obj.get("content").and_then(|c| c.as_str()).map(String::from) {
                    let (thought, clean) = split_thinking_tags(&raw_content);
                    if let Some(th) = thought {
                        msg_obj.insert("reasoning_content".into(), json!(th));
                        msg_obj.insert("content".into(), json!(clean));
                    }
                }
            }

            if let Some(obj) = out.as_object_mut() {
                obj.insert("nero_backend".into(), json!(st.active_backend));
                obj.insert("nero_simd_enhanced_images".into(), json!(simd_enhanced_count));
                obj.insert("nero_math_oracle_used".into(), json!(oracle.triggered));
                obj.insert("nero_math_solver".into(), json!(oracle.solver_used));
                obj.insert("nero_math_tool_calls".into(), json!(internal_math_calls));
                obj.insert("nero_latency_ms".into(), json!(t_start.elapsed().as_millis() as u64));
            }
            return (StatusCode::OK, Json(out));
        }
    }

    // Phase 4: Zero-Latency Exact Neuro-Symbolic Built-In Mode (sub-millisecond, 100% accurate math & 44 standards!)
    let reply = if oracle.triggered {
        oracle.exact_answer_fa
    } else {
        format!(
            "⚡ موتور نورو-سمبولیک نِرو AI v2.0 آماده و فعال است (شتاب سخت‌افزاری: {} | دقت ریاضی ۱۲۸بیتی).\n\
             هم‌اکنون بدون نیاز به دانلود مدل هم می‌توانید مستقیم بپرسید:\n\
             • هر عبارت ریاضی و مالی (مثلاً: `(۴۵ میلیون + ۱۲.۵ میلیون) * ۱.۱۰ - ۳,۲۰۰,۰۰۰` یا `جذر ۶۲۵ بعلاوه ۲ به توان ۱۰`)\n\
             • محاسبه حقوق، بیمه ۳۰٪ و مالیات پلکانی ۱۴۰۵ (مثلاً: `حقوق ۴۰ میلیون با بیمه و مالیات چقدر میشه؟`)\n\
             • ارزش افزوده مستقیم/معکوس (مثلاً: `مبلغ ۵۵ میلیون با ارزش افزوده ۱۰ درصد است اصلش چقدره؟`)\n\
             • اجاره استاندارد ۴۴ (IFRS 16)، استهلاک استاندارد ۱۱، اندوخته قانونی ماده ۱۴۰، اقساط وام و هر کدام از ۴۴ استاندارد رسمی ایران!\n\
             • برای گفتگوی آزاد و OCR تصویر فاکتور، از پنل http://127.0.0.1:4790 مدل Qwen3-30B-A3B / DeepSeek-R1-Qwen3-8B و Qwen3-VL را دانلود کنید.",
            active_simd_backend()
        )
    };

    (
        StatusCode::OK,
        Json(json!({
            "id": format!("chatcmpl-nero-v2-{}", chrono::Utc::now().timestamp_millis()),
            "object": "chat.completion",
            "created": chrono::Utc::now().timestamp(),
            "model": req_model,
            "nero_backend": "neuro_symbolic_exact_engine",
            "nero_simd_enhanced_images": simd_enhanced_count,
            "nero_math_oracle_used": oracle.triggered,
            "nero_math_solver": oracle.solver_used,
            "nero_math_data": oracle.structured_data,
            "nero_latency_ms": t_start.elapsed().as_millis() as u64,
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": reply },
                "finish_reason": "stop"
            }]
        })),
    )
}

#[derive(Deserialize)]
struct MathEvalReq {
    expression: String,
}

async fn math_eval_handler(Json(req): Json<MathEvalReq>) -> impl IntoResponse {
    let t0 = Instant::now();
    match eval_expression(&req.expression) {
        Ok(res) => (
            StatusCode::OK,
            Json(json!({
                "ok": true,
                "result": res,
                "processing_us": t0.elapsed().as_micros() as u64
            })),
        ),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "ok": false, "error": e }))),
    }
}

#[derive(Deserialize)]
struct MathSolveReq {
    solver: String,
    #[serde(default)]
    params: Value,
}

async fn math_solve_handler(Json(req): Json<MathSolveReq>) -> impl IntoResponse {
    let t0 = Instant::now();
    match execute_native_math_tool(&req.solver, &req.params) {
        Ok(res) => (
            StatusCode::OK,
            Json(json!({
                "ok": true,
                "solver": req.solver,
                "result": res,
                "processing_us": t0.elapsed().as_micros() as u64
            })),
        ),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "ok": false, "error": e }))),
    }
}

#[derive(Deserialize)]
struct MathOracleReq {
    prompt: String,
}

async fn math_oracle_handler(Json(req): Json<MathOracleReq>) -> Json<Value> {
    let t0 = Instant::now();
    let out = run_neuro_symbolic_oracle(&req.prompt);
    Json(json!({
        "ok": true,
        "oracle": out,
        "processing_us": t0.elapsed().as_micros() as u64
    }))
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
        let cleaned = raw_b64.split("base64,").last().unwrap_or(raw_b64).trim();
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
                Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({ "error": e }))),
            },
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": format!("Base64 نامعتبر: {}", e) })),
                );
            }
        }
    }

    let fast_parsed = req.text.as_deref().and_then(fast_parse_persian_financial_text);

    let mut vision_llm_result: Option<Value> = None;
    if let Some(ref eb64) = enhanced_b64 {
        let st = state.runtime.status().await;
        if let Some(ep) = st.ocr_endpoint.as_ref() {
            let model_name = if st.active_backend == "ollama_bridge" {
                pick_best_bridge_model(&st.ollama_models, true, false)
            } else if st.active_backend == "lm_studio_bridge" {
                pick_best_bridge_model(&st.lm_studio_models, true, false)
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
                        vision_llm_result = val.pointer("/choices/0/message/content").cloned();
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
    match state.runtime.spawn_download(req.model_id) {
        Ok(()) => (StatusCode::OK, Json(json!({ "ok": true, "message": "دانلود مدل از Hugging Face در پس‌زمینه آغاز شد" }))),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({ "ok": false, "error": e }))),
    }
}

async fn downloads_status_handler(State(state): State<AppState>) -> Json<Value> {
    let map = state.runtime.downloads.lock().await;
    Json(json!(*map))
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
    Json(json!({ "ok": true, "message": "تمام موتورهای llama.cpp متوقف شدند" }))
}
