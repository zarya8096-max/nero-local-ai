use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    pub id: String,
    pub display_name: String,
    pub role: String, // "accounting_llm" | "vision_ocr"
    pub tier: String, // "lite" | "pro" | "ultra"
    pub quant: String,
    pub size_gb: f64,
    pub min_ram_gb: f64,
    pub supports_persian: bool,
    pub supports_tool_calling: bool,
    pub supports_vision_ocr: bool,
    pub gguf_filename: String,
    pub hf_download_url: String,
    pub mmproj_filename: Option<String>,
    pub mmproj_download_url: Option<String>,
    pub ollama_tag: String,
    pub description_fa: String,
    pub installed: bool,
}

pub fn models_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("NERO_LOCAL_AI_MODELS_DIR") {
        let p = PathBuf::from(custom);
        let _ = std::fs::create_dir_all(&p);
        return p;
    }
    let base = dirs::data_local_dir().unwrap_or_else(|| PathBuf::from("."));
    let dir = base.join("NeroLocalAI").join("models");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// Curated 2025/2026 best-in-class open-weights GGUF models for Persian Accounting, Tool Calling & Receipt/Invoice OCR!
pub fn curated_model_catalog() -> Vec<ModelSpec> {
    let dir = models_dir();
    let specs = vec![
        ModelSpec {
            id: "qwen3-4b-accounting-q4km".into(),
            display_name: "Qwen3-4B-Instruct (Lite — حسابداری سریع روی CPU)".into(),
            role: "accounting_llm".into(),
            tier: "lite".into(),
            quant: "Q4_K_M".into(),
            size_gb: 2.5,
            min_ram_gb: 6.0,
            supports_persian: true,
            supports_tool_calling: true,
            supports_vision_ocr: false,
            gguf_filename: "Qwen3-4B-Q4_K_M.gguf".into(),
            hf_download_url: "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf".into(),
            mmproj_filename: None,
            mmproj_download_url: None,
            ollama_tag: "qwen3:4b".into(),
            description_fa: "سبک‌ترین مدل با پشتیبانی عالی از فارسی، فراخوانی ابزار MCP و ریاضیات حسابداری روی لپ‌تاپ‌های معمولی (بدون GPU).".into(),
            installed: false,
        },
        ModelSpec {
            id: "qwen3-8b-accounting-q4km".into(),
            display_name: "Qwen3-8B-Instruct (Pro — پیشنهادی برای هر ۴ نسخه)".into(),
            role: "accounting_llm".into(),
            tier: "pro".into(),
            quant: "Q4_K_M".into(),
            size_gb: 5.0,
            min_ram_gb: 10.0,
            supports_persian: true,
            supports_tool_calling: true,
            supports_vision_ocr: false,
            gguf_filename: "Qwen3-8B-Q4_K_M.gguf".into(),
            hf_download_url: "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf".into(),
            mmproj_filename: None,
            mmproj_download_url: None,
            ollama_tag: "qwen3:8b".into(),
            description_fa: "بهترین تعادل سرعت و هوشمندی: تسلط عالی بر فارسی، تراز دوطرفه، مالیات و بیمه ایران و Tool Calling دقیق برای نِرو شخصی تا شرکتی.".into(),
            installed: false,
        },
        ModelSpec {
            id: "qwen3-14b-accounting-q4km".into(),
            display_name: "Qwen3-14B-Instruct (Ultra CFO — تحلیل شرکتی و ۴۴ استاندارد)".into(),
            role: "accounting_llm".into(),
            tier: "ultra".into(),
            quant: "Q4_K_M".into(),
            size_gb: 9.0,
            min_ram_gb: 16.0,
            supports_persian: true,
            supports_tool_calling: true,
            supports_vision_ocr: false,
            gguf_filename: "Qwen3-14B-Q4_K_M.gguf".into(),
            hf_download_url: "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf".into(),
            mmproj_filename: None,
            mmproj_download_url: None,
            ollama_tag: "qwen3:14b".into(),
            description_fa: "مدل ارشد CFO محلی با دقت فوق‌العاده در تحلیل صورت‌های مالی، استاندارد ۴۳/۴۴، اسناد پیچیده دوطرفه و چندمرحله‌ای MCP.".into(),
            installed: false,
        },
        ModelSpec {
            id: "gemma3-12b-accounting-q4km".into(),
            display_name: "Gemma-3-12B-IT (چندوجهی فارسی قدرتمند — Google)".into(),
            role: "accounting_llm".into(),
            tier: "ultra".into(),
            quant: "Q4_K_M".into(),
            size_gb: 7.3,
            min_ram_gb: 14.0,
            supports_persian: true,
            supports_tool_calling: true,
            supports_vision_ocr: true,
            gguf_filename: "gemma-3-12b-it-Q4_K_M.gguf".into(),
            hf_download_url: "https://huggingface.co/bartowski/google_gemma-3-12b-it-GGUF/resolve/main/google_gemma-3-12b-it-Q4_K_M.gguf".into(),
            mmproj_filename: Some("mmproj-google_gemma-3-12b-it-f16.gguf".into()),
            mmproj_download_url: Some("https://huggingface.co/bartowski/google_gemma-3-12b-it-GGUF/resolve/main/mmproj-google_gemma-3-12b-it-f16.gguf".into()),
            ollama_tag: "gemma3:12b".into(),
            description_fa: "نگارش فارسی بی‌نقص و درک بومی بالا + قابلیت خواندن تصویر و متن به‌صورت یکپارچه.".into(),
            installed: false,
        },
        ModelSpec {
            id: "qwen25-vl-3b-ocr-q4km".into(),
            display_name: "Qwen2.5-VL-3B-Instruct (OCR سریع رسید و پیامک فارسی)".into(),
            role: "vision_ocr".into(),
            tier: "lite".into(),
            quant: "Q4_K_M".into(),
            size_gb: 2.4,
            min_ram_gb: 6.0,
            supports_persian: true,
            supports_tool_calling: false,
            supports_vision_ocr: true,
            gguf_filename: "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf".into(),
            hf_download_url: "https://huggingface.co/bartowski/Qwen_Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/Qwen_Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf".into(),
            mmproj_filename: Some("mmproj-Qwen_Qwen2.5-VL-3B-Instruct-f16.gguf".into()),
            mmproj_download_url: Some("https://huggingface.co/bartowski/Qwen_Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/mmproj-Qwen_Qwen2.5-VL-3B-Instruct-f16.gguf".into()),
            ollama_tag: "qwen2.5vl:3b".into(),
            description_fa: "مدل سبک بینایی-متن برای استخراج سریع عکس فیش کارتخوان، اسکرین‌شات پیامک بانکی و رسیدهای روزمره روی CPU.".into(),
            installed: false,
        },
        ModelSpec {
            id: "qwen25-vl-7b-ocr-q4km".into(),
            display_name: "Qwen2.5-VL-7B-Instruct (بهترین OCR محلی فاکتور و رسید فارسی)".into(),
            role: "vision_ocr".into(),
            tier: "pro".into(),
            quant: "Q4_K_M".into(),
            size_gb: 5.5,
            min_ram_gb: 10.0,
            supports_persian: true,
            supports_tool_calling: false,
            supports_vision_ocr: true,
            gguf_filename: "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf".into(),
            hf_download_url: "https://huggingface.co/bartowski/Qwen_Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/Qwen_Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf".into(),
            mmproj_filename: Some("mmproj-Qwen_Qwen2.5-VL-7B-Instruct-f16.gguf".into()),
            mmproj_download_url: Some("https://huggingface.co/bartowski/Qwen_Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/mmproj-Qwen_Qwen2.5-VL-7B-Instruct-f16.gguf".into()),
            ollama_tag: "qwen2.5vl:7b".into(),
            description_fa: "برترین مدل متن‌باز محلی برای خواندن دقیق فاکتورهای رسمی جدولی، رسیدهای چروک‌شده حرارتی، چک صیادی و پیامک‌های فارسی/عربی (RTL).".into(),
            installed: false,
        },
    ];

    specs
        .into_iter()
        .map(|mut s| {
            let main_ok = dir.join(&s.gguf_filename).exists();
            let proj_ok = s
                .mmproj_filename
                .as_ref()
                .map(|m| dir.join(m).exists())
                .unwrap_or(true);
            s.installed = main_ok && proj_ok;
            s
        })
        .collect()
}
