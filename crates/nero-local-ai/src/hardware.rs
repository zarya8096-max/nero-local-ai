use nero_simd_ocr::active_simd_backend;
use serde::{Deserialize, Serialize};
use std::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub os: String,
    pub arch: String,
    pub cpu_cores: usize,
    pub simd_backend: String,
    pub total_ram_gb: f64,
    pub gpu_name: Option<String>,
    pub gpu_vram_gb: Option<f64>,
    pub recommended_tier: String, // lite, pro, ultra, apex
    pub recommended_accounting_model_id: String,
    pub recommended_ocr_model_id: String,
    pub recommended_draft_model_id: String,
    pub recommendation_fa: String,
}

fn detect_total_ram_gb() -> f64 {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<f64>() {
                            return ((kb / 1024.0 / 1024.0) * 10.0).round() / 10.0;
                        }
                    }
                }
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(out) = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
            ])
            .output()
        {
            if let Ok(s) = String::from_utf8(out.stdout) {
                if let Ok(bytes) = s.trim().parse::<f64>() {
                    return ((bytes / (1024.0 * 1024.0 * 1024.0)) * 10.0).round() / 10.0;
                }
            }
        }
    }
    8.0
}

fn detect_nvidia_gpu() -> (Option<String>, Option<f64>) {
    if let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        .output()
    {
        if out.status.success() {
            if let Ok(txt) = String::from_utf8(out.stdout) {
                if let Some(first) = txt.lines().next() {
                    let parts: Vec<&str> = first.split(',').map(|s| s.trim()).collect();
                    if parts.len() >= 2 {
                        let name = parts[0].to_string();
                        let vram_gb = parts[1]
                            .parse::<f64>()
                            .ok()
                            .map(|mb| ((mb / 1024.0) * 10.0).round() / 10.0);
                        return (Some(name), vram_gb);
                    }
                }
            }
        }
    }
    (None, None)
}

pub fn detect_hardware() -> HardwareProfile {
    let cpu_cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let total_ram_gb = detect_total_ram_gb();
    let (gpu_name, gpu_vram_gb) = detect_nvidia_gpu();
    let vram = gpu_vram_gb.unwrap_or(0.0);

    let (tier, acc_id, ocr_id, draft_id, rec_fa) = if vram >= 24.0 || total_ram_gb >= 36.0 {
        (
            "apex",
            "qwen3-30b-a3b-thinking-q4km",
            "qwen3-vl-32b-ocr-q4km",
            "qwen3-1.7b-draft-q8",
            "سخت‌افزار رده‌بالای Apex شناسایی شد: ترکیب سلطنتی Qwen3-30B-A3B-Thinking (یا DeepSeek-R1-32B) + Qwen3-VL-32B + Draft شتاب‌دهنده Qwen3-1.7B توصیه می‌شود.",
        )
    } else if vram >= 18.0 || total_ram_gb >= 24.0 {
        (
            "ultra",
            "qwen3-30b-a3b-thinking-q4km",
            "qwen3-vl-8b-ocr-q4km",
            "qwen3-1.7b-draft-q8",
            "سخت‌افزار رده Ultra شناسایی شد: شاهکار MoE یعنی Qwen3-30B-A3B-Thinking (هوش ۳۰B با سرعت ۳B فعال!) + Qwen3-VL-8B + شتاب‌دهنده Speculative توصیه می‌شود.",
        )
    } else if vram >= 7.0 || total_ram_gb >= 10.0 {
        (
            "pro",
            "deepseek-r1-0528-qwen3-8b-q4km",
            "qwen3-vl-8b-ocr-q4km",
            "qwen3-0.6b-draft-q8",
            "سخت‌افزار حرفه‌ای شناسایی شد: غول استدلال ریاضی DeepSeek-R1-0528-Qwen3-8B (یا Qwen2.5-Math-7B) + Qwen3-VL-8B همراه با اوراکل ۱۲۸بیتی و ناظر System-2 بهترین انتخاب است.",
        )
    } else {
        (
            "lite",
            "qwen3-4b-accounting-q4km",
            "qwen3-vl-4b-ocr-q4km",
            "qwen3-0.6b-draft-q8",
            "حالت فوق‌سریع CPU (AVX2/NEON): ترکیب سبک Qwen3-4B + Qwen3-VL-4B + موتور نورو-سمبولیک ۱۲۸بیتی نِرو و حذف سایه SIMD برای رم ۸ گیگابایت ایده‌آل است.",
        )
    };

    HardwareProfile {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_cores,
        simd_backend: active_simd_backend().to_string(),
        total_ram_gb,
        gpu_name,
        gpu_vram_gb,
        recommended_tier: tier.to_string(),
        recommended_accounting_model_id: acc_id.to_string(),
        recommended_ocr_model_id: ocr_id.to_string(),
        recommended_draft_model_id: draft_id.to_string(),
        recommendation_fa: rec_fa.to_string(),
    }
}
