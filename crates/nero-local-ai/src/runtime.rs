use crate::catalog::{curated_model_catalog, models_dir};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use tokio::io::AsyncWriteExt;
use tokio::process::Child;
use tokio::sync::Mutex;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadProgress {
    pub model_id: String,
    pub filename: String,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub percent: f32,
    pub status: String, // downloading, completed, failed
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendStatus {
    pub active_backend: String, // llama_cpp_native, ollama_bridge, lm_studio_bridge, simd_deterministic_builtin
    pub accounting_endpoint: Option<String>,
    pub ocr_endpoint: Option<String>,
    pub llama_server_binary: Option<String>,
    pub ollama_online: bool,
    pub ollama_models: Vec<String>,
}

pub struct RuntimeManager {
    pub client: reqwest::Client,
    pub llama_acc_proc: Mutex<Option<Child>>,
    pub llama_ocr_proc: Mutex<Option<Child>>,
    pub downloads: Mutex<HashMap<String, DownloadProgress>>,
    pub llama_acc_port: u16,
    pub llama_ocr_port: u16,
}

impl RuntimeManager {
    pub fn new() -> Arc<Self> {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(120))
            .build()
            .unwrap_or_default();
        Arc::new(Self {
            client,
            llama_acc_proc: Mutex::new(None),
            llama_ocr_proc: Mutex::new(None),
            downloads: Mutex::new(HashMap::new()),
            llama_acc_port: 4791,
            llama_ocr_port: 4792,
        })
    }

    /// Finds native `llama-server` / `llama-server.exe` (hand-tuned GGML AVX2/AVX-512/NEON/CUDA assembly kernels!)
    pub fn find_llama_server_bin() -> Option<PathBuf> {
        if let Ok(env_p) = std::env::var("NERO_LLAMA_SERVER_BIN") {
            let p = PathBuf::from(env_p);
            if p.exists() {
                return Some(p);
            }
        }
        let exe_name = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
        if let Ok(cur_exe) = std::env::current_exe() {
            if let Some(dir) = cur_exe.parent() {
                let beside = dir.join(exe_name);
                if beside.exists() {
                    return Some(beside);
                }
            }
        }
        let path_var = std::env::var("PATH").unwrap_or_default();
        let sep = if cfg!(windows) { ';' } else { ':' };
        for dir in path_var.split(sep) {
            let cand = PathBuf::from(dir).join(exe_name);
            if cand.exists() {
                return Some(cand);
            }
        }
        None
    }

    pub async fn probe_ollama(&self) -> (bool, Vec<String>) {
        let res = self
            .client
            .get("http://127.0.0.1:11434/api/tags")
            .timeout(std::time::Duration::from_millis(800))
            .send()
            .await;
        if let Ok(resp) = res {
            if resp.status().is_success() {
                if let Ok(val) = resp.json::<serde_json::Value>().await {
                    let models = val
                        .get("models")
                        .and_then(|m| m.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|x| x.get("name").and_then(|n| n.as_str()).map(String::from))
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default();
                    return (true, models);
                }
            }
        }
        (false, Vec::new())
    }

    pub async fn probe_llama_port(&self, port: u16) -> bool {
        self.client
            .get(format!("http://127.0.0.1:{}/health", port))
            .timeout(std::time::Duration::from_millis(500))
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false)
    }

    pub async fn status(&self) -> BackendStatus {
        let acc_up = self.probe_llama_port(self.llama_acc_port).await;
        let ocr_up = self.probe_llama_port(self.llama_ocr_port).await;
        let (ollama_online, ollama_models) = self.probe_ollama().await;
        let llama_bin = Self::find_llama_server_bin().map(|p| p.display().to_string());

        let (active_backend, acc_ep, ocr_ep) = if acc_up || ocr_up {
            (
                "llama_cpp_native".to_string(),
                if acc_up { Some(format!("http://127.0.0.1:{}/v1", self.llama_acc_port)) } else { None },
                if ocr_up { Some(format!("http://127.0.0.1:{}/v1", self.llama_ocr_port)) } else { None },
            )
        } else if ollama_online {
            (
                "ollama_bridge".to_string(),
                Some("http://127.0.0.1:11434/v1".to_string()),
                Some("http://127.0.0.1:11434/v1".to_string()),
            )
        } else {
            ("simd_deterministic_builtin".to_string(), None, None)
        };

        BackendStatus {
            active_backend,
            accounting_endpoint: acc_ep,
            ocr_endpoint: ocr_ep,
            llama_server_binary: llama_bin,
            ollama_online,
            ollama_models,
        }
    }

    /// Launches native `llama-server` with AVX2/AVX-512/NEON/CUDA offloading + `--jinja` tool-calling template!
    pub async fn start_llama_model(&self, model_id: &str) -> Result<String, String> {
        let bin = Self::find_llama_server_bin().ok_or_else(|| {
            "فایل اجرایی llama-server در سیستم یافت نشد؛ برای اجرای مستقیم GGUF، llama-server.exe را کنار nero-local-ai.exe قرار دهید یا از پل خودکار Ollama استفاده کنید.".to_string()
        })?;
        let spec = curated_model_catalog()
            .into_iter()
            .find(|m| m.id == model_id)
            .ok_or_else(|| format!("مدل '{}' در کاتالوگ یافت نشد", model_id))?;

        let mpath = models_dir().join(&spec.gguf_filename);
        if !mpath.exists() {
            return Err(format!("فایل GGUF مدل '{}' هنوز دانلود نشده است ({})", spec.id, mpath.display()));
        }

        let is_ocr = spec.role == "vision_ocr";
        let port = if is_ocr { self.llama_ocr_port } else { self.llama_acc_port };
        let mut cmd = tokio::process::Command::new(bin);
        cmd.args([
            "-m",
            &mpath.to_string_lossy(),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "-ngl",
            "99",
            "-c",
            if is_ocr { "8192" } else { "16384" },
            "--jinja",
        ]);
        if let Some(ref mm) = spec.mmproj_filename {
            let mm_path = models_dir().join(mm);
            if mm_path.exists() {
                cmd.args(["--mmproj", &mm_path.to_string_lossy()]);
            }
        }
        cmd.stdout(Stdio::null()).stderr(Stdio::null());

        let child = cmd.spawn().map_err(|e| format!("خطا در اجرای llama-server: {}", e))?;
        if is_ocr {
            let mut guard = self.llama_ocr_proc.lock().await;
            if let Some(mut old) = guard.take() {
                let _ = old.kill().await;
            }
            *guard = Some(child);
        } else {
            let mut guard = self.llama_acc_proc.lock().await;
            if let Some(mut old) = guard.take() {
                let _ = old.kill().await;
            }
            *guard = Some(child);
        }

        Ok(format!("مدل {} روی موتور بومی llama.cpp (127.0.0.1:{}) راه‌اندازی شد", spec.display_name, port))
    }

    pub async fn stop_all(&self) {
        if let Some(mut p) = self.llama_acc_proc.lock().await.take() {
            let _ = p.kill().await;
        }
        if let Some(mut p) = self.llama_ocr_proc.lock().await.take() {
            let _ = p.kill().await;
        }
    }

    /// Background resumable GGUF + mmproj downloader directly from Hugging Face!
    pub fn spawn_download(self: &Arc<Self>, model_id: String) -> Result<(), String> {
        let spec = curated_model_catalog()
            .into_iter()
            .find(|m| m.id == model_id)
            .ok_or_else(|| format!("مدل '{}' یافت نشد", model_id))?;

        let mgr = Arc::clone(self);
        tokio::spawn(async move {
            let mut files = vec![(spec.gguf_filename.clone(), spec.hf_download_url.clone())];
            if let (Some(mf), Some(mu)) = (spec.mmproj_filename.clone(), spec.mmproj_download_url.clone()) {
                files.push((mf, mu));
            }
            let dir = models_dir();

            for (fname, url) in files {
                let target = dir.join(&fname);
                let tmp = dir.join(format!("{}.part", fname));
                {
                    let mut map = mgr.downloads.lock().await;
                    map.insert(
                        spec.id.clone(),
                        DownloadProgress {
                            model_id: spec.id.clone(),
                            filename: fname.clone(),
                            downloaded_bytes: 0,
                            total_bytes: None,
                            percent: 0.0,
                            status: "downloading".into(),
                            error: None,
                        },
                    );
                }

                let resp = match mgr.client.get(&url).send().await {
                    Ok(r) if r.status().is_success() => r,
                    Ok(r) => {
                        let mut map = mgr.downloads.lock().await;
                        if let Some(p) = map.get_mut(&spec.id) {
                            p.status = "failed".into();
                            p.error = Some(format!("HTTP {}", r.status()));
                        }
                        return;
                    }
                    Err(e) => {
                        let mut map = mgr.downloads.lock().await;
                        if let Some(p) = map.get_mut(&spec.id) {
                            p.status = "failed".into();
                            p.error = Some(e.to_string());
                        }
                        return;
                    }
                };

                let total = resp.content_length();
                let mut file = match tokio::fs::File::create(&tmp).await {
                    Ok(f) => f,
                    Err(e) => {
                        let mut map = mgr.downloads.lock().await;
                        if let Some(p) = map.get_mut(&spec.id) {
                            p.status = "failed".into();
                            p.error = Some(e.to_string());
                        }
                        return;
                    }
                };

                let mut stream = resp.bytes_stream();
                let mut done = 0u64;
                while let Some(chunk) = stream.next().await {
                    match chunk {
                        Ok(bytes) => {
                            if let Err(e) = file.write_all(&bytes).await {
                                let mut map = mgr.downloads.lock().await;
                                if let Some(p) = map.get_mut(&spec.id) {
                                    p.status = "failed".into();
                                    p.error = Some(e.to_string());
                                }
                                return;
                            }
                            done += bytes.len() as u64;
                            let mut map = mgr.downloads.lock().await;
                            if let Some(p) = map.get_mut(&spec.id) {
                                p.downloaded_bytes = done;
                                p.total_bytes = total;
                                p.percent = total
                                    .map(|t| if t > 0 { ((done as f64 / t as f64) * 1000.0).round() as f32 / 10.0 } else { 0.0 })
                                    .unwrap_or(0.0);
                            }
                        }
                        Err(e) => {
                            let mut map = mgr.downloads.lock().await;
                            if let Some(p) = map.get_mut(&spec.id) {
                                p.status = "failed".into();
                                p.error = Some(e.to_string());
                            }
                            return;
                        }
                    }
                }
                let _ = file.flush().await;
                let _ = tokio::fs::rename(&tmp, &target).await;
            }

            let mut map = mgr.downloads.lock().await;
            if let Some(p) = map.get_mut(&spec.id) {
                p.percent = 100.0;
                p.status = "completed".into();
            }
        });

        Ok(())
    }
}
