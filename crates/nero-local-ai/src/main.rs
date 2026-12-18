mod catalog;
mod hardware;
mod runtime;
mod server;

use runtime::RuntimeManager;
use std::net::SocketAddr;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--benchmark-heavy") {
        let rep = nero_worker::run_heavy_extreme_benchmark();
        if args.iter().any(|a| a == "--json") {
            println!("{}", serde_json::to_string_pretty(&rep)?);
        } else {
            let d1 = &rep["dim1_nerobench_ir_100"];
            let d2 = &rep["dim2_adversarial_iran_sms_50"];
            let d3 = &rep["dim3_stress_50k_sms_batch"];
            let d4 = &rep["dim4_stress_100k_exact_math"];
            let d5 = &rep["dim5_stress_4k_and_batch32_simd_vision"];
            let d6 = &rep["dim6_stress_10k_reconciliation_and_benford"];
            let d7 = &rep["dim7_stress_10k_hybrid_rag44"];

            println!("==================================================================");
            println!("NERO LOCAL AI v{} — HEAVY EXTREME BENCHMARK REPORT", env!("CARGO_PKG_VERSION"));
            println!("==================================================================");
            println!("CPU Threads: {} | Total Time: {} ms", rep["cpu_threads"], rep["total_benchmark_ms"]);
            println!("NeroBench-Extreme-150: {}/{} ({:.1}%)", rep["nerobench_extreme_150_passed"], rep["nerobench_extreme_150_total"], rep["accuracy_pct"].as_f64().unwrap_or(0.0));
            println!("  [1] NeroBench-IR-100         : {}/{} ({:.1}%) in {} ms", d1["passed"], d1["total"], d1["accuracy_pct"].as_f64().unwrap_or(0.0), d1["elapsed_ms"]);
            println!("  [2] Adversarial-Iran-SMS-50  : {}/{} ({:.1}%)", d2["passed"], d2["total"], d2["accuracy_pct"].as_f64().unwrap_or(0.0));
            println!("  [3] Stress 50,000 SMS Batch  : {} SMS/sec ({} ms | {} dupes | {} transfers paired)", d3["throughput_sms_per_sec"], d3["elapsed_ms"], d3["duplicates_removed"], d3["transfers_paired"]);
            println!("  [4] Stress 100K 128-bit Math : {} ops/sec ({} avg us | {}/100000 exact)", d4["ops_per_sec"], d4["avg_us_per_eval"], d4["exact_verified"]);
            println!("  [5] Stress 4K & Batch32 SIMD : {} | {} MP/s ({}x vs scalar) | Batch32: {} img/s", d5["simd_backend"], d5["mp_per_sec"], d5["speedup_vs_scalar"], d5["batch32_images_per_sec"]);
            println!("  [6] Stress 10K Reconcile+Benf: {}/5000 matched | {} rows/sec | reconciled={}", d6["exact_matches"], d6["rows_per_sec"], d6["is_reconciled"]);
            println!("  [7] Stress 10K Hybrid RAG-44 : {} queries/sec ({}/10000 top1)", d7["queries_per_sec"], d7["top1_accurate"]);
            println!("==================================================================");
        }
        if rep["all_passed"].as_bool() != Some(true) {
            std::process::exit(1);
        }
        return Ok(());
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "nero_local_ai=info,info".into()),
        )
        .init();

    let host = std::env::var("NERO_AI_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let port: u16 = std::env::var("NERO_AI_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4790);

    let hw = hardware::detect_hardware();
    let dropzone = nero_worker::dropzone_root_dir();
    tracing::info!(
        "Starting Nero Local AI v{} (Apex Titan Action Worker) on {}:{} | SIMD={} | RAM={}GB | GPU={:?} | Dropzone={}",
        env!("CARGO_PKG_VERSION"),
        host,
        port,
        hw.simd_backend,
        hw.total_ram_gb,
        hw.gpu_name,
        dropzone.display()
    );

    let runtime = RuntimeManager::new();
    let jobs = nero_worker::JobStore::new();
    let app = server::build_router(server::AppState { runtime, jobs });
    let addr: SocketAddr = format!("{}:{}", host, port).parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("Nero Local AI v5 Action Worker & OpenAI Gateway ready at http://{}", addr);
    axum::serve(listener, app).await?;
    Ok(())
}
