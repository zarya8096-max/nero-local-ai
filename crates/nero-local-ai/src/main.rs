mod catalog;
mod hardware;
mod runtime;
mod server;

use runtime::RuntimeManager;
use std::net::SocketAddr;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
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
    tracing::info!(
        "Starting Nero Local AI v{} on {}:{} | SIMD={} | RAM={}GB | GPU={:?}",
        env!("CARGO_PKG_VERSION"),
        host,
        port,
        hw.simd_backend,
        hw.total_ram_gb,
        hw.gpu_name
    );

    let runtime = RuntimeManager::new();
    let app = server::build_router(server::AppState { runtime });
    let addr: SocketAddr = format!("{}:{}", host, port).parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("Nero Local AI Control Panel & OpenAI Gateway ready at http://{}", addr);
    axum::serve(listener, app).await?;
    Ok(())
}
