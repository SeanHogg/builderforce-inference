//! Binding the listen socket.

use std::net::SocketAddr;

use anyhow::Context;

/// Bind `start_port`, then walk upward if it is taken (Ollama on 11434).
pub async fn bind_next_free(
    host: &str,
    start_port: u16,
) -> anyhow::Result<(tokio::net::TcpListener, SocketAddr)> {
    if start_port == 0 {
        let listener = tokio::net::TcpListener::bind(format!("{host}:0"))
            .await
            .with_context(|| format!("bind {host}:0"))?;
        let addr = listener.local_addr()?;
        return Ok((listener, addr));
    }
    let mut port = start_port;
    // Assigned on every failed bind before the loop can break, so it needs no initial value.
    let mut last_err: Option<anyhow::Error>;
    loop {
        match tokio::net::TcpListener::bind(format!("{host}:{port}")).await {
            Ok(listener) => {
                let addr = listener.local_addr()?;
                return Ok((listener, addr));
            }
            Err(e) => {
                last_err = Some(e.into());
                if port == u16::MAX {
                    break;
                }
                port = port.saturating_add(1);
                if port == start_port {
                    break;
                }
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("no free port after {start_port}"))
        .context(format!("no free port at or above {host}:{start_port}")))
}
