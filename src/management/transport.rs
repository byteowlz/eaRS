//! Separate HTTPS listener. No inference credential is management authority.
use super::{
    AuthMode, BackendStatus, MAX_BODY, ManagementConfig, PROTOCOL, Request,
    auth::{PairingTicket, Store},
    now,
    tls::Identity,
};
use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{Arc, RwLock},
};
use tokio::sync::Semaphore;
use xlatch_wire_auth::{Enrollment, SignedRequest};

type ApiError = (StatusCode, Json<Value>);
type ApiResult = std::result::Result<Json<Value>, ApiError>;
fn error(code: StatusCode, message: &str) -> ApiError {
    (code, Json(json!({"error":message})))
}

#[derive(Clone)]
struct AppState {
    dir: PathBuf,
    server_id: String,
    key_pin: String,
    auth: AuthMode,
    backend: Arc<RwLock<BackendStatus>>,
    permits: Arc<Semaphore>,
    requests: Arc<Semaphore>,
}

pub struct ManagementServer {
    pub address: SocketAddr,
    pub origin: String,
    handle: axum_server::Handle<SocketAddr>,
    task: tokio::task::JoinHandle<std::io::Result<()>>,
    backend: Arc<RwLock<BackendStatus>>,
    _lock: std::fs::File,
}
impl ManagementServer {
    pub fn update_backend(&self, status: BackendStatus) -> Result<()> {
        *self
            .backend
            .write()
            .map_err(|_| anyhow::anyhow!("management backend lock poisoned"))? = status;
        Ok(())
    }
    pub async fn stopped(&mut self) -> Result<()> {
        (&mut self.task)
            .await
            .context("management listener task failed")??;
        anyhow::bail!("management listener stopped unexpectedly")
    }
}
impl Drop for ManagementServer {
    fn drop(&mut self) {
        self.handle.shutdown();
        self.task.abort();
    }
}

/// Binding is opt-in in both paired and open modes. Returns before serving any models.
pub async fn start(config: &ManagementConfig, dir: &Path) -> Result<Option<ManagementServer>> {
    if !config.enabled {
        return Ok(None);
    }
    let lock = super::storage::service_lock(dir)
        .context("management state already serving or not private")?;
    let listener = std::net::TcpListener::bind(&config.listen)?;
    listener.set_nonblocking(true)?;
    let address = listener.local_addr()?;
    let origin = config.origin(address)?;
    let store = Store::open(dir)?;
    ensure!(
        dir.join("tls-identity.json").exists() || store.devices()?.is_empty(),
        "management TLS identity missing; restore it before serving paired clients"
    );
    let server_id = store.server_id()?;
    drop(store);
    let identity = Identity::prepare(dir, &origin).await?;
    let backend = Arc::new(RwLock::new(BackendStatus::default()));
    let state = AppState {
        dir: dir.to_owned(),
        server_id,
        key_pin: identity.key_pin,
        auth: config.auth,
        backend: backend.clone(),
        permits: Arc::new(Semaphore::new(8)),
        requests: Arc::new(Semaphore::new(32)),
    };
    let router = Router::new()
        .route("/health", get(health))
        .route("/v1/management/pair", post(pair))
        .route("/v1/management/rpc", post(rpc))
        .route("/v1/management/open", post(open_rpc))
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            bounded_request,
        ))
        .with_state(state);
    let handle = axum_server::Handle::new();
    let acceptor = axum_server::tls_rustls::RustlsAcceptor::new(identity.config)
        .handshake_timeout(std::time::Duration::from_secs(10))
        .acceptor(super::accept::ConnectionLimit(Arc::new(Semaphore::new(64))));
    let mut server = axum_server::from_tcp(listener)?
        .acceptor(acceptor)
        .handle(handle.clone());
    server
        .http_builder()
        .http1()
        .timer(hyper_util::rt::TokioTimer::new())
        .header_read_timeout(std::time::Duration::from_secs(10));
    server.http_builder().http2().max_concurrent_streams(32);
    let task = tokio::spawn(server.serve(router.into_make_service()));
    if config.auth == AuthMode::Open {
        eprintln!(
            "WARNING: eaRS management is OPEN: anyone who can reach {address} has management access"
        );
    }
    eprintln!(
        "eaRS management HTTPS listening on {address} ({:?})",
        config.auth
    );
    Ok(Some(ManagementServer {
        address,
        origin,
        handle,
        task,
        backend,
        _lock: lock,
    }))
}

/// Operator-only file/CLI seam; never exposed as an anonymous HTTP endpoint.
pub fn pairing_ticket(dir: &Path, manage_models: bool) -> Result<PairingTicket> {
    let (origin, certificate) = Identity::pairing_info(dir)?;
    Store::open(dir)?.create_ticket(&origin, &certificate, manage_models, now())
}

async fn bounded_request(
    State(state): State<AppState>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let Ok(_permit) = state.requests.try_acquire_owned() else {
        return error(StatusCode::SERVICE_UNAVAILABLE, "management busy").into_response();
    };
    match tokio::time::timeout(std::time::Duration::from_secs(10), next.run(request)).await {
        Ok(response) => response,
        Err(_) => {
            error(StatusCode::REQUEST_TIMEOUT, "management request timed out").into_response()
        }
    }
}

async fn health(State(state): State<AppState>) -> Json<Value> {
    Json(json!({"protocol": PROTOCOL, "server_id": state.server_id, "auth": state.auth}))
}

async fn pair(State(state): State<AppState>, Json(enrollment): Json<Enrollment>) -> ApiResult {
    let permit = state
        .permits
        .clone()
        .try_acquire_owned()
        .map_err(|_| error(StatusCode::SERVICE_UNAVAILABLE, "management busy"))?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut store = Store::open(&state.dir).map_err(|_| error(StatusCode::SERVICE_UNAVAILABLE, "management storage unavailable"))?;
        let device = store.enroll(&enrollment, now()).map_err(|_| error(StatusCode::UNAUTHORIZED, "pairing failed; generate a new ticket"))?;
        Ok(Json(json!({"protocol": PROTOCOL, "server_id": state.server_id, "key_pin": state.key_pin, "device": device})))
    }).await.map_err(|_| error(StatusCode::INTERNAL_SERVER_ERROR, "pairing failed"))?
}

fn dispatch(state: &AppState, mut request: Value) -> ApiResult {
    if let Some(server_id) = request
        .as_object_mut()
        .and_then(|op| op.remove("server_id"))
        && server_id != state.server_id
    {
        return Err(error(
            StatusCode::CONFLICT,
            "management server identity changed",
        ));
    }
    let typed: Request = serde_json::from_value(request)
        .map_err(|_| error(StatusCode::BAD_REQUEST, "unsupported management operation"))?;
    let backend = state.backend.read().map_err(|_| {
        error(
            StatusCode::SERVICE_UNAVAILABLE,
            "management backend unavailable",
        )
    })?;
    Ok(Json(
        json!({"protocol": PROTOCOL, "server_id": state.server_id, "result": backend.dispatch(typed)}),
    ))
}

async fn rpc(State(state): State<AppState>, Json(request): Json<SignedRequest>) -> ApiResult {
    let permit = state
        .permits
        .clone()
        .try_acquire_owned()
        .map_err(|_| error(StatusCode::SERVICE_UNAVAILABLE, "management busy"))?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut store = Store::open(&state.dir).map_err(|_| {
            error(
                StatusCode::SERVICE_UNAVAILABLE,
                "management storage unavailable",
            )
        })?;
        let payload = store
            .authenticate(&request, now())
            .map_err(|_| error(StatusCode::UNAUTHORIZED, "management authentication failed"))?;
        dispatch(&state, payload)
    })
    .await
    .map_err(|_| {
        error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "management request failed",
        )
    })?
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenRequest {
    server_id: String,
    request: Value,
}

async fn open_rpc(State(state): State<AppState>, Json(request): Json<OpenRequest>) -> ApiResult {
    if state.auth != AuthMode::Open {
        return Err(error(
            StatusCode::FORBIDDEN,
            "unsigned management is disabled",
        ));
    }
    if state.server_id != request.server_id {
        return Err(error(
            StatusCode::CONFLICT,
            "management server identity changed",
        ));
    }
    let _permit = state
        .permits
        .clone()
        .try_acquire_owned()
        .map_err(|_| error(StatusCode::SERVICE_UNAVAILABLE, "management busy"))?;
    dispatch(&state, request.request)
}

/// No disabled-service spin loop; the main server can monitor this alongside accept().
pub async fn wait(server: &mut Option<ManagementServer>) -> Result<()> {
    if let Some(server) = server {
        server.stopped().await
    } else {
        std::future::pending().await
    }
}

#[cfg(test)]
#[path = "transport_tests.rs"]
mod tests;
