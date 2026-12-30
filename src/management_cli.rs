//! Local operator and explicit remote-client management commands; never starts ASR.
use anyhow::{Context, Result, ensure};
use clap::{Args, Subcommand};
use ears::management::{
    self, AuthMode, Request,
    auth::{PairingTicket, Store},
    client::Client,
};
use std::{
    io::Read,
    path::{Path, PathBuf},
};

#[derive(Args)]
pub struct ManagementArgs {
    /// Local management state, independent of inference state and models.
    #[arg(long, global = true)]
    data_dir: Option<PathBuf>,
    #[command(subcommand)]
    command: ManagementCommand,
}
#[derive(Subcommand)]
enum ManagementCommand {
    /// Foreground engine-free listener. Normally enabled alongside `ears server run` in config.toml.
    Run {
        #[arg(long)]
        listen: Option<String>,
        #[arg(long)]
        public_url: Option<String>,
        /// Open deliberately grants management access to every reachable client.
        #[arg(long, value_enum)]
        auth: Option<AuthMode>,
    },
    /// Mint one five-minute enrollment ticket locally; no anonymous remote mint endpoint exists.
    Pair {
        /// Explicitly allow this client to manage recognizers.
        #[arg(long)]
        manage_models: bool,
        /// Secret ticket file; parent must be private. Default is a new private file in management state.
        #[arg(long, conflicts_with = "json")]
        out: Option<PathBuf>,
        /// Emit the secret ticket as JSON on stdout for explicit piping/import.
        #[arg(long)]
        json: bool,
    },
    /// List paired devices and their grants/revocation state (local operator).
    Clients,
    /// Revoke one paired client without changing other clients' credentials.
    Revoke { device_id: String },
    /// Import one operator-created ticket and save an owner-only client credential file.
    Connect {
        /// Private JSON ticket file, or - for stdin.
        #[arg(long)]
        ticket: String,
        #[arg(long)]
        name: String,
        #[arg(long)]
        identity: Option<PathBuf>,
    },
    /// Deliberately use a server configured for open management; never falls back from failed pairing.
    Open {
        #[arg(long)]
        url: String,
        /// Optional out-of-band DER certificate for a private self-signed server.
        #[arg(long)]
        certificate: Option<PathBuf>,
        #[arg(long)]
        identity: Option<PathBuf>,
    },
    /// Read the selected management server's actual status.
    Status {
        #[arg(long)]
        identity: Option<PathBuf>,
    },
    /// Read loaded recognizers. Full model discovery/reload remains a separate feature.
    Catalog {
        #[arg(long)]
        identity: Option<PathBuf>,
    },
}

fn identity_path(path: Option<PathBuf>) -> PathBuf {
    path.unwrap_or_else(|| ears::paths::config_dir().join("ears/management-clients/default.json"))
}
fn before_connect(path: &Path) -> Result<()> {
    ensure!(
        std::fs::symlink_metadata(path)
            .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound),
        "identity path already exists or is unavailable; choose a fresh identity file"
    );
    Ok(())
}
fn print_json(value: impl serde::Serialize) -> Result<()> {
    println!("{}", serde_json::to_string(&value)?);
    Ok(())
}
fn read_ticket(path: &str) -> Result<PairingTicket> {
    let mut bytes = Vec::new();
    if path == "-" {
        std::io::stdin()
            .take(management::MAX_BODY as u64 + 1)
            .read_to_end(&mut bytes)?;
    } else {
        // The token is a secret. Use the same owner-only policy as credentials.
        bytes = management::read_private(Path::new(path))?;
    }
    ensure!(
        bytes.len() <= management::MAX_BODY,
        "pairing ticket too large"
    );
    serde_json::from_slice(&bytes).context("invalid pairing ticket")
}

pub async fn run(args: ManagementArgs) -> Result<()> {
    let dir = args.data_dir.unwrap_or_else(management::state_dir);
    match args.command {
        ManagementCommand::Run {
            listen,
            public_url,
            auth,
        } => {
            let mut config = ears::config::AppConfig::load()?
                .server
                .management
                .from_env()?;
            config.enabled = true; // Explicit foreground command, never inferred at app startup.
            if let Some(value) = listen {
                config.listen = value;
            }
            if let Some(value) = public_url {
                config.public_url = Some(value);
            }
            if let Some(value) = auth {
                config.auth = value;
            }
            let mut server = management::start(&config, &dir)
                .await?
                .context("management disabled")?;
            eprintln!("Management-only mode: no microphone or recognition models started");
            tokio::select! {
                result = tokio::signal::ctrl_c() => result?,
                result = server.stopped() => result?,
            }
            Ok(())
        }
        ManagementCommand::Pair {
            manage_models,
            out,
            json,
        } => {
            let ticket = management::pairing_ticket(&dir, manage_models)?;
            if json {
                return print_json(ticket);
            }
            let path = out.unwrap_or_else(|| {
                dir.join("tickets")
                    .join(format!("{}.json", uuid::Uuid::new_v4()))
            });
            management::write_private(&path, &serde_json::to_vec(&ticket)?)?;
            print_json(
                serde_json::json!({"ticket_file":path,"expires_at":ticket.expires_at,"manage_models":manage_models}),
            )
        }
        ManagementCommand::Clients => print_json(Store::open(&dir)?.devices()?),
        ManagementCommand::Revoke { device_id } => {
            Store::open(&dir)?.revoke(&device_id)?;
            print_json(serde_json::json!({"revoked":device_id}))
        }
        ManagementCommand::Connect {
            ticket,
            name,
            identity,
        } => {
            let path = identity_path(identity);
            before_connect(&path)?;
            let client = Client::pair(&read_ticket(&ticket)?, &name).await?;
            client.save(&path)?;
            print_json(
                serde_json::json!({"identity_file":path,"server_id":client.server_id,"device_id":client.device_id()}),
            )
        }
        ManagementCommand::Open {
            url,
            certificate,
            identity,
        } => {
            let path = identity_path(identity);
            before_connect(&path)?;
            let der = certificate
                .map(|path| -> Result<Vec<u8>> {
                    ensure!(
                        std::fs::metadata(&path)?.len() <= 16 * 1024,
                        "certificate too large"
                    );
                    Ok(std::fs::read(path)?)
                })
                .transpose()?;
            let client = Client::open(&url, der.as_deref()).await?;
            client.save(&path)?;
            print_json(
                serde_json::json!({"identity_file":path,"server_id":client.server_id,"auth":"open"}),
            )
        }
        ManagementCommand::Status { identity } => print_json(
            Client::load(&identity_path(identity))?
                .call(&Request::Status {})
                .await?,
        ),
        ManagementCommand::Catalog { identity } => print_json(
            Client::load(&identity_path(identity))?
                .call(&Request::Catalog {})
                .await?,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    #[derive(Parser)]
    struct TestCli {
        #[command(flatten)]
        args: ManagementArgs,
    }
    #[test]
    fn open_is_explicit_and_runtime_mode_is_validated() {
        assert!(TestCli::try_parse_from(["management", "run", "--auth", "open"]).is_ok());
        assert!(TestCli::try_parse_from(["management", "run", "--auth", "paired"]).is_ok());
        assert!(TestCli::try_parse_from(["management", "run", "--auth", "automatic"]).is_err());
        assert!(
            TestCli::try_parse_from(["management", "pair", "--manage-models", "--json"]).is_ok()
        );
        assert!(
            TestCli::try_parse_from(["management", "pair", "--json", "--out", "secret.json"])
                .is_err()
        );
    }
}
