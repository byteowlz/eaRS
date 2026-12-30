# Server management pairing

Management uses a separate opt-in HTTPS listener. It does not change inference
WebSocket access, load models, open a microphone or grant shell execution.

This first delivery implements pairing/authentication, revocation and truthful
status/loaded-engine discovery. Model replacement/reload and native Settings
pairing controls are not implemented yet; the API reports that explicitly.

## Configure

In the normal eaRS `config.toml`:

```toml
[server.management]
enabled = true
auth = "paired"
listen = "127.0.0.1:8766"
# public_url = "https://speech.example.com:8766"
```

`ears server run` and `ears-server` start this alongside inference when enabled.
For setup/testing without ASR, use the foreground command:

```sh
ears server management run --listen 127.0.0.1:8766 --auth paired
```

A wildcard listener requires an explicit reachable HTTPS `public_url`. Opening
ports/firewall access remains an operator decision. No startup integration,
service installation, supervisor or remote deployment is implied.

Precedence for management options: explicit foreground CLI arguments, environment,
then `[server.management]` values/defaults. Environment overrides:
`EARS_MANAGEMENT_ENABLED`, `EARS_MANAGEMENT_AUTH`, `EARS_MANAGEMENT_LISTEN`,
`EARS_MANAGEMENT_PUBLIC_URL`. An unknown auth mode fails closed. Restart to apply
configuration changes; mode changes do not discard pairings or revocations.

Local state defaults to `$XDG_STATE_HOME/ears/management`, otherwise
`~/.local/state/ears/management`. Use `EARS_MANAGEMENT_STATE_DIR` or the operator
CLI's explicit `--data-dir` to select another directory. Share the same state path
between the daemon and its operator commands. Only one listener may own it.

## Pair once

On the server, as the OS user owning management state:

```sh
ears server management pair --manage-models
```

This writes a private five-minute, single-use JSON ticket and prints its path.
Transfer that file through a trusted channel, then on the client:

```sh
ears server management connect --ticket /private/path/ticket.json --name desktop
ears server management status
ears server management catalog
```

The ticket is secret. `pair --json` explicitly emits it for piping/import;
`--out` writes a new private file. Never put it in a URL or ordinary logs.
The public network endpoint can consume a valid ticket, never mint one.
Without `--manage-models`, enrollment confers no management authority.

The headless client defaults to a new owner-only file at
`~/.config/ears/management-clients/default.json` (respecting XDG and existing config
path rules). `--identity PATH` selects another connection. Existing identities
are never overwritten. These files contain a private signing key: do not commit
or share them. Native secure-store integration is a separate UI task; this CLI
file is not claimed to be Keychain-backed.

```sh
ears server management clients
ears server management revoke DEVICE_ID
```

Each client has a separate Ed25519 key. Revoking it does not rotate other clients'
credentials. Requests bind the exact payload, timestamp, unique nonce, service
signing domain and server identity. Replay reservations and revocation survive
restart. Ticket hashes, not ticket secrets, are persisted server-side.

The server persists its TLS key and renews its certificate with that same key.
First contact uses the certificate in the operator's ticket; the paired client
then remembers the server key for certificate renewal. Hostname, certificate
validity and handshake verification remain enforced. Missing identity files with
existing pairings fail closed; restore state rather than silently re-pairing.
Clients reject redirects and never automatically retry uncertain POSTs.

## Explicit open deployment

Use `auth = "open"` for a deployment where every reachable client is intentionally
trusted with management access. A startup warning makes this visible. It is not
inferred from a private IP, VPN or `localhost`, and it is not per-user access
control. Individual revocation cannot restrict someone using an open connection.
Signed clients continue to authenticate normally and never silently downgrade.

```sh
ears server management open --url https://speech.example.com:8766
```

Open removes pairing, not TLS verification. For a self-signed server, supply its
public DER certificate out of band with `--certificate PATH`; otherwise ordinary
system certificate trust must succeed. Switching back to paired mode immediately
rejects open connections after restart, retaining all existing devices/grants.

## Protocol and limits

- `GET /health`: protocol, public server identity and configured auth mode.
- `POST /v1/management/pair`: bounded enrollment proof plus operator ticket.
- `POST /v1/management/rpc`: signed, granted-client request.
- `POST /v1/management/open`: unsigned request, accepted only in open mode.
- Operations: `status`, `catalog`; unknown operations are rejected, not simulated.
- Maximum request/response size 32 KiB; signed payload 16 KiB; request deadline
  10 seconds; at most 64 connections admitted before TLS, 10-second TLS/header
  deadlines, bounded request/SQLite work and replay/ticket/device counts.

Credential directories/files require owner-only Unix permissions. Symlinked,
linked or broadly readable credential files are rejected, not chmod-repaired.
The private-key storage adapter currently fails closed on non-Unix platforms;
Windows ACL/native secure-store qualification is pending.

Run `just management-test` for synthetic local HTTPS, persistence, pairing,
replay, revocation, permission, certificate and paired/open tests. Tests do not
use installed servers, real credentials, models, audio or remote deployments.
