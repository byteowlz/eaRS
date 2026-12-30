//! Pinned HTTPS adapted from xlatch's client TLS verifier (013c1bb).
//! A pinned leaf/key is an anchor, not permission to skip hostname or validity.
use super::{storage, validate_origin};
use anyhow::{Context, Result, ensure};
use axum_server::tls_rustls::RustlsConfig;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use rustls::{
    DigitallySignedStruct, RootCertStore, SignatureScheme,
    client::{
        WebPkiServerVerifier,
        danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
    },
    pki_types::{CertificateDer, ServerName, UnixTime},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use std::{path::Path, sync::Arc, time::Duration};
use x509_parser::prelude::FromDer as _;

pub(crate) fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[derive(Serialize, Deserialize)]
struct StoredIdentity {
    origin: String,
    key_pem: String,
    certificate_der: String,
}

pub(crate) struct Identity {
    pub key_pin: String,
    pub config: RustlsConfig,
}
impl Identity {
    pub async fn prepare(dir: &Path, origin: &str) -> Result<Self> {
        storage::private_dir(dir)?;
        let host = validate_origin(origin)?
            .host_str()
            .context("missing management host")?
            .trim_start_matches('[')
            .trim_end_matches(']')
            .to_owned();
        let path = dir.join("tls-identity.json");
        let mut stored = if path.exists() {
            serde_json::from_slice::<StoredIdentity>(&storage::read_private_file(
                &path,
                64 * 1024,
            )?)?
        } else {
            let key = rcgen::KeyPair::generate()?;
            StoredIdentity {
                origin: String::new(),
                key_pem: key.serialize_pem(),
                certificate_der: String::new(),
            }
        };
        let key = rcgen::KeyPair::from_pem(&stored.key_pem)?;
        let renew = stored.origin != origin
            || STANDARD
                .decode(&stored.certificate_der)
                .ok()
                .is_none_or(|der| {
                    x509_parser::certificate::X509Certificate::from_der(&der).map_or(
                        true,
                        |(_, cert)| {
                            cert.validity().not_after.timestamp() < super::now() + 30 * 86400
                                || cert.public_key().subject_public_key.data.as_ref()
                                    != key.public_key_raw()
                        },
                    )
                });
        if renew {
            let mut parameters = rcgen::CertificateParams::new(vec![host])?;
            parameters.not_before = time::OffsetDateTime::now_utc() - time::Duration::days(1);
            parameters.not_after = time::OffsetDateTime::now_utc() + time::Duration::days(90);
            let cert = parameters.self_signed(&key)?;
            stored.origin = origin.to_owned();
            stored.certificate_der = STANDARD.encode(cert.der());
            let pending = dir.join(format!("identity-{}.pending", uuid::Uuid::new_v4()));
            storage::create_private_file(&pending, &serde_json::to_vec(&stored)?)?;
            if let Err(error) = std::fs::rename(&pending, &path) {
                let _ = std::fs::remove_file(pending);
                return Err(error.into());
            }
        }
        let der = STANDARD.decode(&stored.certificate_der)?;
        let cert = rustls::pki_types::CertificateDer::from(der);
        let key_der = rustls::pki_types::PrivateKeyDer::try_from(key.serialize_der())
            .map_err(anyhow::Error::msg)?;
        let config = rustls::ServerConfig::builder_with_provider(Arc::new(
            rustls::crypto::ring::default_provider(),
        ))
        .with_safe_default_protocol_versions()?
        .with_no_client_auth()
        .with_single_cert(vec![cert], key_der)?;
        Ok(Self {
            key_pin: digest(key.public_key_raw()),
            config: RustlsConfig::from_config(Arc::new(config)),
        })
    }

    pub fn pairing_info(dir: &Path) -> Result<(String, String)> {
        let stored: StoredIdentity = serde_json::from_slice(&storage::read_private_file(
            &dir.join("tls-identity.json"),
            64 * 1024,
        )?)?;
        validate_origin(&stored.origin)?;
        Ok((stored.origin, stored.certificate_der))
    }
}

#[derive(Debug)]
struct Pin {
    certificate: String,
    key: Option<String>,
}
impl ServerCertVerifier for Pin {
    fn verify_server_cert(
        &self,
        leaf: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        name: &ServerName<'_>,
        ocsp: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        let matches = self.key.as_ref().map_or_else(
            || digest(leaf.as_ref()) == self.certificate,
            |pin| {
                x509_parser::certificate::X509Certificate::from_der(leaf.as_ref()).is_ok_and(
                    |(_, cert)| digest(cert.public_key().subject_public_key.data.as_ref()) == *pin,
                )
            },
        );
        if !matches {
            return Err(rustls::Error::General(
                "eaRS management server identity mismatch".into(),
            ));
        }
        let mut roots = RootCertStore::empty();
        roots.add(leaf.clone())?;
        let verifier = WebPkiServerVerifier::builder_with_provider(
            Arc::new(roots),
            Arc::new(rustls::crypto::ring::default_provider()),
        )
        .build()
        .map_err(|error| rustls::Error::General(error.to_string()))?;
        verifier.verify_server_cert(leaf, intermediates, name, ocsp, now)
    }
    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            signature,
            &rustls::crypto::ring::default_provider().signature_verification_algorithms,
        )
    }
    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            signature,
            &rustls::crypto::ring::default_provider().signature_verification_algorithms,
        )
    }
    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        rustls::crypto::ring::default_provider()
            .signature_verification_algorithms
            .supported_schemes()
    }
}

pub(crate) fn http(certificate_der: Option<&str>, key: Option<String>) -> Result<reqwest::Client> {
    ensure!(
        certificate_der.is_some() || key.is_none(),
        "paired server trust data is missing"
    );
    // reqwest's normal system-trust path also needs a provider; reuse ring instead
    // of introducing a second native crypto toolchain just for management.
    if rustls::crypto::CryptoProvider::get_default().is_none() {
        let _ = rustls::crypto::ring::default_provider().install_default();
    }
    let builder = reqwest::Client::builder()
        .https_only(true)
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .connect_timeout(Duration::from_secs(3))
        .timeout(Duration::from_secs(10));
    let Some(encoded) = certificate_der else {
        return Ok(builder.build()?);
    };
    ensure!(
        encoded.len() <= 16 * 1024,
        "management certificate too large"
    );
    let der = STANDARD.decode(encoded)?;
    ensure!(
        x509_parser::certificate::X509Certificate::from_der(&der).is_ok(),
        "invalid management certificate"
    );
    let tls = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()?
    .dangerous()
    .with_custom_certificate_verifier(Arc::new(Pin {
        certificate: digest(&der),
        key,
    }))
    .with_no_client_auth();
    Ok(builder.tls_backend_preconfigured(tls).build()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pinning_does_not_disable_hostname_expiry_or_remembered_key_checks() {
        let key = rcgen::KeyPair::generate().unwrap();
        let cert = rcgen::CertificateParams::new(vec!["localhost".into()])
            .unwrap()
            .self_signed(&key)
            .unwrap();
        let pin = Pin {
            certificate: digest(cert.der()),
            key: Some(digest(key.public_key_raw())),
        };
        assert!(
            pin.verify_server_cert(
                cert.der(),
                &[],
                &ServerName::try_from("localhost").unwrap(),
                &[],
                UnixTime::now()
            )
            .is_ok()
        );
        assert!(
            pin.verify_server_cert(
                cert.der(),
                &[],
                &ServerName::try_from("elsewhere.test").unwrap(),
                &[],
                UnixTime::now()
            )
            .is_err()
        );
        let wrong = Pin {
            certificate: digest(cert.der()),
            key: Some("0".repeat(64)),
        };
        assert!(
            wrong
                .verify_server_cert(
                    cert.der(),
                    &[],
                    &ServerName::try_from("localhost").unwrap(),
                    &[],
                    UnixTime::now()
                )
                .is_err()
        );
        let mut params = rcgen::CertificateParams::new(vec!["localhost".into()]).unwrap();
        params.not_before = rcgen::date_time_ymd(2000, 1, 1);
        params.not_after = rcgen::date_time_ymd(2001, 1, 1);
        let expired = params.self_signed(&key).unwrap();
        assert!(
            pin.verify_server_cert(
                expired.der(),
                &[],
                &ServerName::try_from("localhost").unwrap(),
                &[],
                UnixTime::now()
            )
            .is_err()
        );
    }
}
