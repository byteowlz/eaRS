//! Admit before TLS, retaining capacity until the actual connection closes.
use axum_server::accept::Accept;
use std::{
    future::{Ready, ready},
    io,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    net::TcpStream,
    sync::{OwnedSemaphorePermit, Semaphore},
};

#[derive(Clone)]
pub(super) struct ConnectionLimit(pub Arc<Semaphore>);

pub(super) struct LimitedIo {
    stream: TcpStream,
    _permit: OwnedSemaphorePermit,
}
impl<S> Accept<TcpStream, S> for ConnectionLimit {
    type Stream = LimitedIo;
    type Service = S;
    type Future = Ready<io::Result<(LimitedIo, S)>>;
    fn accept(&self, stream: TcpStream, service: S) -> Self::Future {
        ready(
            self.0
                .clone()
                .try_acquire_owned()
                .map(|permit| {
                    (
                        LimitedIo {
                            stream,
                            _permit: permit,
                        },
                        service,
                    )
                })
                .map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::ConnectionRefused,
                        "management connection capacity reached",
                    )
                }),
        )
    }
}
impl AsyncRead for LimitedIo {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().stream).poll_read(cx, buf)
    }
}
impl AsyncWrite for LimitedIo {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.get_mut().stream).poll_write(cx, bytes)
    }
    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().stream).poll_flush(cx)
    }
    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().stream).poll_shutdown(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    async fn socket() -> (TcpStream, TcpStream) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (outgoing, incoming) = tokio::join!(
            TcpStream::connect(listener.local_addr().unwrap()),
            listener.accept()
        );
        (incoming.unwrap().0, outgoing.unwrap())
    }
    #[tokio::test]
    async fn connection_capacity_is_held_before_tls_until_io_drop() {
        let slots = Arc::new(Semaphore::new(1));
        let limit = ConnectionLimit(slots.clone());
        let (first, _peer) = socket().await;
        let (held, ()) = limit.accept(first, ()).await.unwrap();
        assert_eq!(slots.available_permits(), 0);
        let (excess, _peer) = socket().await;
        assert!(limit.accept(excess, ()).await.is_err());
        drop(held);
        assert_eq!(slots.available_permits(), 1);
        let (next, _peer) = socket().await;
        assert!(limit.accept(next, ()).await.is_ok());
    }
}
