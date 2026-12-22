//! Server-sent events over generation pieces, shared by both APIs.
//!
//! A task feeds [`Piece`]s through a [`Formatter`] into the response body.
//! When the client goes away the body is dropped, the task sees its channel
//! close and drops the piece receiver, and the generation tasks abort their
//! engine requests (freeing their KV blocks).

use std::convert::Infallible;

use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use tokio::sync::mpsc::{Sender, UnboundedReceiver, channel};

use crate::generate::Piece;

pub(crate) trait Formatter: Send + 'static {
    fn start(&mut self) -> Vec<Event>;
    fn piece(&mut self, piece: Piece) -> Vec<Event>;
    /// After every choice finished (not called after an error piece).
    fn end(&mut self) -> Vec<Event>;
}

async fn send(tx: &Sender<Event>, events: Vec<Event>) -> bool {
    for e in events {
        if tx.send(e).await.is_err() {
            return false;
        }
    }
    true
}

pub(crate) fn respond(mut pieces: UnboundedReceiver<Piece>, mut fmt: impl Formatter) -> Response {
    let (tx, mut rx) = channel::<Event>(256);
    tokio::spawn(async move {
        if !send(&tx, fmt.start()).await {
            return;
        }
        loop {
            let piece = tokio::select! {
                p = pieces.recv() => p,
                () = tx.closed() => return,
            };
            let Some(piece) = piece else { break };
            let fatal = matches!(piece, Piece::Error(_));
            if !send(&tx, fmt.piece(piece)).await || fatal {
                return;
            }
        }
        send(&tx, fmt.end()).await;
    });
    let body = futures_util::stream::poll_fn(move |cx| rx.poll_recv(cx).map(|e| e.map(Ok::<_, Infallible>)));
    Sse::new(body).into_response()
}

pub(crate) fn data(v: &serde_json::Value) -> Event {
    Event::default().data(v.to_string())
}
