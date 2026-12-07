//! Joy Local AI's own studio: one page (studio/index.html, built into the
//! program) for models, downloads, chat, speed tests, MCP servers and agents.
//! It uses the same requests as JoyCreate and Ollama clients.

use axum::http::{header, HeaderMap};
use axum::response::{Html, IntoResponse, Response};

pub const PAGE: &str = include_str!("../studio/index.html");

/// `/`: the studio for a browser; the plain "is it running" text for API
/// clients, which check this address the way they check Ollama's.
pub async fn root(headers: HeaderMap) -> Response {
    let wants_page = headers.get(header::ACCEPT).and_then(|v| v.to_str().ok()).is_some_and(|a| a.contains("text/html"));
    if wants_page {
        page().await.into_response()
    } else {
        "Joy Engine is running".into_response()
    }
}

pub async fn page() -> Html<&'static str> {
    Html(PAGE)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_page_is_built_in() {
        assert!(super::PAGE.contains("<title>Joy Local AI</title>"));
        assert!(super::PAGE.contains("/v1/engine/bench"));
    }
}
