use archon_server::{ApiError, Dialect};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use serde_json::{Value, json};

#[test]
fn error_types_follow_status_and_dialect() {
    let cases = [
        (StatusCode::BAD_REQUEST, "invalid_request_error", "invalid_request_error"),
        (StatusCode::UNPROCESSABLE_ENTITY, "invalid_request_error", "invalid_request_error"),
        (StatusCode::UNAUTHORIZED, "authentication_error", "authentication_error"),
        (StatusCode::NOT_FOUND, "not_found_error", "not_found_error"),
        (StatusCode::PAYLOAD_TOO_LARGE, "request_too_large", "request_too_large"),
        (StatusCode::SERVICE_UNAVAILABLE, "service_unavailable", "overloaded_error"),
        (StatusCode::INTERNAL_SERVER_ERROR, "server_error", "api_error"),
        (StatusCode::IM_A_TEAPOT, "server_error", "api_error"),
    ];
    for (status, openai, anthropic) in cases {
        let e = ApiError::new(status, "m");
        assert_eq!(e.body()["error"]["type"], openai, "{status}");
        assert_eq!(e.with_dialect(Dialect::Anthropic).body()["error"]["type"], anthropic, "{status}");
    }
}

#[test]
fn openai_bodies_carry_message_type_and_code() {
    let e = ApiError::new(StatusCode::PAYLOAD_TOO_LARGE, "too big");
    assert_eq!(e.dialect, Dialect::OpenAi);
    assert_eq!(
        e.body(),
        json!({"error": {"message": "too big", "type": "request_too_large", "param": null, "code": 413}})
    );
}

#[test]
fn anthropic_bodies_are_typed_errors() {
    let e = ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "busy").with_dialect(Dialect::Anthropic);
    assert_eq!(e.body(), json!({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}));
}

#[test]
fn constructors_fix_status_and_message() {
    let cases = [
        (ApiError::invalid("bad"), StatusCode::BAD_REQUEST, "bad"),
        (ApiError::unsupported("beam search"), StatusCode::BAD_REQUEST, "unsupported: beam search"),
        (ApiError::internal("boom"), StatusCode::INTERNAL_SERVER_ERROR, "boom"),
        (ApiError::unauthorized(), StatusCode::UNAUTHORIZED, "invalid or missing API key"),
    ];
    for (e, status, message) in cases {
        assert_eq!((e.status, e.message.as_str(), e.dialect), (status, message, Dialect::OpenAi));
        assert_eq!(e.to_string(), format!("{} {message}", status.as_u16()));
    }
}

#[test]
fn core_errors_map_to_client_or_server_statuses() {
    let json_error = serde_json::from_str::<Value>("{").unwrap_err();
    let cases = [
        (archon_core::Error::invalid("x"), StatusCode::BAD_REQUEST),
        (archon_core::Error::unsupported("x"), StatusCode::BAD_REQUEST),
        (archon_core::Error::Json(json_error), StatusCode::BAD_REQUEST),
        (archon_core::Error::capacity("x"), StatusCode::SERVICE_UNAVAILABLE),
        (archon_core::Error::shape("x"), StatusCode::INTERNAL_SERVER_ERROR),
        (archon_core::Error::config("x"), StatusCode::INTERNAL_SERVER_ERROR),
        (archon_core::Error::weights("x"), StatusCode::INTERNAL_SERVER_ERROR),
        (archon_core::Error::Io(std::io::Error::other("x")), StatusCode::INTERNAL_SERVER_ERROR),
    ];
    for (e, status) in cases {
        let text = e.to_string();
        let api = ApiError::from(e);
        assert_eq!((api.status, api.message), (status, text));
    }
}

#[test]
fn malformed_bodies_are_invalid_requests() {
    let e = ApiError::from(serde_json::from_str::<Value>("{").unwrap_err());
    assert_eq!(e.status, StatusCode::BAD_REQUEST);
    assert!(e.message.starts_with("request body: "), "{}", e.message);
}

#[tokio::test]
async fn responses_carry_the_status_and_the_dialect_body() {
    for dialect in [Dialect::OpenAi, Dialect::Anthropic] {
        let e = ApiError::internal("boom").with_dialect(dialect);
        let want = e.body();
        let r = e.into_response();
        assert_eq!(r.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let bytes = axum::body::to_bytes(r.into_body(), usize::MAX).await.unwrap();
        assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap(), want);
    }
}
