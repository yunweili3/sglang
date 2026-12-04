//! `/v1/tokenize` and `/v1/detokenize` (+ the unversioned aliases), Python's
//! `OpenAIServingTokenize` / `OpenAIServingDetokenize`: the same request and
//! response shapes and the same flat error body. Encoding runs on the
//! tokenizer pool and decoding on a detok shard, never on these I/O threads.

use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{State, rejection::JsonRejection},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::post,
};
use futures::future::try_join_all;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sglang_processor::TemplateArgs;
use sglang_processor::dynamo_protocols::types::CreateChatCompletionRequest;

use super::super::auth::DeclaredRoute;
use super::chat::{ChatBody, ChatRequest};
use super::template::{ChatFormatter, RenderedChat, render_chat};
use super::{AppState, contains_media, lowered};
use crate::api_server::core::CoreError;
use crate::message::types::{OneOrMany, TokenIds};

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .declared_route("/v1/tokenize", post(tokenize))
        .declared_route("/tokenize", post(tokenize))
        .declared_route("/v1/detokenize", post(detokenize))
        .declared_route("/detokenize", post(detokenize))
}

fn default_true() -> bool {
    true
}

/// Python's `TokenizeRequest`. Unknown keys are kept for the chat-template
/// path, as its `extra="allow"` does.
#[derive(Deserialize)]
struct TokenizeBody {
    #[serde(default)]
    prompt: Option<OneOrMany<String>>,
    #[serde(default)]
    messages: Option<Value>,
    /// Unset is `true` for `prompt`; with `add_generation_prompt` an unset value
    /// is `false` (Python reads whether it was sent).
    #[serde(default)]
    add_special_tokens: Option<bool>,
    /// With `messages`: render them as given, passing this to the chat template.
    #[serde(default)]
    add_generation_prompt: Option<bool>,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

/// Python's `DetokenizeRequest`.
#[derive(Deserialize)]
struct DetokenizeBody {
    tokens: OneOrMany<TokenIds>,
    #[serde(default = "default_true")]
    skip_special_tokens: bool,
}

/// Python's `ErrorResponse`, which these endpoints return flat rather than
/// under an `error` key.
fn error_body(status: StatusCode, error_type: &str, message: impl Into<String>) -> Response {
    let body = json!({
        "object": "error",
        "message": message.into(),
        "type": error_type,
        "param": null,
        "code": status.as_u16(),
    });
    (status, Json(body)).into_response()
}

/// A body that fails schema validation: what Python's
/// `validation_exception_handler` answers for a pydantic error.
fn invalid_body(message: impl Into<String>) -> Response {
    error_body(StatusCode::BAD_REQUEST, "Bad Request", message)
}

fn bad_request(message: impl Into<String>) -> Response {
    error_body(StatusCode::BAD_REQUEST, "BadRequestError", message)
}

/// A failed core operation: a rejected input is the client's 400, and a full
/// queue the 503 every other overloaded route answers (typed by its status,
/// as Python types an `HTTPException`); anything else is the 500 Python's
/// catch-all returns.
fn core_error(error: CoreError, operation: &str) -> Response {
    match error {
        CoreError::InvalidArgument(message) => bad_request(message),
        error @ CoreError::Overloaded(_) => {
            let status = error.http_status();
            error_body(status, status.as_str(), error.to_string())
        }
        other => error_body(
            StatusCode::INTERNAL_SERVER_ERROR,
            "InternalServerError",
            format!("Internal server error during {operation}: {other}"),
        ),
    }
}

async fn tokenize(
    State(state): State<Arc<AppState>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let body = match body {
        Ok(Json(body)) => body,
        Err(rejection) => return invalid_body(rejection.body_text()),
    };
    let body: TokenizeBody = match serde_json::from_value(body) {
        Ok(body) => body,
        Err(error) => return invalid_body(error.to_string()),
    };
    let max_model_len = state.server_args.tokenizer_model_max_length;
    let one = |tokens: TokenIds| {
        json!({
            "tokens": tokens,
            "count": tokens.len(),
            "max_model_len": max_model_len,
        })
    };
    let (texts, add_special_tokens) = match (body.prompt, body.messages) {
        (Some(prompt), None) => (prompt, body.add_special_tokens.unwrap_or(true)),
        // Python's `add_generation_prompt`: the messages as given, encoded with
        // the `add_special_tokens` the request sent (default false). Continuing
        // the final message (which needs the flag on) renders as chat does.
        (None, Some(messages))
            if body.add_generation_prompt.is_some()
                && !(body.add_generation_prompt == Some(true)
                    && body.rest.get("continue_final_message") == Some(&Value::Bool(true))) =>
        {
            let chat = chat_body(messages, body.rest);
            let add_generation_prompt = body.add_generation_prompt.unwrap_or_default();
            let prompt = match render_as_given(&state, chat, add_generation_prompt) {
                Ok(prompt) => prompt,
                Err((error_type, message)) => {
                    return error_body(StatusCode::BAD_REQUEST, error_type, message);
                }
            };
            let add_special_tokens = body.add_special_tokens.unwrap_or(false);
            return match state.core.tokenize(prompt, add_special_tokens).await {
                Ok(tokens) => Json(one(tokens)).into_response(),
                Err(error) => core_error(error, "tokenization"),
            };
        }
        // Encoded as on the chat path (Python's `add_special_tokens=False`).
        (None, Some(messages)) => {
            let chat = chat_body(messages, body.rest);
            // The ids chat would send, from the lowered path where chat takes it.
            let bytes = serde_json::to_vec(&chat).expect("JSON values serialize");
            if let Some(ids) = lowered::prompt_ids(&state, bytes.into()).await {
                return Json(one(ids)).into_response();
            }
            let rendered = match render_chat_prompt(&state, chat) {
                Ok(rendered) => rendered,
                Err((error_type, message)) => {
                    return error_body(StatusCode::BAD_REQUEST, error_type, message);
                }
            };
            return match state.core.tokenize_chat(rendered).await {
                Ok(tokens) => Json(one(tokens)).into_response(),
                Err(error) => core_error(error, "tokenization"),
            };
        }
        _ => return invalid_body("Exactly one of 'prompt' or 'messages' must be provided."),
    };
    let response = match texts {
        OneOrMany::One(text) => match state.core.tokenize(text, add_special_tokens).await {
            Ok(tokens) => one(tokens),
            Err(error) => return core_error(error, "tokenization"),
        },
        OneOrMany::Many(texts) => {
            let calls = texts
                .into_iter()
                .map(|text| state.core.tokenize(text, add_special_tokens));
            match try_join_all(calls).await {
                Ok(tokens) => {
                    let count: Vec<usize> = tokens.iter().map(Vec::len).collect();
                    json!({ "tokens": tokens, "count": count, "max_model_len": max_model_len })
                }
                Err(error) => return core_error(error, "tokenization"),
            }
        }
    };
    Json(response).into_response()
}

/// The chat request for `messages`, like Python's
/// `TokenizeRequest.to_chat_completion_request`: every other tokenize field
/// except `prompt` and `add_special_tokens` carries over.
fn chat_body(messages: Value, mut fields: Map<String, Value>) -> Value {
    fields.insert("messages".into(), messages);
    // Python's `TokenizeRequest.model` default; the chat request requires one.
    fields
        .entry("model")
        .or_insert_with(|| Value::from("default"));
    Value::Object(fields)
}

const INVALID_BODY: &str = "Bad Request";
const BAD_REQUEST: &str = "BadRequestError";

/// The chat request of a tokenize body, checked as the chat path checks it,
/// with the formatter that renders it.
fn chat_request(
    state: &AppState,
    body: Value,
) -> Result<(CreateChatCompletionRequest, Value, &ChatFormatter), (&'static str, String)> {
    let ChatBody {
        request: ChatRequest { request, .. },
        raw: body,
    } = ChatBody::deserialize(body).map_err(|error| (INVALID_BODY, error.to_string()))?;
    if request.messages.is_empty() {
        return Err((BAD_REQUEST, "messages cannot be empty".into()));
    }
    if serde_json::to_value(&request.messages).is_ok_and(|messages| contains_media(&messages)) {
        return Err((
            BAD_REQUEST,
            "image, audio, video, and file message content is not supported".into(),
        ));
    }
    let Some(formatter) = &state.chat_formatter else {
        return Err((BAD_REQUEST, "this model has no usable chat template".into()));
    };
    Ok((request, body, formatter))
}

/// Python's `_tokenize_chat_request` with `add_generation_prompt` set: the
/// messages rendered as given through a Jinja chat template, the flag passed
/// to it. A failure is a 400, returned as its error type and message.
fn render_as_given(
    state: &AppState,
    body: Value,
    add_generation_prompt: bool,
) -> Result<String, (&'static str, String)> {
    if body["continue_final_message"] == true && !add_generation_prompt {
        return Err((
            BAD_REQUEST,
            "continue_final_message needs add_generation_prompt to open the assistant turn.".into(),
        ));
    }
    let (request, body, formatter) = chat_request(state, body)?;
    let args = TemplateArgs::new(&body, &state.server_args.default_chat_template_kwargs);
    formatter
        .render_as_given(&request, &args, add_generation_prompt)
        .ok_or_else(|| {
            (
                BAD_REQUEST,
                "add_generation_prompt is supported only with a Jinja chat template.".into(),
            )
        })?
        .map_err(|error| (BAD_REQUEST, format!("chat template render failed: {error}")))
}

/// Render a chat request through the typed handler's path. A failure is a 400,
/// returned as its error type and message.
fn render_chat_prompt(
    state: &AppState,
    body: Value,
) -> Result<RenderedChat, (&'static str, String)> {
    let (request, body, formatter) = chat_request(state, body)?;
    render_chat(
        formatter,
        body,
        &request,
        &state.server_args.default_chat_template_kwargs,
    )
    .map_err(|error| (BAD_REQUEST, format!("chat template render failed: {error}")))
}

async fn detokenize(
    State(state): State<Arc<AppState>>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let body = match body {
        Ok(Json(body)) => body,
        Err(rejection) => return invalid_body(rejection.body_text()),
    };
    let body: DetokenizeBody = match serde_json::from_value(body) {
        Ok(body) => body,
        Err(error) => return invalid_body(error.to_string()),
    };
    let text = match body.tokens {
        // Python answers an empty list without decoding.
        OneOrMany::One(tokens) if tokens.is_empty() => Value::from(""),
        OneOrMany::One(tokens) => match state
            .core
            .detokenize(tokens, body.skip_special_tokens)
            .await
        {
            Ok(text) => Value::from(text),
            Err(error) => return core_error(error, "detokenization"),
        },
        OneOrMany::Many(lists) => {
            let calls = lists
                .into_iter()
                .map(|tokens| state.core.detokenize(tokens, body.skip_special_tokens));
            match try_join_all(calls).await {
                Ok(texts) => Value::from(texts),
                Err(error) => return core_error(error, "detokenization"),
            }
        }
    };
    Json(json!({ "text": text })).into_response()
}

#[cfg(test)]
mod tests {
    use axum::http::StatusCode;
    use serde_json::json;

    use super::super::test_utils::{body_json, post_json};
    use super::*;
    use crate::api_server::handlers::{CoreConfig, CoreHandle, CoreMetadata};
    use crate::message::config::ServerArgs;
    use crate::message::request::{RequestKind, TokenizeInput};
    use crate::message::response::ResponseItem;
    use crate::tokenizer_manager::wiring::TmEvent;

    /// A core whose runtime answers tokenize with `[0?, len(word)...]` (the 0
    /// standing in for an auto-added BOS) and detokenize with a description
    /// of what it was asked, so the tests see exactly what reached it.
    fn answering_state() -> Arc<AppState> {
        answering_state_with(
            sglang_processor::load_chat_formatter(
                None,           /* config_file */
                None,           /* model_path */
                None,           /* model_type */
                Some("chatml"), /* chat_template_arg */
            )
            .unwrap(),
        )
    }

    fn answering_state_with(formatter: ChatFormatter) -> Arc<AppState> {
        let (intake_tx, intake_rx) = flume::unbounded::<TmEvent>();
        tokio::spawn(async move {
            while let Ok(TmEvent::Intake { request, admission }) = intake_rx.recv_async().await {
                assert!(admission.try_accept());
                let item = match &request.kind {
                    // What intake answers when the tokenizer pool is full.
                    RequestKind::Tokenize(TokenizeInput::Text { text, .. }) if text == "full" => {
                        ResponseItem::Error(crate::utils::error::Error::QueueFull(
                            crate::utils::error::QueueStage::Tokenizer,
                        ))
                    }
                    RequestKind::Tokenize(TokenizeInput::Text {
                        text,
                        add_special_tokens,
                    }) => {
                        let bos = add_special_tokens.then_some(0);
                        let words = text.split_whitespace().map(|w| w.len() as i64);
                        ResponseItem::TokenIds(bos.into_iter().chain(words).collect())
                    }
                    RequestKind::Tokenize(TokenizeInput::Chat(chat)) => {
                        let text = chat.as_ref().clone().into_text();
                        ResponseItem::TokenIds(
                            text.split_whitespace().map(|w| w.len() as i64).collect(),
                        )
                    }
                    RequestKind::Detokenize {
                        token_ids,
                        skip_special_tokens,
                    } => ResponseItem::Data(format!("{token_ids:?} {skip_special_tokens}").into()),
                    _ => panic!("unexpected request kind"),
                };
                request.sink.try_send(item).unwrap();
            }
        });
        let server_args = Arc::new(ServerArgs {
            tokenizer_model_max_length: 131072,
            ..Default::default()
        });
        Arc::new(AppState {
            core: CoreHandle::new(
                intake_tx,
                flume::unbounded().0,
                CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    startup_ready: true,
                    is_disaggregation: false,
                    mm_limits: Default::default(),
                    multimodal: false,
                    peer_endpoints: Vec::new(),
                    metadata: CoreMetadata::from(server_args.as_ref()),
                    metrics: None,
                    request_log: None,
                    generate_validator: None,
                    abort_hook: None,
                },
            ),
            generation_policy: crate::message::request::GenerationPolicy::from(
                server_args.as_ref(),
            ),
            server_args,
            chat_formatter: Some(formatter),
            generate_hook: None,
            openai_chat: None,
        })
    }

    async fn call(path: &str, body: serde_json::Value) -> (StatusCode, serde_json::Value) {
        let app = routes().with_state(answering_state());
        let response = post_json(app, path, body).await;
        (response.status(), body_json(response).await)
    }

    #[tokio::test]
    async fn tokenize_returns_python_response_shape() {
        for path in ["/v1/tokenize", "/tokenize"] {
            let (status, body) = call(path, json!({"model": "m", "prompt": "a bcd"})).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(
                body.to_string(),
                r#"{"tokens":[0,1,3],"count":3,"max_model_len":131072}"#
            );
        }
        let (_, body) = call(
            "/v1/tokenize",
            json!({"prompt": ["a", "bb cc"], "add_special_tokens": false}),
        )
        .await;
        assert_eq!(body["tokens"], json!([[1], [2, 2]]));
        assert_eq!(body["count"], json!([1, 2]));
        let (_, body) = call("/v1/tokenize", json!({"prompt": []})).await;
        assert_eq!((&body["tokens"], &body["count"]), (&json!([]), &json!([])));

        // `messages` render through the chat template, whose output keeps
        // its own specials: encoded without auto-added ones.
        let (status, body) = call(
            "/v1/tokenize",
            json!({"messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_ne!(body["tokens"][0], 0, "no auto BOS on a rendered template");
        assert_eq!(body["count"], body["tokens"].as_array().unwrap().len());
    }

    #[tokio::test]
    async fn detokenize_returns_python_response_shape() {
        for path in ["/v1/detokenize", "/detokenize"] {
            let (status, body) = call(path, json!({"tokens": [1, 2]})).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(body, json!({"text": "[1, 2] true"}));
        }
        let (_, body) = call(
            "/v1/detokenize",
            json!({"tokens": [[1], []], "skip_special_tokens": false}),
        )
        .await;
        assert_eq!(body, json!({"text": ["[1] false", "[] false"]}));
        let (_, body) = call("/v1/detokenize", json!({"tokens": []})).await;
        assert_eq!(body, json!({"text": ""}));
    }

    /// Python's `add_generation_prompt`: the messages render as given through a
    /// Jinja template, the flag reaching the template and the final assistant
    /// turn kept, encoded with the sent `add_special_tokens` (default false).
    #[tokio::test]
    async fn add_generation_prompt_renders_the_messages_as_given() {
        let template = "{% for m in messages %}<{{ m.role }}> {{ m.content }} {% endfor %}\
                        {% if add_generation_prompt %}<assistant> {% endif %}";
        let formatter =
            super::super::test_utils::checkpoint_formatter(&json!({"model_type": "toy"}), template);
        assert!(matches!(formatter, ChatFormatter::HuggingFace { .. }));
        let state = answering_state_with(formatter);
        let call = |body: serde_json::Value| {
            let app = routes().with_state(state.clone());
            async move {
                let response = post_json(app, "/v1/tokenize", body).await;
                (response.status(), body_json(response).await)
            }
        };
        let user = json!({"role": "user", "content": "hi"});
        let assistant = json!({"role": "assistant", "content": "yo"});
        // The answering core counts each word's length: "<user> hi <assistant> yo".
        let (status, body) =
            call(json!({"messages": [user, assistant], "add_generation_prompt": false})).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["tokens"], json!([6, 2, 11, 2]));
        let (_, body) = call(json!({"messages": [user], "add_generation_prompt": true})).await;
        assert_eq!(body["tokens"], json!([6, 2, 11]));
        let (_, body) = call(json!({"messages": [user], "add_generation_prompt": false})).await;
        assert_eq!(body["tokens"], json!([6, 2]));
        // An explicit add_special_tokens reaches the encode (the core's 0 is a BOS).
        let (_, body) = call(json!({
            "messages": [user], "add_generation_prompt": false, "add_special_tokens": true,
        }))
        .await;
        assert_eq!(body["tokens"], json!([0, 6, 2]));
        let (status, error) = call(json!({
            "messages": [user, assistant], "add_generation_prompt": false,
            "continue_final_message": true,
        }))
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["message"],
            "continue_final_message needs add_generation_prompt to open the assistant turn."
        );
    }

    /// A named conversation template is not a Jinja template, which Python
    /// refuses `add_generation_prompt` for.
    #[tokio::test]
    async fn add_generation_prompt_needs_a_jinja_template() {
        let (status, error) = call(
            "/v1/tokenize",
            json!({"messages": [{"role": "user", "content": "hi"}], "add_generation_prompt": true}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            error["message"],
            "add_generation_prompt is supported only with a Jinja chat template."
        );
    }

    /// Bad bodies get Python's flat `ErrorResponse` with a 400.
    #[tokio::test]
    async fn invalid_requests_get_the_flat_python_error() {
        for (path, body) in [
            ("/v1/tokenize", json!({"model": "m"})),
            (
                "/v1/tokenize",
                json!({"prompt": "a", "messages": [{"role": "user", "content": "hi"}]}),
            ),
            ("/v1/tokenize", json!({"prompt": 3})),
            ("/v1/detokenize", json!({"tokens": [1, [2]]})),
            ("/v1/detokenize", json!({})),
        ] {
            let (status, error) = call(path, body.clone()).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(error["object"], "error", "{body}");
            assert_eq!(error["type"], "Bad Request", "{body}");
            assert_eq!(error["code"], 400, "{body}");
            assert!(error["param"].is_null(), "{body}");
        }
        let (status, error) = call("/v1/tokenize", json!({"messages": []})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(error["type"], "BadRequestError");
    }

    /// A full tokenizer pool is overload, not an internal error: the 503 the
    /// generate routes answer, in this endpoint's flat error body.
    #[tokio::test]
    async fn full_tokenizer_pool_is_a_503() {
        for prompt in [json!("full"), json!(["a", "full"])] {
            let (status, error) = call("/v1/tokenize", json!({"prompt": prompt})).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{prompt}");
            assert_eq!(
                error,
                json!({
                    "object": "error",
                    "message": "to_scheduler channel full",
                    "type": "503",
                    "param": null,
                    "code": 503,
                }),
                "{prompt}"
            );
        }
    }
}
