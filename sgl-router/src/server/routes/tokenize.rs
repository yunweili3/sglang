// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use crate::off_worker;
use crate::server::app_context::AppContext;
use crate::server::error::ApiError;
use crate::tokenizer::adapter;
use axum::extract::State;
use axum::Json;
use dynamo_tokenizers::Tokenizer;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TokenizeRequest {
    pub model: String,
    pub prompt: String,
}

#[derive(Serialize)]
#[cfg_attr(test, derive(Deserialize))]
pub struct TokenizeResponse {
    pub model: String,
    pub tokens: Vec<u32>,
    pub count: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DetokenizeRequest {
    pub model: String,
    pub tokens: Vec<u32>,
    #[serde(default)]
    pub skip_special_tokens: bool,
}

#[derive(Serialize)]
#[cfg_attr(test, derive(Deserialize))]
pub struct DetokenizeResponse {
    pub model: String,
    pub text: String,
}

/// The served model's tokenizer. One model is served, so any `model` name uses
/// it; a model started with `--no-tokenizer` has none.
pub(crate) fn served_tokenizer(ctx: &AppContext) -> Result<Arc<Tokenizer>, ApiError> {
    let model = &ctx.config.model.id;
    ctx.preprocessor
        .tokenizers()
        .get(model)
        .ok_or_else(|| ApiError::BadRequest(format!("tokenizer disabled for model {model}")))
}

pub async fn tokenize(
    State(ctx): State<Arc<AppContext>>,
    Json(req): Json<TokenizeRequest>,
) -> Result<Json<TokenizeResponse>, ApiError> {
    let tok = served_tokenizer(&ctx)?;
    // Structured log on failure so an operator can correlate
    // "every encode for model X errors" against the route, model id, and
    // prompt size. The generic anyhow-chain log in ApiError::Internal still
    // fires from IntoResponse — duplication is intentional: the route-level
    // line carries `model` / `prompt_len`, the IntoResponse line carries
    // the full anyhow chain.
    let ids = off_worker::run(|| adapter::encode(&tok, &req.prompt)).map_err(|e| {
        tracing::error!(
            route = "/v1/tokenize",
            model = %req.model,
            prompt_len = req.prompt.len(),
            error = ?e,
            "tokenize.encode failed",
        );
        ApiError::Internal(e)
    })?;
    Ok(Json(TokenizeResponse {
        model: req.model,
        count: ids.len(),
        tokens: ids,
    }))
}

pub async fn detokenize(
    State(ctx): State<Arc<AppContext>>,
    Json(req): Json<DetokenizeRequest>,
) -> Result<Json<DetokenizeResponse>, ApiError> {
    let tok = served_tokenizer(&ctx)?;
    // SGLang's `_out_of_vocab_error`: an id outside the model's vocabulary is
    // the client's 400, not an empty decode.
    if let Some(vocab_size) = ctx.preprocessor.tokenizers().vocab_size() {
        if let Some(id) = req.tokens.iter().find(|&&id| u64::from(id) >= vocab_size) {
            return Err(ApiError::BadRequest(format!(
                "Invalid input: token id {id} is out of vocabulary; valid range is [0, {vocab_size})."
            )));
        }
    }
    let text =
        off_worker::run(|| adapter::decode_complete(&tok, &req.tokens, req.skip_special_tokens))
            .map_err(|e| {
                tracing::error!(
                    route = "/v1/detokenize",
                    model = %req.model,
                    n_tokens = req.tokens.len(),
                    skip_special = req.skip_special_tokens,
                    error = ?e,
                    "detokenize.decode_complete failed",
                );
                ApiError::Internal(e)
            })?;
    Ok(Json(DetokenizeResponse {
        model: req.model,
        text,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    use crate::config::PolicyKind;

    fn ctx_with_tiny() -> Arc<AppContext> {
        ctx_with_tokenizer("tests/fixtures/tiny_tokenizer.json")
    }

    fn ctx_with_tokenizer(tokenizer_path: &str) -> Arc<AppContext> {
        let cfg = crate::config::Config {
            server: crate::config::ServerConfig {
                host: "x".into(),
                port: 0,
                ..Default::default()
            },
            observability: Default::default(),
            model: crate::config::ModelConfig {
                aliases: Vec::new(),
                id: "tiny".into(),
                tokenizer_path: Some(tokenizer_path.into()),
                disable_input_ids_forwarding: false,
                tokenizer: Default::default(),
                policy: PolicyKind::RoundRobin,
                decode_policy: Default::default(),
                dp_aware: false,
                dp_rank_policy: Default::default(),
                decode_dp_rank_policy: None,
                bucket_config: None,
                reorg_buckets: None,
                reorg_admission: Default::default(),
                circuit_breaker: None,
                cache_aware: None,
                sticky: None,
                affinity: None,
                fused: None,
                eligibility: None,
                sampling_overrides: Default::default(),
                default_chat_template_kwargs: Default::default(),
            },
            discovery: crate::config::DiscoveryBackend::StaticUrls(
                crate::config::StaticUrlsDiscoveryConfig {
                    urls: vec!["http://placeholder:0".into()],
                },
            ),
            proxy: crate::config::ProxyConfig::default(),
            router_inflight_load: crate::config::InflightLoadConfig::default(),
        };
        let registry = crate::tokenizer::TokenizerRegistry::load_from_config(&cfg).unwrap();
        let proxy = Arc::new(
            crate::proxy::Proxy::new(std::time::Duration::from_secs(60)).expect("stub proxy"),
        );
        let worker_registry = Arc::new(crate::workers::WorkerRegistry::default());
        let policies = Arc::new(crate::policies::PolicyRegistry::default());
        Arc::new(AppContext::new(
            cfg,
            Arc::new(registry),
            proxy,
            worker_registry,
            policies,
        ))
    }

    /// SGLang's `_out_of_vocab_error`: with a `config.json` beside the
    /// tokenizer, an id outside [0, vocab_size) is a 400, not an empty decode.
    #[tokio::test]
    async fn detokenize_rejects_out_of_vocabulary_ids() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::copy(
            "tests/fixtures/tiny_tokenizer.json",
            dir.path().join("tokenizer.json"),
        )
        .unwrap();
        std::fs::write(dir.path().join("config.json"), r#"{"vocab_size": 300}"#).unwrap();
        let app = crate::server::app::build_router(ctx_with_tokenizer(
            dir.path().join("tokenizer.json").to_str().unwrap(),
        ));
        let detokenize = |tokens: serde_json::Value| {
            let app = app.clone();
            async move {
                let body = serde_json::to_vec(&serde_json::json!({
                    "model": "tiny", "tokens": tokens
                }))
                .unwrap();
                let res = app
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/detokenize")
                            .header("content-type", "application/json")
                            .body(Body::from(body))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = res.status();
                let bytes = res.into_body().collect().await.unwrap().to_bytes();
                (status, String::from_utf8(bytes.to_vec()).unwrap())
            }
        };
        let (status, body) = detokenize(serde_json::json!([104, 300])).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body.contains("token id 300 is out of vocabulary; valid range is [0, 300)."),
            "{body}"
        );
        let (status, body) = detokenize(serde_json::json!([104, 299])).await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }

    #[tokio::test]
    async fn tokenize_round_trip() {
        let app = crate::server::app::build_router(ctx_with_tiny());
        let body = serde_json::to_vec(&serde_json::json!({
            "model": "tiny", "prompt": "hello world"
        }))
        .unwrap();
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/tokenize")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        let r: TokenizeResponse = serde_json::from_slice(&bytes).unwrap();
        assert!(r.count > 0);

        let body2 = serde_json::to_vec(&serde_json::json!({
            "model": "tiny", "tokens": r.tokens, "skip_special_tokens": true
        }))
        .unwrap();
        let res2 = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/detokenize")
                    .header("content-type", "application/json")
                    .body(Body::from(body2))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res2.status(), StatusCode::OK);
        let bytes2 = res2.into_body().collect().await.unwrap().to_bytes();
        let r2: DetokenizeResponse = serde_json::from_slice(&bytes2).unwrap();
        assert_eq!(r2.text, "hello world");
    }

    #[tokio::test]
    async fn tokenize_request_does_not_advertise_add_special_tokens() {
        // Regression: TokenizeRequest must not have an `add_special_tokens` field.
        // Background: dynamo-tokenizers cannot honor it. Silently ignoring it
        // would be a footgun for clients that set it.
        let req: TokenizeRequest =
            serde_json::from_str(r#"{"model": "tiny", "prompt": "hi"}"#).unwrap();
        let _ = req; // compiles → schema is correct minus that field

        // If someone sets it anyway, serde should reject with deny_unknown_fields.
        let parsed: Result<TokenizeRequest, _> = serde_json::from_str(
            r#"{"model": "tiny", "prompt": "hi", "add_special_tokens": true}"#,
        );
        assert!(
            parsed.is_err(),
            "add_special_tokens should be rejected as unknown field"
        );
    }

    /// DetokenizeRequest has `deny_unknown_fields`; an extra field must yield 422
    /// Unprocessable Entity from axum's JSON extractor, not 200 with the field silently ignored.
    /// Gap: the existing `tokenize_request_does_not_advertise_add_special_tokens` test only
    /// exercises serde deserialization directly; this test exercises the HTTP layer.
    #[tokio::test]
    async fn detokenize_rejects_unknown_field() {
        let app = crate::server::app::build_router(ctx_with_tiny());
        let body = serde_json::to_vec(&serde_json::json!({
            "model": "tiny",
            "tokens": [15496, 995],
            "skip_special_tokens": false,
            "add_special_tokens": true   // unknown field — must be rejected
        }))
        .unwrap();
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/detokenize")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            res.status(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "DetokenizeRequest must reject unknown fields via deny_unknown_fields"
        );
    }

    /// Gap: `tokenize_round_trip` tests only `skip_special_tokens: true`.
    /// When omitted, `#[serde(default)]` gives `false` — a different decode code-path.
    /// This covers the default (omitted) and explicit-false routes end-to-end via HTTP.
    #[tokio::test]
    async fn detokenize_skip_special_tokens_false_default() {
        let app = crate::server::app::build_router(ctx_with_tiny());

        // First tokenize to get IDs.
        let tok_body = serde_json::to_vec(&serde_json::json!({
            "model": "tiny", "prompt": "hello world"
        }))
        .unwrap();
        let tok_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/tokenize")
                    .header("content-type", "application/json")
                    .body(Body::from(tok_body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(tok_res.status(), StatusCode::OK);
        let tok_bytes = tok_res.into_body().collect().await.unwrap().to_bytes();
        let r: TokenizeResponse = serde_json::from_slice(&tok_bytes).unwrap();

        // Detokenize with skip_special_tokens omitted (defaults to false).
        let det_body_omitted = serde_json::to_vec(&serde_json::json!({
            "model": "tiny",
            "tokens": r.tokens
            // skip_special_tokens intentionally absent — must default to false
        }))
        .unwrap();
        let det_res_omitted = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/detokenize")
                    .header("content-type", "application/json")
                    .body(Body::from(det_body_omitted))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(det_res_omitted.status(), StatusCode::OK);
        let det_bytes_omitted = det_res_omitted
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes();
        let d_omitted: DetokenizeResponse = serde_json::from_slice(&det_bytes_omitted).unwrap();
        assert_eq!(
            d_omitted.text, "hello world",
            "detokenize with skip_special_tokens omitted (default false) must round-trip"
        );

        // Also test explicit false — must be identical to omitted.
        let det_body_explicit = serde_json::to_vec(&serde_json::json!({
            "model": "tiny",
            "tokens": r.tokens,
            "skip_special_tokens": false
        }))
        .unwrap();
        let det_res_explicit = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/detokenize")
                    .header("content-type", "application/json")
                    .body(Body::from(det_body_explicit))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(det_res_explicit.status(), StatusCode::OK);
        let det_bytes_explicit = det_res_explicit
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes();
        let d_explicit: DetokenizeResponse = serde_json::from_slice(&det_bytes_explicit).unwrap();
        assert_eq!(
            d_explicit.text, d_omitted.text,
            "explicit skip_special_tokens=false must produce same result as omitted"
        );
    }

    #[tokio::test]
    async fn disabled_tokenizer_is_a_bad_request() {
        let mut ctx = ctx_with_tiny();
        let ctx_mut = Arc::get_mut(&mut ctx).unwrap();
        ctx_mut.preprocessor = crate::server::routes::chat::Preprocessor::new(
            &ctx_mut.config.model,
            Default::default(),
            Arc::clone(&ctx_mut.metrics),
        );
        let res = crate::server::app::build_router(ctx)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/tokenize")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"model":"tiny","prompt":"x"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    }

    /// Any `model` name tokenizes with the served model's tokenizer.
    #[tokio::test]
    async fn unknown_model_uses_the_served_tokenizer() {
        let app = crate::server::app::build_router(ctx_with_tiny());
        let body = serde_json::to_vec(&serde_json::json!({
            "model": "nope", "prompt": "x"
        }))
        .unwrap();
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/tokenize")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let bytes = res.into_body().collect().await.unwrap().to_bytes();
        let r: TokenizeResponse = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(r.model, "nope");
        assert!(r.count > 0);
    }
}
