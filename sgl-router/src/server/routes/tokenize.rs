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
    /// Defaults to true, as SGLang's `DetokenizeRequest` does.
    #[serde(default = "default_skip_special_tokens")]
    pub skip_special_tokens: bool,
}

fn default_skip_special_tokens() -> bool {
    true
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
                tokenizer_path: Some("tests/fixtures/tiny_tokenizer.json".into()),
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

    /// SGLang's `DetokenizeRequest.skip_special_tokens` defaults to true: an
    /// omitted flag drops special tokens, and only an explicit false keeps them.
    #[tokio::test]
    async fn detokenize_skips_special_tokens_by_default() {
        let app = crate::server::app::build_router(ctx_with_tiny());
        let tok_res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/tokenize")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"model":"tiny","prompt":"hello world"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(tok_res.status(), StatusCode::OK);
        let tok_bytes = tok_res.into_body().collect().await.unwrap().to_bytes();
        let r: TokenizeResponse = serde_json::from_slice(&tok_bytes).unwrap();
        // `<|endoftext|>` (id 256) is the fixture's special token.
        let mut tokens = vec![256];
        tokens.extend(&r.tokens);
        tokens.push(256);

        for (skip, expected) in [
            (None, "hello world"),
            (Some(true), "hello world"),
            (Some(false), "<|endoftext|>hello world<|endoftext|>"),
        ] {
            let mut body = serde_json::json!({"model": "tiny", "tokens": tokens});
            if let Some(skip) = skip {
                body["skip_special_tokens"] = skip.into();
            }
            let res = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/detokenize")
                        .header("content-type", "application/json")
                        .body(Body::from(serde_json::to_vec(&body).unwrap()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(res.status(), StatusCode::OK);
            let bytes = res.into_body().collect().await.unwrap().to_bytes();
            let d: DetokenizeResponse = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(d.text, expected, "skip_special_tokens: {skip:?}");
        }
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
