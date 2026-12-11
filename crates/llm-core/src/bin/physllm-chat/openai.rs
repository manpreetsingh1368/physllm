use super::{Shared, REPLY_LIMIT};
use axum::{
    extract::State,
    http::{header::AUTHORIZATION, HeaderMap, StatusCode},
    response::{
        sse::{Event, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

type Error = (StatusCode, Json<Value>);

pub(super) fn router() -> Router<Shared> {
    Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(completions))
}

fn error(status: StatusCode, message: impl Into<String>) -> Error {
    (
        status,
        Json(json!({ "error": { "message": message.into() } })),
    )
}

fn authenticate(app: &Shared, headers: &HeaderMap) -> Result<(), Error> {
    let key = headers
        .get(AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "));
    if key.is_some() && key == app.openai_key.as_deref() {
        Ok(())
    } else {
        Err(error(
            StatusCode::UNAUTHORIZED,
            "A valid bearer token is required.",
        ))
    }
}

async fn models(State(app): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, Error> {
    authenticate(&app, &headers)?;
    Ok(Json(json!({
        "object": "list",
        "data": [{"id": app.model_name, "object": "model", "created": 0, "owned_by": "physllm"}]
    })))
}

#[derive(Deserialize)]
struct Completion {
    model: String,
    messages: Vec<Message>,
    #[serde(default)]
    stream: bool,
    temperature: Option<f32>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    tool_choice: Option<Value>,
}

#[derive(Deserialize)]
struct Message {
    role: String,
    content: Content,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<Part>),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Part {
    Text { text: String },
}

async fn completions(
    State(app): State<Shared>,
    headers: HeaderMap,
    Json(request): Json<Completion>,
) -> Result<Response, Error> {
    authenticate(&app, &headers)?;
    if request.model != app.model_name {
        return Err(error(StatusCode::NOT_FOUND, "This model is unavailable."));
    }
    if request.messages.is_empty() {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "Provide at least one text message.",
        ));
    }
    if let Some(choice) = &request.tool_choice {
        if !matches!(choice.as_str(), Some("auto" | "none")) {
            return Err(error(
                StatusCode::BAD_REQUEST,
                "This model does not execute tools.",
            ));
        }
    }
    let temperature = request.temperature.unwrap_or(0.0);
    let max_tokens = request
        .max_completion_tokens
        .or(request.max_tokens)
        .unwrap_or(REPLY_LIMIT);
    if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) || max_tokens == 0 {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "Invalid temperature or output token limit.",
        ));
    }
    let messages = request
        .messages
        .into_iter()
        .map(|message| {
            let role = match message.role.as_str() {
                "system" | "developer" => "system",
                "user" => "user",
                "assistant" => "assistant",
                _ => return Err(error(StatusCode::BAD_REQUEST, "Unsupported message role.")),
            };
            let text = match message.content {
                Content::Text(text) => text,
                Content::Parts(parts) => parts
                    .into_iter()
                    .map(|Part::Text { text }| text)
                    .collect::<Vec<_>>()
                    .join("\n"),
            };
            Ok((role, super::turn_prompt(&text, &[], &[])))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let permit = app.generation.clone().acquire_owned().await.map_err(|_| {
        error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Inference is shutting down.",
        )
    })?;

    let inference = app.clone();
    let (tokens, output_limit) = tokio::task::spawn_blocking(move || {
        let model = inference.model.lock()
            .map_err(|_| error(StatusCode::INTERNAL_SERVER_ERROR, "Inference model unavailable."))?;
        let tokens = model.checkpoint.encode_chat(messages.iter().map(|(role, text)| (*role, text.as_str())))
            .map_err(|failure| error(StatusCode::BAD_REQUEST, failure.to_string()))?;
        let context = model.engine.config.max_seq_len;
        if tokens.len() >= context {
            return Err(error(StatusCode::BAD_REQUEST,
                format!("Input has {} tokens, but the model context is {context}. Shorten the conversation.", tokens.len())));
        }
        let output_limit = max_tokens.min(REPLY_LIMIT).min(context - tokens.len());
        Ok((tokens, output_limit))
    }).await.map_err(|_| error(StatusCode::INTERNAL_SERVER_ERROR, "Inference worker failed."))??;

    let id = format!("chatcmpl-{}", Uuid::new_v4());
    let model_name = app.model_name.clone();
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let (sender, receiver) = mpsc::channel::<Result<Event, Infallible>>(16);
    let stream = request.stream;
    let error_sender = stream.then(|| sender.clone());
    let result = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut model = app.model.lock().map_err(|_| {
            error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Inference model unavailable.",
            )
        })?;
        let chunk = |delta: Value, finish: Option<&str>| {
            json!({
                "id": id, "object": "chat.completion.chunk", "created": created, "model": model_name,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]
            })
        };
        let send = |value: Value| {
            let _ = sender.blocking_send(Ok(Event::default().data(value.to_string())));
        };
        if stream {
            send(chunk(json!({"role": "assistant"}), None));
        }
        let super::Model { checkpoint, engine } = &mut *model;
        let mut sent = String::new();
        let output = engine
            .generate_with(
                &tokens,
                output_limit,
                temperature,
                checkpoint.eos(),
                |ids| {
                    if stream {
                        if let Ok(decoded) = checkpoint.decode(ids) {
                            let text = decoded.trim_end_matches('\u{fffd}');
                            if let Some(suffix) = text.strip_prefix(&sent) {
                                if !suffix.is_empty() {
                                    send(chunk(json!({"content": suffix}), None));
                                    sent.push_str(suffix);
                                }
                            }
                        }
                    }
                },
            )
            .map_err(|failure| error(StatusCode::INTERNAL_SERVER_ERROR, failure.to_string()))?;
        let text = checkpoint
            .decode(&output)
            .map_err(|failure| error(StatusCode::INTERNAL_SERVER_ERROR, failure.to_string()))?;
        let finish = if output.len() == output_limit {
            "length"
        } else {
            "stop"
        };
        if stream {
            if let Some(suffix) = text.strip_prefix(&sent) {
                if !suffix.is_empty() {
                    send(chunk(json!({"content": suffix}), None));
                }
            }
            send(chunk(json!({}), Some(finish)));
            let _ = sender.blocking_send(Ok(Event::default().data("[DONE]")));
        }
        Ok(Json(json!({
            "id": id, "object": "chat.completion", "created": created, "model": model_name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
            "usage": {"prompt_tokens": tokens.len(), "completion_tokens": output.len(),
                      "total_tokens": tokens.len() + output.len()}
        })))
    });
    if let Some(error_sender) = error_sender {
        tokio::spawn(async move {
            let failure = match result.await {
                Ok(Ok(_)) => return,
                Ok(Err((_, failure))) => failure.0,
                Err(_) => {
                    error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "Inference worker failed.",
                    )
                    .1
                     .0
                }
            };
            let _ = error_sender
                .send(Ok(Event::default().data(failure.to_string())))
                .await;
        });
        return Ok(Sse::new(ReceiverStream::new(receiver)).into_response());
    }
    let completion = result.await.map_err(|_| {
        error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Inference worker failed.",
        )
    })??;
    Ok(completion.into_response())
}
