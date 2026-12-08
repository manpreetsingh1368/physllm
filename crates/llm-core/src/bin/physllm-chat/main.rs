use anyhow::{bail, ensure, Context};
use axum::{
    extract::{DefaultBodyLimit, Path, State},
    http::{header, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        Html, IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use llm_core::{local_model::LocalCheckpoint, InferenceEngine};
use serde::{Deserialize, Serialize};
use std::{
    convert::Infallible,
    fs,
    io::{ErrorKind, Write},
    path::PathBuf,
    sync::{Arc, Mutex},
};
use tokio::sync::{mpsc, Semaphore};
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

const CONTEXT: usize = 2048;
const REPLY_LIMIT: usize = 384;

#[derive(Clone, Serialize, Deserialize)]
struct Turn {
    user: String,
    assistant: String,
}

#[derive(Clone, Serialize, Deserialize)]
struct Chat {
    id: Uuid,
    title: String,
    turns: Vec<Turn>,
}

#[derive(Serialize)]
struct ChatSummary {
    id: Uuid,
    title: String,
}

struct Store {
    path: PathBuf,
    chats: Vec<Chat>,
}

impl Store {
    fn open(path: PathBuf) -> anyhow::Result<Self> {
        let chats = match fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes).context("could not read saved chats")?,
            Err(error) if error.kind() == ErrorKind::NotFound => Vec::new(),
            Err(error) => return Err(error.into()),
        };
        Ok(Self { path, chats })
    }

    fn save(&mut self, chats: Vec<Chat>) -> anyhow::Result<()> {
        if let Some(parent) = self
            .path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
        {
            fs::create_dir_all(parent)?;
        }
        let temporary = self.path.with_extension(format!("{}.tmp", Uuid::new_v4()));
        let result: anyhow::Result<()> = (|| {
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)?;
            serde_json::to_writer(&mut file, &chats)?;
            file.flush()?;
            file.sync_all()?;
            fs::rename(&temporary, &self.path)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(temporary);
        }
        result?;
        self.chats = chats;
        Ok(())
    }
}

struct Model {
    checkpoint: LocalCheckpoint,
    engine: InferenceEngine,
}

impl Model {
    fn prompt(&self, chat: &Chat, message: &str) -> anyhow::Result<Vec<u32>> {
        let mut turns = &chat.turns[chat.turns.len().saturating_sub(24)..];
        loop {
            let messages = turns
                .iter()
                .flat_map(|turn| {
                    [
                        ("user", turn.user.as_str()),
                        ("assistant", turn.assistant.as_str()),
                    ]
                })
                .chain([("user", message)]);
            let tokens = self.checkpoint.encode_chat(messages)?;
            if tokens.len() + REPLY_LIMIT <= self.engine.config.max_seq_len {
                return Ok(tokens);
            }
            let Some((_, rest)) = turns.split_first() else {
                bail!("This message is too long for the model context. Shorten it and try again.");
            };
            turns = rest;
        }
    }
}

struct App {
    model: Mutex<Model>,
    store: Mutex<Store>,
    generation: Arc<Semaphore>,
    device: String,
}

type Shared = Arc<App>;
type HttpError = (StatusCode, String);

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let directory = std::env::var("PHYSLLM_CHAT_MODEL")
        .unwrap_or_else(|_| "models/Qwen2.5-Coder-0.5B-Instruct".into());
    let port: u16 = std::env::var("PHYSLLM_CHAT_PORT")
        .unwrap_or_else(|_| "3780".into())
        .parse()
        .context("invalid PHYSLLM_CHAT_PORT")?;
    let path = std::env::var_os("PHYSLLM_CHAT_STORE")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(".physllm/chats.json"));

    let listener =
        tokio::net::TcpListener::bind(std::net::SocketAddr::from(([127, 0, 0, 1], port))).await?;
    let store = Store::open(path)?;
    let checkpoint = LocalCheckpoint::open(&directory)?;
    ensure!(
        checkpoint.is_qwen(),
        "the chat demo requires a Qwen2 instruct checkpoint"
    );
    let engine = checkpoint.load(CONTEXT.min(checkpoint.context_limit()))?;
    let device = engine.device.props.name.clone();
    let app = Arc::new(App {
        model: Mutex::new(Model { checkpoint, engine }),
        store: Mutex::new(store),
        generation: Arc::new(Semaphore::new(1)),
        device,
    });
    let router = Router::new()
        .route("/", get(|| async { Html(include_str!("index.html")) }))
        .route(
            "/style.css",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/css; charset=utf-8")],
                    include_str!("style.css"),
                )
            }),
        )
        .route(
            "/chat.js",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
                    include_str!("chat.js"),
                )
            }),
        )
        .route(
            "/api/device",
            get(|State(app): State<Shared>| async move {
                Json(serde_json::json!({ "device": app.device }))
            }),
        )
        .route("/api/chats", get(list_chats).post(create_chat))
        .route("/api/chats/:id", get(get_chat).delete(delete_chat))
        .route("/api/chats/:id/messages", post(send_message))
        .layer(DefaultBodyLimit::max(24 * 1024))
        .with_state(app);

    println!("PhysLLM Chat is ready at http://{}", listener.local_addr()?);
    axum::serve(listener, router).await?;
    Ok(())
}

async fn list_chats(State(app): State<Shared>) -> Json<Vec<ChatSummary>> {
    Json(
        app.store
            .lock()
            .unwrap()
            .chats
            .iter()
            .rev()
            .map(|chat| ChatSummary {
                id: chat.id,
                title: chat.title.clone(),
            })
            .collect(),
    )
}

async fn get_chat(
    State(app): State<Shared>,
    Path(id): Path<Uuid>,
) -> Result<Json<Chat>, HttpError> {
    app.store
        .lock()
        .unwrap()
        .chats
        .iter()
        .find(|chat| chat.id == id)
        .cloned()
        .map(Json)
        .ok_or_else(missing_chat)
}

async fn create_chat(State(app): State<Shared>) -> Result<Json<Chat>, HttpError> {
    let chat = Chat {
        id: Uuid::new_v4(),
        title: "New chat".into(),
        turns: Vec::new(),
    };
    let mut store = app.store.lock().unwrap();
    let mut chats = store.chats.clone();
    chats.push(chat.clone());
    store.save(chats).map_err(save_error)?;
    Ok(Json(chat))
}

async fn delete_chat(
    State(app): State<Shared>,
    Path(id): Path<Uuid>,
) -> Result<StatusCode, HttpError> {
    let _permit = app.generation.try_acquire().map_err(|_| busy())?;
    let mut store = app.store.lock().unwrap();
    let mut chats = store.chats.clone();
    let index = chats
        .iter()
        .position(|chat| chat.id == id)
        .ok_or_else(missing_chat)?;
    chats.remove(index);
    store.save(chats).map_err(save_error)?;
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Deserialize)]
struct Message {
    text: String,
}

fn sse_event(kind: &'static str, text: &str) -> Result<Event, Infallible> {
    Ok(Event::default()
        .event(kind)
        .data(serde_json::json!({ "text": text }).to_string()))
}

async fn send_message(
    State(app): State<Shared>,
    Path(id): Path<Uuid>,
    Json(message): Json<Message>,
) -> Result<Response, HttpError> {
    let message = message.text.trim().to_owned();
    if message.is_empty() || message.len() > 16_000 {
        return Err((
            StatusCode::BAD_REQUEST,
            "Enter a message between 1 and 16,000 UTF-8 bytes.".into(),
        ));
    }
    let permit = app
        .generation
        .clone()
        .try_acquire_owned()
        .map_err(|_| busy())?;
    let Json(chat) = get_chat(State(app.clone()), Path(id)).await?;
    let (sender, receiver) = mpsc::channel(8);
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let outcome = generate_turn(&app, chat, message, &sender);
        if let Err(error) = outcome {
            let _ = sender.blocking_send(sse_event("failed", &error.to_string()));
        }
    });

    Ok(Sse::new(ReceiverStream::new(receiver))
        .keep_alive(KeepAlive::default())
        .into_response())
}

fn generate_turn(
    app: &App,
    mut chat: Chat,
    message: String,
    sender: &mpsc::Sender<Result<Event, Infallible>>,
) -> anyhow::Result<()> {
    let mut model = app.model.lock().unwrap();
    let tokens = model.prompt(&chat, &message)?;
    let Model { checkpoint, engine } = &mut *model;
    let output = engine.generate_with(&tokens, REPLY_LIMIT, 0.0, checkpoint.eos(), |ids| {
        if let Ok(text) = checkpoint.decode(ids) {
            let _ = sender.try_send(sse_event("partial", &text));
        }
    })?;
    let assistant = checkpoint.decode(&output)?;
    ensure!(
        !assistant.trim().is_empty(),
        "The model returned an empty reply. Try rephrasing."
    );
    if chat.turns.is_empty() {
        chat.title = message
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(54)
            .collect();
    }
    chat.turns.push(Turn {
        user: message,
        assistant: assistant.clone(),
    });
    let mut store = app.store.lock().unwrap();
    let mut chats = store.chats.clone();
    let index = chats
        .iter()
        .position(|saved| saved.id == chat.id)
        .context("Chat no longer exists")?;
    chats.remove(index);
    chats.push(chat);
    store.save(chats).context("Could not save the reply")?;
    drop(store);
    let _ = sender.blocking_send(sse_event("done", &assistant));
    Ok(())
}

fn busy() -> HttpError {
    (StatusCode::CONFLICT, "A reply is already running.".into())
}
fn missing_chat() -> HttpError {
    (StatusCode::NOT_FOUND, "Chat not found.".into())
}
fn save_error(error: anyhow::Error) -> HttpError {
    eprintln!("{error:#}");
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        "Could not save the chat.".into(),
    )
}
