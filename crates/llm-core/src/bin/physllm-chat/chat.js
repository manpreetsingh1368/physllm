const get = id => document.getElementById(id);
const prompt = get("prompt");
const thread = get("thread");
const messages = get("messages");
let active = null;
let chats = [];
let busy = false;

async function request(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error(await response.text() || response.statusText);
  return response;
}

async function json(path, options) {
  return (await request(path, options)).json();
}

function notice(text = "", error = false) {
  const element = get("notice");
  element.textContent = text;
  element.classList.toggle("error", error);
  element.hidden = !text;
}

function toggleBusy(value) {
  busy = value;
  get("new-chat").disabled = busy;
  get("delete-chat").disabled = busy;
  get("send").disabled = busy;
  get("composer").setAttribute("aria-busy", String(busy));
  renderSidebar();
}

function renderSidebar() {
  get("chat-list").replaceChildren(...chats.map(chat => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "chat-link";
    button.textContent = chat.title;
    button.title = chat.title;
    button.disabled = busy;
    if (chat.id === active?.id) button.setAttribute("aria-current", "true");
    button.addEventListener("click", () => run(async () => {
      const selected = await json("/api/chats/" + chat.id);
      setActive(selected);
      closeSidebar();
    }));
    return button;
  }));
}

function copyButton(label, text, className = "") {
  const button = document.createElement("button");
  button.type = "button";
  button.className = className;
  button.textContent = label;
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = "Copied";
      setTimeout(() => { button.textContent = label; }, 1200);
    } catch {
      notice("Clipboard access is unavailable.", true);
    }
  });
  return button;
}

function renderReply(element, text) {
  const fragment = document.createDocumentFragment();
  const fence = String.fromCharCode(96).repeat(3);
  const sections = text.split(fence);
  for (const [index, section] of sections.entries()) {
    if (!section) continue;
    if (index % 2 === 0) {
      const prose = document.createElement("div");
      prose.className = "prose";
      prose.textContent = section.trim();
      fragment.append(prose);
    } else {
      const newline = section.indexOf("\n");
      const language = newline === -1 ? "" : section.slice(0, newline).trim();
      const code = newline === -1 ? section : section.slice(newline + 1).trimEnd();
      const block = document.createElement("div");
      block.className = "code";
      const bar = document.createElement("header");
      const name = document.createElement("span");
      name.textContent = language || "Code";
      bar.append(name, copyButton("Copy code", code));
      const pre = document.createElement("pre");
      const content = document.createElement("code");
      content.textContent = code;
      pre.append(content);
      block.append(bar, pre);
      fragment.append(block);
    }
  }
  element.replaceChildren(fragment);
}

function appendTurn(text, reply = null) {
  const user = document.createElement("div");
  user.className = "message user";
  user.textContent = text;
  const assistant = document.createElement("article");
  assistant.className = "message assistant";
  const label = document.createElement("h2");
  label.textContent = "PhysLLM";
  const content = document.createElement("div");
  if (reply === null) {
    content.textContent = "Preparing reply…";
  } else {
    renderReply(content, reply);
  }
  assistant.append(label, content);
  if (reply !== null) assistant.append(copyButton("Copy reply", reply, "copy-reply"));
  messages.append(user, assistant);
  return content;
}

function setActive(chat) {
  active = chat;
  if (chat) localStorage.setItem("physllm.activeChat", chat.id);
  else localStorage.removeItem("physllm.activeChat");
  messages.replaceChildren();
  for (const turn of chat?.turns ?? []) appendTurn(turn.user, turn.assistant);
  get("empty").hidden = Boolean(chat?.turns.length);
  get("delete-chat").hidden = !chat;
  renderSidebar();
  thread.scrollTop = thread.scrollHeight;
  notice();
}

async function refresh() {
  chats = await json("/api/chats");
  renderSidebar();
}

function closeSidebar() {
  get("sidebar").classList.remove("open");
  get("toggle-sidebar").setAttribute("aria-expanded", "false");
}

async function createChat() {
  const chat = await json("/api/chats", { method: "POST" });
  chats.unshift({ id: chat.id, title: chat.title });
  setActive(chat);
  closeSidebar();
  return chat;
}

async function run(action) {
  if (busy) return;
  toggleBusy(true);
  try { await action(); }
  catch (error) { notice(error.message, true); }
  finally { toggleBusy(false); }
}

async function streamReply(chat, text, element) {
  const response = await request("/api/chats/" + chat.id + "/messages", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  let finished = false;
  for (;;) {
    const { value, done } = await reader.read();
    pending += decoder.decode(value, { stream: !done });
    let boundary;
    while ((boundary = pending.indexOf("\n\n")) !== -1) {
      const event = pending.slice(0, boundary).split("\n");
      pending = pending.slice(boundary + 2);
      const kind = event.find(line => line.startsWith("event: "))?.slice(7);
      const data = event.find(line => line.startsWith("data: "))?.slice(6);
      if (!kind || !data) continue;
      const payload = JSON.parse(data);
      if (kind === "failed") throw new Error(payload.text);
      if (kind === "partial" || kind === "done") {
        const atBottom = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 140;
        renderReply(element, payload.text);
        if (atBottom) thread.scrollTop = thread.scrollHeight;
      }
      if (kind === "done") finished = true;
    }
    if (done) break;
  }
  if (!finished) throw new Error("Connection closed before the reply finished. Reopen the chat to check for a saved reply.");
}

get("new-chat").addEventListener("click", () => run(async () => {
  await createChat();
  prompt.focus();
}));
get("delete-chat").addEventListener("click", () => run(async () => {
  if (!active || !window.confirm("Delete this saved conversation?")) return;
  await request("/api/chats/" + active.id, { method: "DELETE" });
  setActive(null);
  await refresh();
  prompt.focus();
}));
get("toggle-sidebar").addEventListener("click", () => {
  const open = get("sidebar").classList.toggle("open");
  get("toggle-sidebar").setAttribute("aria-expanded", String(open));
});

function resizeComposer() {
  prompt.style.height = "auto";
  prompt.style.height = Math.min(prompt.scrollHeight, 160) + "px";
}

for (const button of document.querySelectorAll("[data-prompt]")) {
  button.addEventListener("click", () => {
    if (!busy) {
      prompt.value = button.dataset.prompt;
      resizeComposer();
      prompt.focus();
    }
  });
}
prompt.addEventListener("input", resizeComposer);
prompt.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!busy) get("composer").requestSubmit();
  }
});

get("composer").addEventListener("submit", event => {
  event.preventDefault();
  const text = prompt.value.trim();
  if (!text) return;
  run(async () => {
    const chat = active ?? await createChat();
    prompt.value = "";
    resizeComposer();
    get("empty").hidden = true;
    const content = appendTurn(text);
    thread.scrollTop = thread.scrollHeight;
    notice("Generating on this Mac…");
    try {
      await streamReply(chat, text, content);
      setActive(await json("/api/chats/" + chat.id));
      await refresh();
    } catch (error) {
      setActive(chat);
      if (!prompt.value) prompt.value = text;
      resizeComposer();
      throw error;
    } finally {
      prompt.focus();
    }
  });
});

run(async () => {
  const [device] = await Promise.all([json("/api/device"), refresh()]);
  get("device").textContent = device.device;
  const saved = localStorage.getItem("physllm.activeChat");
  const selected = chats.find(chat => chat.id === saved) ?? chats[0];
  if (selected) setActive(await json("/api/chats/" + selected.id));
});
