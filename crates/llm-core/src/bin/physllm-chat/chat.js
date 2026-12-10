const get = id => document.getElementById(id);
const prompt = get("prompt");
const thread = get("thread");
const messages = get("messages");
let active = null;
let chats = [];
let busy = false;
let files = [];
let limits;
const picker = get("source-picker");
const queries = get("queries");
const searchOptions = get("search-options");

function renderFiles() {
  const list = get("draft-files");
  list.hidden = files.length === 0;
  list.replaceChildren(...files.map((file, index) => {
    const item = document.createElement("li");
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Remove";
    remove.disabled = busy;
    remove.setAttribute("aria-label", "Remove " + file.name);
    remove.addEventListener("click", () => {
      files.splice(index, 1);
      renderFiles();
    });
    item.append(file.name, remove);
    return item;
  }));
}

get("attach").addEventListener("click", () => picker.click());
picker.addEventListener("change", () => {
  const selected = Array.from(picker.files);
  picker.value = "";
  if (selected.length === 0) return;
  run(async () => {
    const total = files.reduce((sum, file) => sum + file.bytes, 0)
      + selected.reduce((sum, file) => sum + file.size, 0);
    if (files.length + selected.length > limits.maxFiles || total > limits.maxFileBytes) {
      throw new Error(`Attach up to ${limits.maxFiles} files totaling ${limits.maxFileBytes} bytes.`);
    }
    const additions = await Promise.all(selected.map(async file => {
      let text;
      try {
        text = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
      } catch {
        throw new Error(file.name + " could not be read as UTF-8 text.");
      }
      if (text.includes("\0")) throw new Error(file.name + " is not a text file.");
      return { name: file.name, text, bytes: file.size };
    }));
    files.push(...additions);
    notice();
  });
});

get("toggle-search").addEventListener("click", () => {
  searchOptions.hidden = !searchOptions.hidden;
  get("toggle-search").setAttribute("aria-expanded", String(!searchOptions.hidden));
  if (!searchOptions.hidden) queries.focus();
});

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
  get("attach").disabled = busy || !limits;
  get("toggle-search").disabled = busy;
  queries.disabled = busy;
  renderFiles();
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

function downloadButton(text, language) {
  const extensions = {
    bash: "sh", c: "c", cpp: "cpp", css: "css", diff: "patch", go: "go", html: "html",
    java: "java", javascript: "js", json: "json", python: "py", rust: "rs",
    sql: "sql", typescript: "ts", yaml: "yaml"
  };
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = "Download";
  button.addEventListener("click", () => {
    const url = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "snippet." + (Object.hasOwn(extensions, language) ? extensions[language] : "txt");
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  return button;
}

function sourceLink(source, label) {
  try {
    const url = new URL(source?.url);
    if (!["https:", "http:"].includes(url.protocol)) return null;
    const link = document.createElement("a");
    link.href = url.href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = label || source.title || url.hostname;
    if (label) link.title = source.title || url.hostname;
    return link;
  } catch {
    return null;
  }
}

function renderReply(element, text, sources = []) {
  const fragment = document.createDocumentFragment();
  const fence = String.fromCharCode(96).repeat(3);
  const sections = text.split(fence);
  for (const [index, section] of sections.entries()) {
    if (!section) continue;
    if (index % 2 === 0) {
      const prose = document.createElement("div");
      prose.className = "prose";
      for (const part of section.trim().split(/(\[\d+\])/g)) {
        const reference = /^\[(\d+)\]$/.exec(part);
        const link = reference && sourceLink(sources[Number(reference[1]) - 1], part);
        prose.append(link || part);
      }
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
      const actions = document.createElement("div");
      actions.append(copyButton("Copy code", code), downloadButton(code, language));
      bar.append(name, actions);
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

function appendTurn(text, reply = null, attachments = [], sources = []) {
  const user = document.createElement("div");
  user.className = "message user";
  user.textContent = text;
  for (const file of attachments) {
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = file.name;
    const preview = document.createElement("pre");
    preview.textContent = file.text;
    details.append(summary, preview);
    user.append(details);
  }
  const assistant = document.createElement("article");
  assistant.className = "message assistant";
  const label = document.createElement("h2");
  label.textContent = "PhysLLM";
  const content = document.createElement("div");
  if (reply === null) {
    content.textContent = "Preparing reply…";
  } else {
    renderReply(content, reply, sources);
  }
  assistant.append(label, content);
  if (reply !== null) assistant.append(copyButton("Copy reply", reply, "copy-reply"));
  if (sources.length) {
    const list = document.createElement("ol");
    list.className = "sources";
    list.setAttribute("aria-label", "Web sources");
    const heading = document.createElement("h3");
    heading.textContent = "Sources";
    for (const source of sources) {
      const item = document.createElement("li");
      item.append(sourceLink(source) || source.title || "Source unavailable");
      list.append(item);
    }
    assistant.append(heading, list);
  }
  messages.append(user, assistant);
  return content;
}

function setActive(chat) {
  active = chat;
  if (chat) localStorage.setItem("physllm.activeChat", chat.id);
  else localStorage.removeItem("physllm.activeChat");
  messages.replaceChildren();
  for (const turn of chat?.turns ?? []) appendTurn(turn.user, turn.assistant, turn.files, turn.sources);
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

async function streamReply(chat, text, files, research, element) {
  const response = await request("/api/chats/" + chat.id + "/messages", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, files, queries: research }),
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
  const research = searchOptions.hidden ? [] : [...new Set(queries.value.split("\n").map(line => line.trim()).filter(Boolean))];
  if (!searchOptions.hidden && (research.length === 0 || research.length > 3)) {
    notice("Enter one to three search queries.", true);
    queries.focus();
    return;
  }
  run(async () => {
    const chat = active ?? await createChat();
    prompt.value = "";
    resizeComposer();
    get("empty").hidden = true;
    const content = appendTurn(text, null, files);
    thread.scrollTop = thread.scrollHeight;
    notice(research.length ? "Searching the web and preparing a reply…" : "Generating reply…");
    try {
      await streamReply(chat, text, files.map(({ name, text }) => ({ name, text })), research, content);
      files = [];
      queries.value = "";
      searchOptions.hidden = true;
      get("toggle-search").setAttribute("aria-expanded", "false");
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
  limits = device;
  get("device").textContent = device.device;
  get("model").textContent = device.model;
  const saved = localStorage.getItem("physllm.activeChat");
  const selected = chats.find(chat => chat.id === saved) ?? chats[0];
  if (selected) setActive(await json("/api/chats/" + selected.id));
});
