// DocuChat frontend: plain JS, no build step.
// State lives here; the server is stateless and receives recent history with each question.

const $ = (sel) => document.querySelector(sel);
const HISTORY_LIMIT = 6; // messages sent back to the server (server trims again)

const state = {
  history: [],      // [{role, content}] for completed, successful turns only
  busy: false,      // a chat answer is streaming
  uploading: false, // documents are being indexed
};

// ---------- documents ----------

async function loadDocuments() {
  const res = await fetch("/api/documents");
  const docs = await res.json();
  const list = $("#doc-list");
  list.replaceChildren(...docs.map(renderDoc));
  $("#doc-count").textContent = docs.length;
  $("#doc-empty").hidden = docs.length > 0;
}

function renderDoc(doc) {
  const li = el("li", "doc");
  const ext = doc.filename.split(".").pop().toUpperCase();
  const meta = el("div", "doc-meta");
  li.append(el("span", "doc-icon", ext), meta);
  const name = el("div", "doc-name", doc.filename);
  name.title = doc.filename;
  const pages = doc.pages === 1 ? "1 page" : `${doc.pages} pages`;
  meta.append(name, el("div", "doc-sub", `${pages} · ${doc.chunks} chunks`));

  const del = el("button", "", "✕");
  del.type = "button";
  del.title = `Remove ${doc.filename}`;
  del.setAttribute("aria-label", `Remove ${doc.filename}`);
  del.onclick = async () => {
    if (!confirm(`Remove "${doc.filename}" from the library?`)) return;
    await fetch(`/api/documents/${encodeURIComponent(doc.doc_id)}`, { method: "DELETE" });
    loadDocuments();
  };
  li.append(del);
  return li;
}

// Embedding runs on the server's CPU, so a large PDF can take 20-30 s. Show clear progress
// and lock the upload box meanwhile, so the user doesn't think it failed and upload again.
async function uploadFiles(files) {
  if (state.uploading || !files.length) return;
  state.uploading = true;
  const zone = $("#dropzone");
  const input = $("#file-input");
  const status = $("#upload-status");
  zone.classList.add("busy");
  zone.setAttribute("aria-busy", "true");
  input.disabled = true;
  const results = [];

  for (const [i, file] of files.entries()) {
    const started = Date.now();
    const label = files.length > 1 ? `${file.name} (${i + 1}/${files.length})` : file.name;
    const render = () => {
      const secs = Math.round((Date.now() - started) / 1000);
      const line = el("span", "progress");
      line.append(el("span", "spinner"), el("span", "", `Indexing ${label}… ${secs}s`));
      const hint = el("div", "muted small", "Large PDFs can take up to a minute. Please keep this tab open.");
      status.replaceChildren(line, hint);
    };
    render();
    const timer = setInterval(render, 1000);

    const form = new FormData();
    form.append("file", file);
    try {
      const res = await fetch("/api/documents", { method: "POST", body: form });
      const body = await res.json();
      if (!res.ok) throw new Error(formatError(body.detail) || `Upload failed (${res.status})`);
      const d = body.document;
      results.push(el("div", "ok", body.already_indexed
        ? `✓ ${file.name} is already in the library.`
        : `✓ Added ${file.name}: ${d.pages} page${d.pages === 1 ? "" : "s"}, ${d.chunks} chunks.`));
      await loadDocuments(); // show each document as soon as it's ready
    } catch (err) {
      results.push(el("div", "error", `✕ ${file.name}: ${err.message}`));
    } finally {
      clearInterval(timer);
    }
  }

  status.replaceChildren(...results);
  zone.classList.remove("busy");
  zone.removeAttribute("aria-busy");
  input.disabled = false;
  state.uploading = false;
}

function setupUpload() {
  const zone = $("#dropzone");
  const input = $("#file-input");
  input.onchange = () => { uploadFiles([...input.files]); input.value = ""; };
  zone.onkeydown = (e) => {
    if ((e.key === "Enter" || e.key === " ") && !state.uploading) { e.preventDefault(); input.click(); }
  };
  ["dragenter", "dragover"].forEach((t) => zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.add("dragover"); }));
  ["dragleave", "drop"].forEach((t) => zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.remove("dragover"); }));
  zone.addEventListener("drop", (e) => uploadFiles([...e.dataTransfer.files]));
}

// ---------- chat ----------

async function ask(question) {
  if (state.busy || !question.trim()) return;
  state.busy = true;
  $("#send").disabled = true;
  $("#welcome")?.remove();

  addMessage("user", question);
  const { wrap, bubble } = addMessage("assistant", "");
  bubble.innerHTML = '<span class="typing"><i></i><i></i><i></i></span>';

  let text = "";
  let sources = [];
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history: state.history.slice(-HISTORY_LIMIT) }),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(formatError(body.detail) || `Request failed (${res.status})`);
    }

    for await (const event of readSSE(res)) {
      if (event.type === "sources") {
        sources = event.sources;
        wrap.sources = sources;
        showSources(wrap, []);
      } else if (event.type === "token") {
        text += event.text;
        bubble.innerHTML = renderMarkdown(text, sources.length);
      } else if (event.type === "done") {
        bubble.innerHTML = renderMarkdown(event.answer, sources.length);
        if (!event.grounded) bubble.append(el("span", "badge", "No matching passages"));
        wrap.cited = event.cited;
        showSources(wrap, event.cited, true);
        state.history.push({ role: "user", content: question }, { role: "assistant", content: event.answer });
      } else if (event.type === "error") {
        throw new Error(event.message);
      }
    }
  } catch (err) {
    wrap.classList.add("error");
    bubble.textContent = err.message;
  } finally {
    state.busy = false;
    $("#send").disabled = false;
    scrollToBottom();
  }
}

// Parse a fetch() body as Server-Sent Events (EventSource only supports GET).
async function* readSSE(res) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buffer.indexOf("\n\n")) >= 0) {
      const chunk = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      const data = chunk.split("\n").filter((l) => l.startsWith("data: ")).map((l) => l.slice(6)).join("\n");
      if (data) yield JSON.parse(data);
    }
  }
}

function addMessage(role, text) {
  const wrap = el("div", `msg ${role}`);
  const bubble = el("div", "bubble", text);
  wrap.append(bubble);
  if (role === "assistant") {
    wrap.onclick = (e) => {
      if (wrap.sources) showSources(wrap, wrap.cited || [], wrap.cited !== undefined);
      const cite = e.target.closest("button.cite");
      if (cite) flashSource(Number(cite.dataset.id));
    };
  }
  $("#messages").append(wrap);
  scrollToBottom();
  return { wrap, bubble };
}

function scrollToBottom() {
  const m = $("#messages");
  m.scrollTop = m.scrollHeight;
}

// ---------- sources panel ----------

// The retriever always sends the top 5 passages to the model, but the answer usually cites
// only some of them. Show the cited ones first, and tuck the rest away so it's clear
// which passages the answer is actually based on.
function showSources(wrap, cited, answered = false) {
  document.querySelectorAll(".msg.selected").forEach((m) => m.classList.remove("selected"));
  wrap.classList.add("selected");
  const container = $("#sources-list");
  const sources = wrap.sources || [];
  $("#sources-hint").hidden = sources.length > 0;
  if (!sources.length) { container.replaceChildren(); return; }

  if (!answered) {
    container.replaceChildren(
      el("p", "sources-caption", `${sources.length} passages retrieved. Writing the answer…`),
      sourceList(sources, false),
    );
    return;
  }

  const used = cited.map((id) => sources.find((s) => s.id === id)).filter(Boolean);
  const unused = sources.filter((s) => !cited.includes(s.id));
  const parts = [];
  if (used.length) {
    parts.push(el("p", "sources-caption", `Used in this answer (${used.length})`), sourceList(used, true));
  } else {
    parts.push(el("p", "sources-caption", "The answer didn't cite any passage."));
  }
  if (unused.length) {
    const more = el("details", "sources-more");
    more.append(
      el("summary", "", `Also retrieved, not used in the answer (${unused.length})`),
      sourceList(unused, false),
    );
    parts.push(more);
  }
  container.replaceChildren(...parts);
}

function sourceList(sources, cited) {
  const ol = el("ol", "sources-group");
  ol.append(...sources.map((s) => renderSource(s, cited)));
  return ol;
}

function renderSource(s, isCited) {
  const li = el("li", `source${isCited ? " cited" : ""}`);
  li.id = `source-${s.id}`;
  const head = el("div", "source-head");
  head.append(
    el("span", "cite", String(s.id)),
    Object.assign(el("span", "source-file", s.filename), { title: s.filename }),
  );
  const page = el("span", "pill pill-page", `Page ${s.page}`);
  page.title = `Found on page ${s.page} of ${s.filename}`;
  head.append(page);
  if (s.similarity !== null) {
    // Colour by strength so it's readable at a glance (thresholds match the bge model's score range)
    const level = s.similarity >= 0.7 ? "high" : s.similarity >= 0.55 ? "mid" : "low";
    const score = el("span", `pill pill-score ${level}`, `Match ${s.similarity.toFixed(2)}`);
    score.title = "Similarity between this passage and your question (0–1, higher = closer in meaning)";
    head.append(score);
  }
  const text = el("div", "source-text", s.text);
  const toggle = el("button", "source-toggle", "Show more");
  toggle.type = "button";
  toggle.onclick = () => {
    li.classList.toggle("expanded");
    toggle.textContent = li.classList.contains("expanded") ? "Show less" : "Show more";
  };
  li.append(head, text, toggle);
  return li;
}

function flashSource(id) {
  const node = document.getElementById(`source-${id}`);
  if (!node) return;
  const details = node.closest("details");
  if (details) details.open = true;
  $("#sources-panel").classList.add("open");
  node.scrollIntoView({ behavior: "smooth", block: "nearest" });
  node.classList.add("flash");
  setTimeout(() => node.classList.remove("flash"), 1200);
}

// ---------- rendering helpers ----------

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// Minimal Markdown: paragraphs, bullet/numbered lists, **bold**, *italic*, `code`, citations.
// HTML is escaped first, so model output can never inject markup.
function renderMarkdown(md, numSources) {
  const inline = (s) =>
    escapeHtml(s)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>")
      .replace(/_\(([^)]+)\)_/g, "<em>($1)</em>")
      .replace(/\[(\d+)\]/g, (m, n) =>
        Number(n) >= 1 && Number(n) <= numSources
          ? `<button type="button" class="cite" data-id="${n}" title="Show source ${n}">${n}</button>`
          : m);

  const out = [];
  let list = null;
  const closeList = () => { if (list) { out.push(`</${list}>`); list = null; } };

  for (const raw of md.split("\n")) {
    const line = raw.trimEnd();
    const bullet = line.match(/^\s*[-*•]\s+(.*)$/);
    const numbered = line.match(/^\s*\d+[.)]\s+(.*)$/);
    const heading = line.match(/^#{1,6}\s+(.*)$/);
    if (bullet || numbered) {
      const type = bullet ? "ul" : "ol";
      if (list !== type) { closeList(); out.push(`<${type}>`); list = type; }
      out.push(`<li>${inline((bullet || numbered)[1])}</li>`);
    } else if (!line.trim()) {
      closeList();
    } else {
      closeList();
      out.push(heading ? `<p><strong>${inline(heading[1])}</strong></p>` : `<p>${inline(line)}</p>`);
    }
  }
  closeList();
  return out.join("");
}

function formatError(detail) {
  if (!detail) return "";
  if (typeof detail === "string") return detail;
  return detail.map((d) => d.msg).join("; ");
}

// ---------- wiring ----------

function setupChat() {
  const form = $("#chat-form");
  const input = $("#question");
  form.onsubmit = (e) => {
    e.preventDefault();
    const q = input.value;
    input.value = "";
    input.style.height = "auto";
    ask(q);
  };
  input.onkeydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
  };
  input.oninput = () => { input.style.height = "auto"; input.style.height = `${input.scrollHeight}px`; };

  document.querySelectorAll(".chip").forEach((chip) => (chip.onclick = () => ask(chip.textContent)));
  const welcome = $("#welcome").cloneNode(true);
  $("#new-chat").onclick = () => {
    if (state.busy) return;
    state.history = [];
    const fresh = welcome.cloneNode(true);
    fresh.querySelectorAll(".chip").forEach((chip) => (chip.onclick = () => ask(chip.textContent)));
    $("#messages").replaceChildren(fresh);
    $("#sources-list").replaceChildren();
    $("#sources-hint").hidden = false;
  };
  $("#close-sources").onclick = () => $("#sources-panel").classList.remove("open");
}

setupUpload();
setupChat();
loadDocuments();
