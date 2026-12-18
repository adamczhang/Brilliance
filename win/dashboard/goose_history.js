import { json, dashboardMount, modelTitle } from "./dashboard.js";

const base = "/api/goose/history";
const fileLimit = 48 * 1024 * 1024;
const el = (id) => document.getElementById(id);

// A chat's last activity: the time today, else the date and time (short: today's time, else the date).
function when(ms, short = false) {
  if (typeof ms !== "number") return "";
  const date = new Date(ms);
  const today = date.toDateString() === new Date().toDateString();
  const time = date.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  if (today) return time;
  const day = date.toLocaleDateString([], { month: "short", day: "numeric" });
  return short ? day : `${day}, ${time}`;
}

function node(parent, tag, text = "", className = "") {
  const item = document.createElement(tag);
  item.textContent = text;
  if (className) item.className = className;
  parent.append(item);
  return item;
}

function button(parent, label, callback) {
  const item = node(parent, "button", label, "secondary");
  item.type = "button";
  item.addEventListener("click", callback);
  return item;
}

function url(path, args) {
  return base + path + "?" + new URLSearchParams(args);
}

function selectionText(preview) {
  const messages = preview.messages === 1 ? "1 message" : preview.messages + " messages";
  const context = preview.resumable ? "Resumable Goose context" : "Transcript only. Continue with fresh context.";
  const media = preview.mediaBytes ?
    (preview.images + " images, " + preview.media + " audio/video files") : "No image, audio or video bytes.";
  const tools = preview.tools ? " Includes historical tool content as text." : "";
  const hidden = preview.hiddenContext ? " Includes hidden Goose context, such as compaction summaries." : "";
  return messages + ". " + context + " " + media + tools + hidden;
}

function previewSummary(parent, preview) {
  parent.replaceChildren();
  node(parent, "strong", preview.title);
  node(parent, "p", selectionText(preview));
  for (const sample of preview.samples) {
    if (sample.text) {
      const row = node(parent, "p", "", "transfer-sample");
      node(row, "strong", sample.role === "user" ? "You" : "Goose");
      node(row, "span", sample.text);
    }
  }
}

function downloadTranscript(result) {
  const type = result.filename.endsWith(".md") ? "text/markdown" : "application/json";
  const address = URL.createObjectURL(new Blob([result.content], { type: type + ";charset=utf-8" }));
  const link = node(document.body, "a");
  link.href = address;
  link.download = result.filename;
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(address), 1000);
}

export function createHistory({ showSaved, openHistory, historyStatus, refreshChat, showFound }) {
  const dialog = el("history");
  const search = el("history-search");
  const list = el("history-list");
  const recent = dashboardMount("recent");
  const actions = el("sandbox-history-actions");
  const title = node(actions, "strong", "", "sandbox-title");
  const renameActive = button(actions, "Rename", () => {
    const first = active.messages.find((message) => message.role === "user")?.text;
    void rename(active.session, active.title || first?.split("\n")[0]?.slice(0, 100) || "New chat", refreshChat);
  });
  const find = button(actions, "Find in chat", () => {
    finder.hidden = !finder.hidden;
    if (finder.hidden) clearFind();
    else findInput.focus();
  });
  const finder = el("sandbox-find");
  const findInput = el("sandbox-find-query");
  const findStatus = el("sandbox-find-status");
  const findPrev = button(finder, "Previous", () => void findMessage(findIndex - 1));
  const findNext = button(finder, "Next", () => void findMessage(findIndex + 1));
  const findClose = button(finder, "Close", () => { finder.hidden = true; clearFind(); find.focus(); });
  findClose.setAttribute("aria-label", "Close find in chat");
  let active = null;
  let findIndex = 0;
  let findRequest = 0;
  let historyRequest = 0;
  let recentRequest = 0;
  let recentFingerprint = "";
  let searchTimer;
  let findTimer;
  let selected = null;

  function clearFind() {
    clearTimeout(findTimer);
    findIndex = 0;
    findRequest++;
    findInput.value = "";
    findStatus.textContent = "";
    findPrev.disabled = findNext.disabled = true;
    showFound(null);
  }

  async function findMessage(index) {
    clearTimeout(findTimer);
    const request = ++findRequest;
    if (!active?.session || !findInput.value.trim()) {
      showFound(null);
      findStatus.textContent = "";
      findPrev.disabled = findNext.disabled = true;
      return;
    }
    try {
      const result = await json(url("/find", {
        id: active.session, query: findInput.value, selection: index,
      }));
      if (request !== findRequest || finder.hidden) return;
      showFound(result.anchor ? result : null);
      findIndex = result.selection ?? 0;
      findStatus.textContent = result.count ? (findIndex + 1) + " of " + result.count + " matches" :
        "No matching messages.";
      findPrev.disabled = findNext.disabled = result.count < 2;
    } catch (error) {
      if (request === findRequest) findStatus.textContent = error.message;
    }
  }

  findInput.addEventListener("input", () => {
    clearTimeout(findTimer);
    findIndex = 0;
    findRequest++;
    findTimer = setTimeout(() => void findMessage(0), 180);
  });
  findInput.addEventListener("keydown", (event) => {
    if (event.key !== "Enter") return;
    event.preventDefault();
    void findMessage(findIndex + (event.shiftKey ? -1 : 1));
  });

  async function refreshList() {
    const request = ++historyRequest;
    const query = search.value.trim();
    try {
      const { sessions, days, limit } = await json(url("", { query }));
      if (request !== historyRequest || !dialog.open) return;
      el("history-policy").textContent =
        "Up to " + limit + " chats stay on this PC for " + days + " days after their latest activity. Deleting a chat keeps its working files.";
      list.replaceChildren();
      historyStatus(sessions.length ? "" : query ? "No saved chats match." : "No saved chats yet.");
      for (const session of sessions) {
        const row = node(list, "button", "", "catalog-row");
        row.type = "button";
        row.dataset.chat = session.id;
        row.setAttribute("aria-pressed", String(selected?.id === session.id));
        node(row, "strong", session.title);
        const detail = [modelTitle(session.model), when(session.updated)];
        if (session.matches) detail.push(session.matches + (session.matches === 1 ? " matching message" : " matching messages"));
        node(row, "small", detail.filter(Boolean).join(" · "));
        if (session.snippet) node(row, "small", session.snippet, "history-snippet");
        row.addEventListener("click", () => void showSaved(session.id, { anchor: session.anchor }));
      }
    } catch (error) {
      if (request === historyRequest && dialog.open) historyStatus(error.message, true);
    }
  }

  search.addEventListener("input", () => {
    clearTimeout(searchTimer);
    historyRequest++;
    searchTimer = setTimeout(() => void refreshList(), 180);
  });
  dialog.addEventListener("close", () => {
    if (dialog.open) return;
    clearTimeout(searchTimer);
    historyRequest++;
    list.replaceChildren();
  });

  async function refreshRecent() {
    const request = ++recentRequest;
    try {
      const { sessions } = await json(url("", { recent: "1" }));
      if (request !== recentRequest) return;
      const fingerprint = JSON.stringify([active?.session, sessions, sessions.map((session) => modelTitle(session.model))]);
      if (fingerprint === recentFingerprint) return;
      recentFingerprint = fingerprint;
      recent.replaceChildren();
      recent.hidden = !sessions.length;
      if (!sessions.length) return;
      node(recent, "span", "Recent chats", "hint");
      for (const session of sessions) {
        // The time first, so a cut-off title keeps it (the model is in the tooltip): it tells apart chats that
        // start with the same words.
        const row = button(recent, "", () => void openHistory(session.id));
        node(row, "small", when(session.updated, true), "recent-time");
        row.append(" " + session.title);
        row.title = [session.title, modelTitle(session.model), when(session.updated)].filter(Boolean).join(" · ");
        if (session.id === active?.session) row.setAttribute("aria-current", "true");
      }
    } catch {
      // History itself reports failures when opened.
    }
  }

  const renameDialog = el("history-rename");
  const renameForm = el("history-rename-form");
  const titleInput = el("history-rename-value");
  const renameStatus = el("history-rename-status");
  const renameSave = el("history-rename-save");
  let pendingRename;
  async function rename(id, value, after) {
    pendingRename = { id, after };
    titleInput.value = value;
    renameStatus.textContent = "";
    renameDialog.showModal();
    titleInput.select();
  }
  el("history-rename-close").addEventListener("click", () => renameDialog.close());
  renameForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (renameSave.disabled || !pendingRename) return;
    const target = pendingRename;
    renameSave.disabled = true;
    try {
      const result = await json(base + "/rename", { id: target.id, title: titleInput.value });
      if (pendingRename === target && renameDialog.open) renameDialog.close();
      await target.after(result);
      void refreshRecent();
    } catch (error) {
      if (pendingRename === target) renameStatus.textContent = error.message;
    } finally {
      renameSave.disabled = false;
    }
  });
  el("rename-saved-chat").addEventListener("click", () => {
    if (!selected) return;
    void rename(selected.id, selected.title, async ({ id }) => {
      await refreshList();
      if (selected?.id === id) await showSaved(id, { start: selected.start });
      await refreshChat();
    });
  });

  const transfer = el("history-transfer");
  const transferForm = el("history-transfer-form");
  const exportFormat = el("history-export-format");
  const exportChoice = el("history-export-choice");
  const includeMedia = el("history-include-media");
  const mediaChoice = el("history-media-choice");
  const transferStatus = el("history-transfer-status");
  const previewHost = el("history-transfer-preview");
  const review = el("history-transfer-review");
  const confirm = el("history-transfer-confirm");
  const filePicker = el("history-import-file");
  let transferInput;
  let reviewed;
  let transferRequest = 0;

  function resetReview() {
    transferRequest++;
    reviewed = null;
    review.disabled = false;
    confirm.disabled = false;
    confirm.hidden = true;
    previewHost.replaceChildren();
    transferStatus.textContent = "";
  }

  function startTransfer(input, heading) {
    transferInput = input;
    resetReview();
    el("history-transfer-title").textContent = heading;
    exportChoice.hidden = !input.id;
    mediaChoice.hidden = input.format === "markdown";
    includeMedia.checked = false;
    transfer.showModal();
  }

  button(el("history-transfer-actions"), "Import transcript", () => filePicker.click());
  filePicker.addEventListener("change", async () => {
    const [file] = filePicker.files;
    filePicker.value = "";
    if (!file) return;
    const format = /\.json$/i.test(file.name) ? "json" : /\.(md|markdown)$/i.test(file.name) ? "markdown" : "";
    if (!format || file.size > fileLimit) {
      historyStatus("Choose a JSON or Markdown file of 48 MiB or less.", true);
      return;
    }
    try {
      const content = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
      if (dialog.open) startTransfer({ format, content }, "Import transcript");
    } catch {
      historyStatus("Save the transcript as UTF-8 and try again.", true);
    }
  });
  el("export-saved-chat").addEventListener("click", () => {
    if (!selected) return;
    exportFormat.value = "brilliance";
    exportFormat.querySelector('[value="goose"]').disabled = !selected.resumable;
    startTransfer({ id: selected.id }, "Export transcript");
  });
  exportFormat.addEventListener("change", () => {
    mediaChoice.hidden = exportFormat.value === "markdown";
    resetReview();
  });
  includeMedia.addEventListener("change", resetReview);
  el("history-transfer-close").addEventListener("click", () => transfer.close());
  transfer.addEventListener("close", () => { transferInput = null; resetReview(); });

  transferForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!transferInput || review.disabled) return;
    const request = ++transferRequest;
    const exporting = Boolean(transferInput.id);
    const format = exporting ? exportFormat.value : transferInput.format;
    const payload = { ...transferInput, format, includeMedia: !mediaChoice.hidden && includeMedia.checked };
    review.disabled = true;
    confirm.hidden = true;
    transferStatus.textContent = "Preparing transcript preview…";
    try {
      const result = await json(base + (exporting ? "/export" : "/import-preview"), payload, 60_000);
      if (request !== transferRequest) return;
      reviewed = { result, payload };
      previewSummary(previewHost, exporting ? result.preview : result);
      transferStatus.textContent = exporting ?
        "Review before sharing. Transcript and tool text can contain private information." : "";
      confirm.textContent = exporting ? "Save file" : "Import chat";
      confirm.hidden = false;
    } catch (error) {
      if (request === transferRequest) transferStatus.textContent = error.message;
    } finally {
      if (request === transferRequest) review.disabled = false;
    }
  });

  confirm.addEventListener("click", async () => {
    if (!reviewed || confirm.disabled) return;
    const { result, payload } = reviewed;
    if (payload.id) {
      downloadTranscript(result);
      transfer.close();
      return;
    }
    const request = ++transferRequest;
    confirm.disabled = review.disabled = exportFormat.disabled = includeMedia.disabled = true;
    try {
      const imported = await json(base + "/import", { ...payload, fingerprint: result.fingerprint }, 90_000);
      if (request === transferRequest) {
        transfer.close();
        await refreshList();
        await showSaved(imported.id);
      }
      void refreshRecent();
    } catch (error) {
      if (request === transferRequest) transferStatus.textContent = error.message;
    } finally {
      exportFormat.disabled = includeMedia.disabled = false;
      if (request === transferRequest) confirm.disabled = review.disabled = false;
    }
  });

  const pageControls = el("history-page");
  function select(chat) {
    selected = chat;
    pageControls.replaceChildren();
    if (!chat) return;
    for (const [direction, label] of [["earlier", "Earlier messages"], ["later", "Later messages"]]) {
      if (chat[direction] !== null) {
        button(pageControls, label, () => void showSaved(chat.id, { start: chat[direction] }));
      }
    }
    dialog.dispatchEvent(new CustomEvent("sandboxhistoryselect", { detail: chat }));
  }

  function update(chat, locked) {
    const previous = active;
    active = chat;
    if (active?.session !== previous?.session) {
      finder.hidden = true;
      clearFind();
    }
    const pending = Boolean(chat?.session && !chat?.busy &&
      (chat.session !== previous?.session || chat.generation !== previous?.generation ||
       chat.title !== previous?.title || previous?.busy));
    if (pending || active?.session !== previous?.session) void refreshRecent();
    actions.hidden = !chat?.session;
    title.textContent = chat?.title || "";
    title.title = title.textContent;
    title.hidden = !title.textContent;
    renameActive.disabled = locked || chat?.state !== "ready";
    find.disabled = !chat?.messages?.length;
  }

  clearFind();
  void refreshRecent();
  // Model titles come with the catalog, which can arrive after the first list.
  document.addEventListener("brilliance:catalog", () => void refreshRecent());
  return { refreshList, refreshRecent, select, update };
}
