import { chooseWorkingFolder, json, preferences, serverStatus } from "./dashboard.js";
import { copyButton, element, renderMarkdown } from "./markdown.js";

const $ = id => document.getElementById(id);
const form = $("chat-form");
const prompt = $("prompt");
const mode = $("chat-mode");
const workspace = $("workspace-path");
const conversation = $("conversation");
const scroll = conversation.parentElement;
const picker = $("attachment-picker");
const dialog = $("new-chat-dialog");
const dialogTitle = $("new-chat-title");
const dialogDescription = $("new-chat-description");
const dialogAction = dialog.querySelector('button[value="start"]');
const defaultDialogTitle = dialogTitle.textContent;
const defaultDialogDescription = dialogDescription.textContent;
const defaultDialogAction = dialogAction.textContent;
const chatTitleSmall = $("chat-title").querySelector("small");
const images = [];
let server = serverStatus();
let chat;
let request = 0;
let pending = false;
let timer;
let actionError = "";
let pollError = "";
let announcement = "";
let activeScope = null;
let scopeConfirm = null;
let savedWorkspace = null;

const cleanPath = raw => String(raw ?? "").trim().replace(/^"(.*)"$/, "$1").trim();
const labelForMode = value => value === "agent" ? "Agent mode" : "Chat mode";

const scopeWarning = element(form, "p", "");
scopeWarning.id = "scope-warning";
scopeWarning.className = "hint scope-warning";
scopeWarning.setAttribute("role", "status");
scopeWarning.hidden = true;
$("chat-state").after(scopeWarning);
const composerHint = element(form, "p", "Enter to send · Shift+Enter for new line");
composerHint.id = "composer-hint";
composerHint.className = "hint composer-hint";
form.append(composerHint);

void preferences.then(saved => {
  savedWorkspace = saved?.workspaces?.selected || "";
  if (!workspace.value && savedWorkspace) {
    workspace.value = savedWorkspace;
    controls();
  }
}).catch(() => {});

function rememberWorkspace(folder) {
  const clean = cleanPath(folder);
  if (!clean || clean === savedWorkspace) return;
  void json("/api/preferences/workspace", { path: clean }).then(saved => {
    savedWorkspace = saved?.workspaces?.selected || clean;
  }).catch(() => {});
}

function model() {
  if (!server?.ready || server.stage === "stopping") return "";
  // Match send_chat. Only an observed server may choose the first chat model.
  return server.observe ? server.chat_models?.[0] : server.active?.chat_model;
}

function loadedLabel() {
  const active = server?.active;
  return active?.title || active?.model || model() || "";
}

function speakerLabel() {
  const loaded = loadedLabel();
  return loaded ? "µPi · " + loaded : "µPi";
}

function scope() {
  return { mode: mode.value, workspace: mode.value === "agent" ? cleanPath(workspace.value) : "" };
}

function scopeChanged() {
  const current = scope();
  return Boolean(activeScope && chat?.messages.length &&
    (activeScope.mode !== current.mode || activeScope.workspace !== current.workspace));
}

function scopeWarningText() {
  const current = scope();
  const modeChanged = activeScope?.mode !== current.mode;
  const folderChanged = activeScope?.workspace !== current.workspace;
  if (modeChanged && folderChanged) {
    return "Sending in " + labelForMode(current.mode) + " with a new Working folder starts a new chat and clears this conversation.";
  }
  if (modeChanged) return "Sending in " + labelForMode(current.mode) + " starts a new chat and clears this conversation.";
  return "Sending with a new Working folder starts a new chat and clears this conversation.";
}

function controls() {
  const running = chat?.running;
  const agent = mode.value === "agent";
  const ready = model();
  const attachments = images.length > 0;
  const canAttach = acceptsImages();
  const explanation = ready ? "" : server?.ready ? "This model doesn’t support chat." : "Load a model to start chatting.";
  $("chat-empty").hidden = Boolean(chat?.messages.length);
  $("chat-empty-title").textContent = explanation || "Send a message to " + ready;
  $("chat-open-models").hidden = Boolean(ready);
  $("chat-error").textContent = actionError || pollError || chat?.error || "";
  $("chat-state").textContent = pending ? "Contacting µPi…" : running ? "µPi is replying…" :
    announcement || (!ready && chat?.messages.length ? explanation :
    attachments && !canAttach ? "Remove the images or load a model that accepts them." : "");
  if (chatTitleSmall) chatTitleSmall.textContent = loadedLabel() ? "µPi · " + loadedLabel() : "µPi";
  conversation.querySelectorAll(':scope > article[data-role="assistant"] > header > strong')
    .forEach(speaker => { speaker.textContent = speakerLabel(); });
  scopeWarning.hidden = !scopeChanged() || pending || Boolean(running);
  scopeWarning.textContent = scopeWarning.hidden ? "" : scopeWarningText();
  conversation.setAttribute("aria-live", running ? "off" : "polite");
  $("agent-workspace").hidden = !agent;
  workspace.required = agent;
  workspace.disabled = mode.disabled = $("workspace-browse").disabled = Boolean(pending || running);
  prompt.readOnly = pending;
  $("clear-chat").disabled = Boolean(pending || running || !(chat?.messages.length || chat?.error || prompt.value || attachments));
  $("attach-files").hidden = !canAttach;
  $("attach-files").disabled = pending || images.length >= 4;
  $("send").hidden = Boolean(running);
  $("send").disabled = Boolean(!chat || !ready || pending || running || pollError ||
    (!prompt.value.trim() && !attachments) || (attachments && !canAttach) || (agent && !cleanPath(workspace.value)));
  $("cancel-chat").hidden = !running;
  $("cancel-chat").disabled = pending;
}

function acceptsImages() {
  return server?.attachment_models?.[model()]?.includes("image");
}

function plainLink(parent, label) {
  // Chat responses never create links or load remote content.
  element(parent, "span", label);
  return true;
}

function updateTrace(row, body, steps, activity) {
  const signature = JSON.stringify([steps, activity || ""]);
  if (row._traceSignature === signature) return;
  row._traceSignature = signature;
  row.querySelector(":scope > .tool-trace")?.remove();
  row.querySelector(":scope > .tool-activity")?.remove();
  if (steps.length) {
    const details = element(row, "details");
    details.className = "tool-trace";
    const summary = element(details, "summary", "Inspected " + steps.length +
      (steps.length === 1 ? " workspace item" : " workspace items"));
    const list = element(details, "ul");
    for (const step of steps) {
      if (!step || typeof step.path !== "string") continue;
      const label = (step.tool === "list" ? "Listed " : "Read ") + step.path;
      element(list, "li", step.ok === false ? label + " (unavailable)" : label).className = "tool-step";
    }
    body.before(details);
  }
  if (activity) {
    const holder = document.createDocumentFragment();
    const chip = element(holder, "div", activity);
    chip.className = "tool-activity";
    body.before(holder);
  }
}

function render(snapshot) {
  const wasRunning = Boolean(chat?.running);
  const atEnd = scroll.scrollHeight - scroll.clientHeight - scroll.scrollTop < 60;
  chat = snapshot;
  pollError = "";
  // Restore the confirmation guard after a reload of a populated conversation.
  // The backend publishes only mode and folder, never credentials.
  if (chat.messages.length && typeof snapshot.scope?.mode === "string" &&
      typeof snapshot.scope.workspace === "string") {
    activeScope = { mode: snapshot.scope.mode, workspace: snapshot.scope.workspace };
  } else if (!chat.messages.length) activeScope = null;
  while (conversation.childElementCount > chat.messages.length) conversation.lastChild.remove();
  chat.messages.forEach((message, index) => {
    const { role, content } = message;
    let row = conversation.children[index];
    const streaming = chat.running && index === chat.messages.length - 1 && role === "assistant";
    if (!row || row.dataset.role !== role) {
      const next = document.createElement("article");
      next.dataset.role = role;
      const heading = element(next, "header");
      element(heading, "strong", role === "user" ? "You" : speakerLabel());
      if (role === "user" && message.image_count) {
        element(heading, "span", message.image_count > 1 ? message.image_count + " images" : "1 image").className = "attachment-badge";
      }
      const body = element(next, "div");
      body.className = "chat-body";
      copyButton(heading, "Copy", () => row._raw ?? "");
      if (row) row.replaceWith(next);
      else conversation.append(next);
      row = next;
      row._body = body;
      row._raw = null;
      row._formatted = false;
      row._traceSignature = null;
    }
    const body = row._body;
    if (row._raw !== content) {
      row._raw = content;
      row._formatted = false;
    }
    // Stream plain text to preserve selection; format once the reply is complete.
    if (!streaming && !row._formatted) {
      renderMarkdown(body, content, plainLink);
      row._formatted = true;
      body.dataset.formatted = "1";
    } else if (streaming || !row._formatted) {
      delete body.dataset.formatted;
      if (streaming && !content.trim()) {
        body.textContent = "";
        element(body, "span", "Thinking…").className = "thinking";
      } else if (body.textContent !== content) {
        body.textContent = content;
      }
    }
    if (role === "assistant") {
      updateTrace(row, body, Array.isArray(message.steps) ? message.steps : [],
        streaming ? message.activity || "" : "");
    }
    if (streaming) row.setAttribute("aria-busy", "true");
    else row.removeAttribute("aria-busy");
  });
  conversation.setAttribute("aria-live", chat.running ? "off" : "polite");
  if (wasRunning && !chat.running && !chat.error &&
      chat.messages.at(-1)?.role === "assistant" && chat.messages.at(-1).content) {
    announcement = "Reply from " + (loadedLabel() || "µPi") + " ready.";
  }
  controls();
  if (atEnd) scroll.scrollTop = scroll.scrollHeight;
}

function schedule() {
  clearTimeout(timer);
  if (!$("chat").hidden && !document.hidden && !pending) {
    timer = setTimeout(refresh, chat?.running ? 300 : 3000);
  }
}

async function refresh() {
  clearTimeout(timer);
  if ($("chat").hidden || document.hidden || pending) return;
  const id = ++request;
  try {
    const data = await json("/api/chat");
    if (id === request) render(data);
  } catch (error) {
    if (id === request) pollError = error.message;
  } finally {
    if (id === request) { controls(); schedule(); }
  }
}

async function readImage({ file, thumbnail }) {
  // µPi can silently drop an unreadable image. Check the preview before
  // submitting so the entire draft stays editable on a decode failure.
  try {
    await thumbnail.decode();
  } catch {
    throw new Error("Could not decode " + file.name + ". Remove it or choose another image.");
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = reader.onabort = () => reject(new Error("Could not read " + file.name));
    reader.onload = () => resolve(reader.result);
    reader.readAsDataURL(file);
  });
}

function clearDraft() {
  prompt.value = "";
  for (const image of images) URL.revokeObjectURL(image.url);
  images.length = 0;
  previews();
}

async function act(path) {
  if (pending) return;
  pending = true;
  announcement = "";
  ++request; // A poll started before this action cannot overwrite its snapshot.
  clearTimeout(timer);
  actionError = "";
  controls();
  try {
    const body = {};
    if (path === "/api/chat/send") {
      body.message = prompt.value;
      body.mode = mode.value;
      if (mode.value === "agent") {
        body.workspace = cleanPath(workspace.value);
        workspace.value = body.workspace;
      }
      if (images.length) body.images = await Promise.all(images.map(readImage));
    }
    const result = await json(path, body, 30_000);
    if (path === "/api/chat/send") {
      activeScope = { mode: body.mode, workspace: body.workspace || "" };
      if (body.workspace) rememberWorkspace(body.workspace);
    }
    if (path === "/api/chat/reset") activeScope = null;
    if (path !== "/api/chat/stop") clearDraft();
    render(result);
    scroll.scrollTop = scroll.scrollHeight;
    if (!$("chat").hidden) prompt.focus();
  } catch (error) {
    actionError = error.message;
  } finally {
    pending = false;
    controls();
    schedule();
  }
}

function askScope() {
  const current = scope();
  const modeChanged = activeScope?.mode !== current.mode;
  const folderChanged = activeScope?.workspace !== current.workspace;
  const where = modeChanged && folderChanged ? labelForMode(current.mode) + " with a new Working folder" :
    modeChanged ? labelForMode(current.mode) : "a new Working folder";
  scopeConfirm = where;
  dialogTitle.textContent = "Send in " + where + "?";
  dialogDescription.textContent = scopeWarningText() + " Your draft stays.";
  dialogAction.textContent = "Send in " + where;
  dialog.returnValue = "";
  dialog.showModal();
}

function previews() {
  const list = $("attachment-previews");
  list.replaceChildren();
  list.hidden = !images.length;
  $("attachment-status").textContent = "";
  for (const image of images) {
    const item = element(list, "li");
    image.thumbnail = element(item, "img");
    image.thumbnail.src = image.url;
    image.thumbnail.alt = image.file.name;
    const remove = element(item, "button", "Remove");
    remove.type = "button";
    remove.className = "quiet";
    remove.setAttribute("aria-label", "Remove " + image.file.name);
    remove.addEventListener("click", () => {
      if (pending) return;
      actionError = "";
      images.splice(images.indexOf(image), 1);
      URL.revokeObjectURL(image.url);
      previews();
      controls();
    });
  }
}

function attach(files) {
  if (pending || !files.length) return;
  const all = [...images.map(image => image.file), ...files];
  const status = $("attachment-status");
  if (!acceptsImages()) status.textContent = "Load a model that accepts images first.";
  else if (all.some(file => !/^image\/(png|jpeg|webp|gif)$/.test(file.type))) status.textContent = "Use PNG, JPEG, WebP or GIF files.";
  else if (all.length > 4 || all.reduce((sum, file) => sum + file.size, 0) > 4 * 1024 * 1024) {
    status.textContent = "Attach up to four images totaling 4 MiB or less.";
  } else {
    for (const file of files) images.push({ file, url: URL.createObjectURL(file) });
    previews();
    controls();
  }
}

$("attach-files").addEventListener("click", () => picker.click());
picker.addEventListener("change", () => { attach(picker.files); picker.value = ""; });
form.addEventListener("paste", event => {
  if (!event.clipboardData?.files.length) return;
  event.preventDefault();
  attach(event.clipboardData.files);
});
form.addEventListener("dragover", event => event.preventDefault());
form.addEventListener("drop", event => {
  event.preventDefault();
  attach(event.dataTransfer.files);
});
form.addEventListener("input", controls);
mode.addEventListener("change", controls);
workspace.addEventListener("paste", event => {
  const text = event.clipboardData?.getData("text/plain");
  if (text === undefined) return;
  const clean = cleanPath(text);
  if (clean !== text) {
    event.preventDefault();
    workspace.value = clean;
    controls();
  }
});
workspace.addEventListener("change", () => {
  const clean = cleanPath(workspace.value);
  if (clean !== workspace.value) {
    workspace.value = clean;
    controls();
  }
});
$("workspace-browse").addEventListener("click", () => chooseWorkingFolder(cleanPath(workspace.value), folder => {
  workspace.value = cleanPath(folder);
  controls();
}));
prompt.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!$("send").disabled) form.requestSubmit();
  }
});
form.addEventListener("submit", event => {
  event.preventDefault();
  if ($("send").disabled) return;
  if (scopeChanged() && !scopeConfirm) {
    askScope();
    return;
  }
  void act("/api/chat/send");
});
$("cancel-chat").addEventListener("click", () => void act("/api/chat/stop"));
$("clear-chat").addEventListener("click", () => {
  dialog.returnValue = "";
  dialog.showModal();
});
dialog.addEventListener("close", () => {
  const confirmed = scopeConfirm;
  scopeConfirm = null;
  dialogTitle.textContent = defaultDialogTitle;
  dialogDescription.textContent = defaultDialogDescription;
  dialogAction.textContent = defaultDialogAction;
  if (dialog.returnValue !== "start") return;
  if (confirmed) void act("/api/chat/send");
  else void act("/api/chat/reset");
});
document.addEventListener("brilliance:status", ({ detail }) => {
  server = detail;
  controls();
});
window.addEventListener("hashchange", refresh);
document.addEventListener("visibilitychange", refresh);
controls();
void refresh();
