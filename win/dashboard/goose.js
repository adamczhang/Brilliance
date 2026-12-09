import { chooseWorkingFolder, findModelProfile, json, preferences } from "./dashboard.js";
import { copyButton, renderMarkdown } from "./markdown.js";

const $ = (id) => document.getElementById(id);
const model = $("chat-model");
const prompt = $("prompt");
const picker = $("attachment-picker");
const attachButton = $("attach-files");
const composer = $("chat-form");
const previews = $("attachment-previews");
const thread = $("conversation");
const conversation = thread.parentElement;
const state = { chat: null, models: [], localModels: [], acting: false, workspace: "", configuring: false,
  defaults: { local: true }, attachmentModels: {}, sending: false };
const attachmentFormats = {
  image: { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", webp: "image/webp", gif: "image/gif" },
  video: { mp4: "video/mp4", webm: "video/webm", mov: "video/quicktime", mkv: "video/x-matroska" },
  audio: { wav: "audio/wav", mp3: "audio/mpeg", flac: "audio/flac", ogg: "audio/ogg", m4a: "audio/mp4" },
  text: { txt: "text/plain", log: "text/plain", md: "text/markdown", csv: "text/csv",
    tsv: "text/tab-separated-values", json: "application/json" },
};
const attachments = [];
let attachmentError = "";
const rows = new Map();
const permissionRows = new Map();
let refreshing;
let activity = "";
let savedChat;
let deletePending = false;
let history = [];
const gooseSettings = $("goose-settings");
const gooseProvider = $("goose-provider");
const gooseMode = $("goose-mode");
let settingsData;
let settingsRequest = 0;

function settingsStatus(message, failed = false) {
  const status = $("goose-settings-status");
  status.textContent = message;
  status.classList.toggle("error", failed);
}

function renderModelChoices() {
  const old = model.value;
  const choices = state.defaults.local ? state.localModels : [state.defaults.model].filter(Boolean);
  if (JSON.stringify(choices) !== JSON.stringify(state.models)) {
    state.models = choices;
    model.replaceChildren();
    if (!choices.length) model.add(new Option(state.defaults.local ? "No model loaded" : "Choose a provider model", ""));
    for (const name of choices) model.add(new Option(name, name));
    if (choices.includes(old)) model.value = old;
    else if (choices.includes(state.chat?.model)) model.value = state.chat.model;
    else if (choices.includes(state.defaults.model)) model.value = state.defaults.model;
    if (!state.chat?.messages.length) renderMessages([]);
  }
  controls();
}

async function loadDefaults() {
  try {
    state.defaults = await json("/api/goose/defaults");
    renderModelChoices();
  } catch (error) {
    if (!/unavailable/i.test(error.message)) displayError(error.message);
  }
}

function describeMode() {
  $("goose-mode-description").textContent = (settingsData?.modes[gooseMode.value] || "") +
    (gooseMode.value === "auto" ? ". Goose can write files and run commands without asking." : ".");
}

async function saveSetting(action, fields, reload = true) {
  settingsStatus("Saving Goose setting…");
  try {
    await json("/api/goose/settings", { action, ...fields });
    if (reload) await loadSettings(gooseProvider.value);
    settingsStatus("Saved.");
    if (action === "defaults" || action === "field") await loadDefaults();
    return true;
  } catch (error) {
    settingsStatus(error.message, true);
    return false;
  }
}

function renderProvider(data) {
  const definition = data.providers.find((entry) => entry.providerId === gooseProvider.value);
  $("goose-provider-description").textContent = definition?.description || "";
  $("goose-default-model").value = gooseProvider.value === data.defaults.provider ? data.defaults.model :
    definition?.defaultModel || "";
  const models = $("goose-model-options");
  models.replaceChildren();
  for (const item of definition?.models || []) models.append(new Option(item.name || item.id, item.id));
  const host = $("goose-provider-fields");
  host.replaceChildren();
  const provider = gooseProvider.value;
  for (const field of data.fields) {
    const row = add(host, "div", "", "goose-provider-field");
    const label = add(row, "label", field.key);
    const input = add(label, "input");
    input.type = field.isSecret ? "password" : "text";
    input.spellcheck = false;
    input.autocomplete = "off";
    input.maxLength = 4096;
    if (field.isSecret) input.placeholder = field.isSet ? "Set" : "Not set";
    else input.value = field.value ?? "";
    const buttons = add(row, "div", "", "input-row");
    const save = add(buttons, "button", "Save", "secondary");
    save.type = "button";
    save.addEventListener("click", () => void saveSetting("field", { provider, key: field.key, value: input.value }));
    if (field.key === "OPENAI_BASE_URL" && provider === "openai" && field.value !== data.local_endpoint) {
      const local = add(buttons, "button", "Use Brilliance endpoint", "quiet");
      local.type = "button";
      local.addEventListener("click", () => void saveSetting("field", { provider, key: field.key, value: data.local_endpoint }));
    }
    if (field.isSecret && field.isSet) {
      const remove = add(buttons, "button", "Remove", "quiet");
      remove.type = "button";
      remove.addEventListener("click", () => {
        if (window.confirm(`Remove ${field.key} for Goose on this Windows account?`)) {
          void saveSetting("remove-secret", { provider, key: field.key });
        }
      });
    }
  }
}

async function loadSettings(provider = "") {
  const request = ++settingsRequest;
  try {
    const data = await json(`/api/goose/settings?provider=${encodeURIComponent(provider)}`);
    if (request !== settingsRequest || !gooseSettings.open) return;
    settingsData = data;
    gooseProvider.replaceChildren();
    for (const item of data.providers) gooseProvider.add(new Option(item.providerName, item.providerId));
    gooseProvider.value = provider || data.defaults.provider;
    gooseMode.replaceChildren(...Object.keys(data.modes).map((id) => new Option(id, id)));
    gooseMode.value = data.mode;
    $("goose-disable-naming").checked = data.disable_naming;
    describeMode();
    renderProvider(data);
    const extensions = $("goose-extension-list");
    extensions.replaceChildren();
    for (const item of data.extensions.extensions) {
      if (!item.configKey) continue;
      const row = add(extensions, "div", "", "input-row");
      const label = add(row, "label", "", "extension-toggle");
      const check = add(label, "input");
      check.type = "checkbox";
      check.checked = item.enabled;
      add(label, "span", item.extension.name || item.extension.server?.name || item.configKey);
      check.addEventListener("change", () => void saveSetting("extension", { key: item.configKey, enabled: check.checked }));
      const remove = add(row, "button", "Remove", "quiet");
      remove.type = "button";
      remove.addEventListener("click", () => void saveSetting("extension-remove", { key: item.configKey }));
    }
    $("goose-hints-path").textContent = data.hints_path;
    $("goose-hints").disabled = data.hints === null;
    $("goose-hints").value = data.hints ?? "";
    $("goose-permission-config").textContent = data.permissions || "No stored tool permissions.";
    $("goose-settings-fields").hidden = false;
    settingsStatus(data.extensions.warnings?.join(" ") || "");
  } catch (error) {
    if (request === settingsRequest) settingsStatus(error.message, true);
  }
}

$("open-goose-settings").addEventListener("click", () => {
  gooseSettings.showModal();
  $("goose-settings-fields").hidden = true;
  settingsStatus("Reading Goose settings…");
  void loadSettings();
});
gooseSettings.addEventListener("close", () => { ++settingsRequest; $("open-goose-settings").focus(); });
gooseMode.addEventListener("change", describeMode);
gooseProvider.addEventListener("change", () => void loadSettings(gooseProvider.value));
$("goose-mode-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (gooseMode.value !== "auto" || window.confirm("Goose will automatically approve tool calls in Auto mode. Continue?")) {
    void saveSetting("mode", { mode: gooseMode.value, disable_naming: $("goose-disable-naming").checked });
  }
});
$("goose-defaults-form").addEventListener("submit", (event) => {
  event.preventDefault();
  void saveSetting("defaults", { provider: gooseProvider.value, model: $("goose-default-model").value });
});
$("goose-extension-form").addEventListener("submit", (event) => {
  event.preventDefault();
  try {
    const extension = JSON.parse($("goose-extension").value);
    void saveSetting("extension-add", { extension }).then((saved) => { if (saved) $("goose-extension").value = ""; });
  } catch {
    settingsStatus("Enter valid Goose extension JSON.", true);
  }
});
$("goose-permission-form").addEventListener("submit", (event) => {
  event.preventDefault();
  void saveSetting("permissions", { toolPermissions: [{
    toolName: $("goose-permission-tool").value, permission: $("goose-permission-level").value,
  }] });
});
$("goose-hints-form").addEventListener("submit", (event) => {
  event.preventDefault();
  void saveSetting("hints", { text: $("goose-hints").value }, false);
});

function add(parent, tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  parent.append(node);
  return node;
}

function displayError(message) {
  $("chat-error").textContent = message;
  $("chat-error").classList.toggle("error", Boolean(message));
}

function attachmentTypes() {
  if (!model.value) return [];
  const chat = state.chat;
  if (chat?.model === model.value && chat.local === state.defaults.local &&
      (state.defaults.local || chat.provider === state.defaults.provider) && chat.state === "ready") {
    return chat.attachment_types || [];
  }
  return ["text", ...(state.defaults.local ? state.attachmentModels[model.value] || [] : [])];
}

function renderAttachmentStatus(types) {
  const status = $("attachment-status");
  const unsupported = attachments.find(({ kind }) => !types.includes(kind));
  status.textContent = attachmentError || (unsupported
    ? "Remove the " + unsupported.kind + " attachment or choose a compatible model."
    : model.value && types.length === 1 && types[0] === "text" ? "This session accepts UTF-8 text files as attachments." : "");
  status.hidden = !status.textContent;
  status.classList.toggle("error", Boolean(attachmentError));
}

function removeAttachment(attachment) {
  const index = attachments.indexOf(attachment);
  if (index < 0) return;
  attachments.splice(index, 1);
  if (attachment.url) URL.revokeObjectURL(attachment.url);
  attachment.row.remove();
  previews.hidden = !attachments.length;
}

function addAttachments(files) {
  if (!files.length) return;
  attachmentError = "";
  if (attachButton.disabled) {
    attachmentError = model.value ? "Wait until this Sandbox session can accept attachments." : "Choose a model before attaching files.";
  } else if (files.length + attachments.length > 4) {
    attachmentError = "Attach up to 4 files per message.";
  } else if ([...files, ...attachments.map(({ file }) => file)].reduce((sum, file) => sum + file.size, 0) > 4 * 1024 * 1024) {
    attachmentError = "Attached files must total 4 MiB or less per message.";
  }
  const types = attachmentTypes();
  const formats = Object.entries(attachmentFormats);
  const pending = files.map((file) => {
    const extension = file.name.split(".").at(-1).toLowerCase();
    const format = formats.find(([, names]) => Object.values(names).includes(file.type)) ||
      formats.find(([, names]) => Object.hasOwn(names, extension));
    const [kind, names] = format || [];
    return { file, kind, mimeType: names?.[extension] || file.type, name: file.name || "Clipboard image" };
  });
  const unsupported = pending.find(({ kind }) => kind && !types.includes(kind));
  if (!attachmentError) {
    if (pending.some(({ file, kind }) => !file.size || !kind)) {
      attachmentError = "Choose a supported image, video, audio, or UTF-8 text file.";
    } else if (unsupported) {
      attachmentError = "This Sandbox session cannot accept " + unsupported.kind + " attachments.";
    } else if (pending.some(({ file, kind }) => kind === "text" && file.size > 64_000)) {
      attachmentError = "Text attachments must be 64,000 bytes or less per file.";
    }
  }
  if (attachmentError) {
    renderAttachmentStatus(types);
    return;
  }
  for (const attachment of pending) {
    const { file, name, mimeType, kind } = attachment;
    const row = attachment.row = add(previews, "li");
    if (kind === "image") {
      attachment.url = URL.createObjectURL(file.slice(0, file.size, mimeType));
      const img = add(row, "img");
      img.alt = "";
      img.addEventListener("error", () => {
        if (!attachments.includes(attachment)) return;
        removeAttachment(attachment);
        attachmentError = "An image could not be read. Choose a valid PNG, JPEG, WebP, or GIF image.";
        controls();
      });
      img.src = attachment.url;
    }
    const label = add(row, "span", name, "hint filename");
    label.title = name;
    const remove = add(row, "button", "Remove", "secondary");
    remove.type = "button";
    remove.setAttribute("aria-label", "Remove " + name);
    remove.addEventListener("click", () => {
      const next = (row.nextElementSibling || row.previousElementSibling)?.querySelector("button");
      removeAttachment(attachment);
      attachmentError = "";
      controls();
      (next || (attachButton.disabled ? prompt : attachButton)).focus();
    });
    attachments.push(attachment);
  }
  previews.hidden = false;
  controls();
}

function encodeAttachment({ file, name, mimeType }) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve({ name: name.slice(0, 180), mimeType, data: reader.result.split(",")[1] });
    reader.onerror = () => reject(new Error("An attachment could not be read. Remove it and try again."));
    reader.readAsDataURL(file);
  });
}

function recordAttachments(parent, message) {
  const files = [...(message.images || []), ...(message.attachments || [])];
  if (!files.length) return;
  const list = add(parent, "ul", "", "message-attachments hint");
  for (const file of files) add(list, "li", "Attachment: " + file.name);
}

function controls() {
  const { chat, acting } = state;
  const available = Boolean(model.value) && state.models.includes(model.value);
  const starting = chat?.state === "starting";
  const usable = available && chat?.state !== "missing";
  const locked = acting || starting || chat?.busy || state.configuring || state.sending;
  model.disabled = !state.models.length || locked;
  $("clear-chat").disabled = !usable || locked;
  prompt.disabled = !usable || starting || chat?.busy || state.configuring || chat?.state === "failed" || state.sending;
  const types = attachmentTypes();
  picker.accept = types.flatMap(kind => Object.entries(attachmentFormats[kind])
    .flatMap(([ext, mime]) => ["." + ext, mime])).join(",");
  attachButton.disabled = Boolean(!usable || locked || chat?.state === "failed" || !types.length);
  prompt.required = !attachments.length;
  for (const { row } of attachments) row.querySelector("button").disabled = state.sending;
  $("send").disabled = prompt.disabled || acting || attachments.some(({ kind }) => !types.includes(kind));
  renderAttachmentStatus(types);
  for (const id of ["workspace-path", "workspace-browse", "workspace-apply"]) $(id).disabled = Boolean(locked);
  $("workspace-apply").textContent = chat?.session ? "Start chat in folder" : "Use folder";
  for (const edit of thread.querySelectorAll(".edit-prompt")) edit.disabled = prompt.disabled || acting;
  $("cancel-chat").hidden = !chat?.busy;
  $("cancel-chat").disabled = acting || chat?.cancelling;
  const matchingProvider = savedChat && (savedChat.local ?? true) === state.defaults.local &&
    (state.defaults.local || savedChat.provider === state.defaults.provider);
  $("resume-chat").disabled = Boolean(locked || !matchingProvider ||
    (state.defaults.local && !state.models.includes(savedChat.model)));
  $("history-load-model").hidden = !savedChat || savedChat.local === false || state.localModels.includes(savedChat.model);
  $("delete-chat").disabled = Boolean(acting || !savedChat || savedChat.id === chat?.session);
  $("chat-state").textContent = (chat?.state === "missing" || chat?.state === "failed") ? "Goose unavailable" :
    chat?.cancelling ? "Cancelling reply…" :
    chat?.busy ? "Goose is working…" :
    starting ? "Starting Goose…" :
    chat?.stop_reason === "cancelled" ? "Reply cancelled. Goose will start the next turn with fresh context." :
    chat?.context_reset ? "Goose will start the next turn with fresh context." :
    chat?.stop_reason === "max_tokens" ? "Goose reached the model’s reply limit." :
    chat?.state === "ready" && available ? "Goose is ready." :
    available ? "Send a message to start a Goose session." : "Waiting for Radiance.";
}

function renderMessages(messages) {
  const nearEnd = conversation.scrollHeight - conversation.scrollTop - conversation.clientHeight < 45;
  $("chat-empty").hidden = messages.length > 0;
  const missing = state.chat?.state === "missing";
  $("chat-empty-title").textContent = missing ? "Set up Goose to start chatting" :
    model.value ? "Start a conversation with Goose" : "Load a model to start chatting";
  $("goose-setup").hidden = !missing;
  $("chat-open-models").hidden = Boolean(model.value) || !state.defaults.local;
  $("older-messages").hidden = !state.chat?.older_messages;
  const keep = new Set(messages.map(({ id }) => id));
  for (const [id, row] of rows) {
    if (!keep.has(id)) {
      row.remove();
      rows.delete(id);
    }
  }
  for (const message of messages) {
    let row = rows.get(message.id);
    if (!row) {
      row = add(thread, "article", "", `message ${message.role}`);
      const heading = add(row, "header", "", "message-heading");
      add(heading, "strong", message.role === "goose" ? "Goose" : "You");
      copyButton(heading, "Copy message", () => row.messageText || "");
      add(row, "div", "", "message-text formatted");
      recordAttachments(row, message);
      add(row, "p", "", "hint turn-metrics");
      rows.set(message.id, row);
    }
    const body = row.querySelector(".message-text");
    if (row.messageText !== message.text) {
      row.messageText = message.text;
      if (message.role === "goose") renderMarkdown(body, message.text);
      else body.textContent = message.text;
    }
    const usage = message.metrics;
    row.querySelector(".turn-metrics").textContent = usage ? [
      usage.decode ? `${usage.decode.toFixed(1)} tok/s` : "",
      Number.isInteger(usage.prompt) ? `${usage.prompt.toLocaleString()}${usage.context ? ` / ${usage.context.toLocaleString()}` : ""} prompt tokens` : "",
      Number.isInteger(usage.completion) ? `${usage.completion.toLocaleString()} generated` : "",
    ].filter(Boolean).join(" · ") : "";
    if (message.status && !row.querySelector(".edit-prompt")) {
      const edit = add(row, "button", `Edit ${message.status} prompt`, "secondary edit-prompt");
      edit.type = "button";
      edit.addEventListener("click", () => {
        prompt.value = message.text;
        prompt.focus();
      });
    }
  }
  if (nearEnd) conversation.scrollTop = conversation.scrollHeight;
}

async function command(action, body) {
  if (state.acting) return false;
  state.acting = true;
  displayError("");
  controls();
  try {
    await json(`/api/chat/${action}`, body);
    await refresh(true);
    return true;
  } catch (error) {
    displayError(error.message);
    return false;
  } finally {
    state.acting = false;
    controls();
  }
}

function historyStatus(message, failed = false) {
  const node = $("history-status");
  node.textContent = message;
  node.classList.toggle("error", failed);
}

async function showHistory() {
  savedChat = undefined;
  deletePending = false;
  $("history-detail").hidden = true;
  $("history-list").replaceChildren();
  historyStatus("Loading saved chats…");
  try {
    const { sessions, days, limit } = await json("/api/chat/history");
    $("history-policy").textContent = `Up to ${limit} chats stay on this PC for ${days} days after their latest activity. Deleting a chat keeps its working files.`;
    history = sessions;
    renderHistory();
  } catch (error) {
    historyStatus(error.message, true);
  }
}

function renderHistory() {
  const search = $("history-search").value.trim().toLowerCase();
  const sessions = history.filter((entry) => `${entry.title} ${entry.model}`.toLowerCase().includes(search));
  const list = $("history-list");
  list.replaceChildren();
  historyStatus(sessions.length ? "" : search ? "No saved chats match." : "No saved chats yet.");
  for (const session of sessions) {
    const row = add(list, "button", "", "catalog-row");
    row.type = "button";
    row.dataset.chat = session.id;
    row.setAttribute("aria-pressed", String(savedChat?.id === session.id));
    add(row, "strong", session.title);
    add(row, "small", `${session.model} · ${new Date(session.updated).toLocaleDateString()}`);
    row.addEventListener("click", () => void showSavedChat(session.id));
  }
}

let detailRequest = 0;
async function showSavedChat(id) {
  const request = ++detailRequest;
  historyStatus("");
  try {
    const chat = await json(`/api/chat/history?id=${encodeURIComponent(id)}`);
    if (request !== detailRequest || !$("history").open) return;
    savedChat = chat;
    deletePending = false;
    $("delete-chat").textContent = "Delete chat";
    $("saved-title").textContent = chat.title;
    $("saved-model").textContent = chat.local === false ? `${chat.model} · ${chat.provider}` :
      state.localModels.includes(chat.model) ? chat.model : `Load ${chat.model} to continue this chat.`;
    if (chat.working_folder) $("saved-model").textContent += ` · ${chat.working_folder}`;
    const messages = $("saved-messages");
    messages.replaceChildren();
    for (const message of chat.messages) {
      const row = add(messages, "article", "", `message ${message.role}`);
      add(row, "strong", message.role === "goose" ? "Goose" : "You");
      if (message.time) add(row, "small", ` · ${new Date(message.time).toLocaleString()}`, "hint");
      const content = add(row, "div", "", "formatted");
      if (message.role === "goose") renderMarkdown(content, message.text);
      else content.textContent = message.text;
      recordAttachments(row, message);
    }
    const tools = (chat.events || []).filter(({ kind }) => kind.startsWith("tool_") || kind.startsWith("permission_"));
    if (tools.length) {
      const details = add(messages, "details");
      add(details, "summary", "Saved tool activity");
      for (const event of tools) {
        add(details, "strong", `${event.kind.replaceAll("_", " ")} · ${new Date(event.time).toLocaleString()}`);
        add(details, "pre", JSON.stringify(event.data, null, 2));
      }
    }
    $("history-detail").hidden = false;
    for (const row of $("history-list").querySelectorAll("button")) {
      row.setAttribute("aria-pressed", String(row.dataset.chat === id));
    }
    $("saved-title").tabIndex = -1;
    $("saved-title").focus();
    controls();
  } catch (error) {
    if (request === detailRequest) historyStatus(error.message, true);
  }
}

function permission(tool) {
  const host = $("tool-permissions");
  const panel = add(host, "section", "", "permission");
  add(panel, "strong", `Allow Goose to run ${tool.title}?`).setAttribute("role", "alert");
  add(panel, "p", `Working folder: ${tool.permission.workspace}`, "hint");
  add(panel, "p", "Allow once runs this action with your Windows account’s filesystem permissions.", "hint");
  if (tool.input) add(panel, "pre", tool.input);
  if (!tool.input || tool.input_incomplete) {
    add(panel, "p", "Approval requires the full tool inputs.", "hint");
  }
  const actions = add(panel, "div", "", "composer-actions");
  for (const option of [...tool.permission.options].reverse()) {
    const button = add(actions, "button", option.label, option.label === "Allow once" ? "primary" : "secondary");
    button.type = "button";
    button.addEventListener("click", async () => {
      button.disabled = true;
      const ok = await command("permission", {
        session: state.chat.session, request: tool.permission.id, option: option.id,
      });
      if (!ok) button.disabled = false;
    });
  }
  permissionRows.set(tool.permission.id, panel);
}

function renderTools(tools) {
  const pending = tools.filter((tool) => tool.permission);
  $("sandbox-attention").hidden = !pending.length;
  $("sandbox-attention").parentElement.setAttribute("aria-label", pending.length ? "Sandbox, tool approval pending" : "Sandbox");
  const remaining = new Set(pending.map((tool) => tool.permission.id));
  for (const [id, row] of permissionRows) {
    if (!remaining.has(id)) {
      row.remove();
      permissionRows.delete(id);
    }
  }
  for (const tool of pending) {
    if (!permissionRows.has(tool.permission.id)) permission(tool);
  }
  $("tool-activity").hidden = !tools.length;
  const fingerprint = JSON.stringify(tools);
  if (fingerprint === activity) return;
  activity = fingerprint;
  const list = $("tool-list");
  list.replaceChildren();
  for (const tool of tools) {
    const row = add(list, "article", "", "tool-row");
    add(row, "strong", tool.title);
    const detail = [tool.permission ? "Awaiting permission" : tool.status.replaceAll("_", " "), tool.decision];
    add(row, "p", detail.filter(Boolean).join(" · "), "hint");
    if (tool.input || tool.output) {
      const details = add(row, "details");
      add(details, "summary", "Tool details");
      if (tool.input) add(details, "pre", tool.input);
      if (tool.output) add(details, "pre", tool.output);
    }
  }
}

function render(chat) {
  const previous = state.chat;
  if (previous?.revision === chat.revision) return;
  state.chat = chat;
  if (!previous || previous.session !== chat.session || previous.error !== chat.error) {
    displayError(chat.state === "missing" ? "" : chat.error || "");
  }
  if (chat.model && state.models.includes(chat.model) && previous?.session !== chat.session) {
    model.value = chat.model;
  }
  if (chat.session && previous?.session !== chat.session) {
    state.workspace = chat.selected_workspace || "";
    $("workspace-path").value = state.workspace;
    workspaceStatus(`Goose is working in ${chat.workspace}`);
  }
  renderMessages(chat.messages);
  renderTools(chat.tools);
  controls();
}

async function refresh(fresh = false) {
  if (fresh && refreshing) await refreshing;
  if (refreshing) return refreshing;
  const since = state.chat?.revision ?? "";
  refreshing = json(`/api/chat?since=${since}`)
    .then((chat) => { if (chat) render(chat); })
    .catch((error) => displayError(error.message))
    .finally(() => { refreshing = undefined; });
  return refreshing;
}

async function poll() {
  if (!document.hidden) await refresh();
  setTimeout(poll, state.chat?.busy || state.chat?.state === "starting" ? 220 : 1_100);
}

async function bind(workspace = state.workspace) {
  if (!model.value || !await command("session", { model: model.value, workspace })) return false;
  const deadline = performance.now() + 45_000;
  while (state.chat?.state === "starting" && performance.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 220));
    await refresh();
  }
  return state.chat?.state === "ready" && state.chat.model === model.value;
}

function workspaceStatus(message, failed = false) {
  const status = $("workspace-status");
  status.textContent = message;
  status.classList.toggle("error", failed);
  const current = state.chat?.workspace || state.workspace;
  $("workspace-summary").textContent = current ? `Working folder · ${current.split(/[\\/]/).at(-1) || current}` : "Working folder";
  $("workspace-summary").title = current || "";
}

async function applyWorkspace(raw) {
  state.configuring = true;
  controls();
  try {
    const folder = raw.trim();
    const { path } = await json(`/api/working-folder?path=${encodeURIComponent(folder)}`);
    const existing = state.chat?.session;
    if (existing && path !== state.workspace) {
      if (!confirmNewChat()) return;
      if (!await bind(path)) throw new Error("Could not start a chat in this folder. Check that the model is ready.");
      workspaceStatus(`Started a new chat in ${state.chat.workspace}`);
    } else {
      workspaceStatus(existing ? `Goose is working in ${state.chat.workspace}` :
        path ? `The next chat will use ${path}` : "The next chat will use a dashboard session folder.");
    }
    await json("/api/preferences/workspace", { path });
    state.workspace = path;
    $("workspace-path").value = path;
    workspaceStatus(statusMessage(path));
  } catch (error) {
    workspaceStatus(error.message, true);
  } finally {
    state.configuring = false;
    controls();
  }
}

function statusMessage(path) {
  if (state.chat?.workspace) return `Goose is working in ${state.chat.workspace}`;
  return path ? `The next chat will use ${path}` : "The next chat will use a desktop session folder.";
}

function confirmNewChat() {
  return !state.chat?.messages.length || window.confirm("Start a new chat? The current chat is saved in History.");
}

void preferences.then((saved) => {
  const path = saved?.workspaces.selected;
  if (path && !state.chat?.session && !$("workspace-path").value) {
    state.workspace = path;
    $("workspace-path").value = path;
    workspaceStatus(`The next chat will use ${path}`);
  }
});

document.addEventListener("brilliance:status", ({ detail }) => {
  state.localModels = detail.models;
  state.attachmentModels = detail.attachment_models || {};
  renderModelChoices();
});
void loadDefaults();
model.addEventListener("change", () => {
  if (!state.chat?.session) return;
  if (confirmNewChat()) void bind();
  else model.value = state.chat.model;
});
$("open-history").addEventListener("click", () => {
  $("history").showModal();
  $("history-search").value = "";
  void showHistory();
});
$("history-search").addEventListener("input", renderHistory);
$("close-history").addEventListener("click", () => $("history").close());
$("history").addEventListener("close", () => { detailRequest++; $("open-history").focus(); });
$("history-load-model").addEventListener("click", () => {
  if (!savedChat) return;
  const id = savedChat.model;
  $("history").close();
  void findModelProfile(id);
});
$("resume-chat").addEventListener("click", async () => {
  if (savedChat && await command("resume", { id: savedChat.id })) $("history").close();
  else historyStatus($("chat-error").textContent, true);
});
$("delete-chat").addEventListener("click", async () => {
  if (!savedChat) return;
  if (!deletePending) {
    deletePending = true;
    $("delete-chat").textContent = "Confirm delete";
    historyStatus("This permanently removes the chat from history.");
    return;
  }
  if (await command("delete", { id: savedChat.id })) await showHistory();
  else historyStatus($("chat-error").textContent, true);
});
$("clear-chat").addEventListener("click", () => { if (confirmNewChat()) void bind(); });
$("workspace-form").addEventListener("submit", (event) => {
  event.preventDefault();
  void applyWorkspace($("workspace-path").value);
});
$("workspace-browse").addEventListener("click", () => {
  chooseWorkingFolder($("workspace-path").value, (path) => {
    void applyWorkspace(path);
  });
});
$("cancel-chat").addEventListener("click", () => void command("cancel", { session: state.chat?.session }));
attachButton.addEventListener("click", () => picker.click());
picker.addEventListener("change", () => {
  addAttachments([...picker.files]);
  picker.value = "";
});
composer.addEventListener("paste", (event) => {
  const files = [...(event.clipboardData?.files || [])];
  if (!files.length) return;
  event.preventDefault();
  addAttachments(files);
});
const field = composer.querySelector(".composer-field");
field.addEventListener("dragover", (event) => {
  if (!event.dataTransfer?.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = attachButton.disabled ? "none" : "copy";
  field.classList.toggle("dragging", !attachButton.disabled);
});
field.addEventListener("dragleave", (event) => {
  if (!field.contains(event.relatedTarget)) field.classList.remove("dragging");
});
field.addEventListener("drop", (event) => {
  field.classList.remove("dragging");
  if (!event.dataTransfer?.types.includes("Files")) return;
  event.preventDefault();
  addAttachments([...event.dataTransfer.files]);
});
prompt.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!$("send").disabled) $("chat-form").requestSubmit();
  }
});
composer.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = prompt.value.trim();
  if ((!text && !attachments.length) || $("send").disabled) return;
  const providerChanged = state.chat?.session && (state.chat.provider !== (state.defaults.provider || "openai")
    || state.chat.local !== state.defaults.local);
  if (providerChanged && !confirmNewChat()) return;
  state.sending = true;
  attachmentError = "";
  controls();
  try {
    if (state.chat?.state !== "ready" || state.chat.model !== model.value || providerChanged) {
      if (!await bind()) return;
    }
    if (attachments.some(({ kind }) => !attachmentTypes().includes(kind))) return;
    const files = await Promise.all(attachments.map(encodeAttachment));
    if (await command("prompt", { session: state.chat.session, text, attachments: files })) {
      prompt.value = "";
      for (const attachment of [...attachments]) removeAttachment(attachment);
    }
  } catch (error) {
    attachmentError = error.message;
  } finally {
    state.sending = false;
    controls();
  }
});
void poll();
