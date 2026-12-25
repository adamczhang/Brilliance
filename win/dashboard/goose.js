import { applyChatChange, chooseWorkingFolder, findModelProfile, json, loadAndContinue, loadableProfile, modelTitle, preferences, renderQuickLoad } from "./dashboard.js";
import { SandboxComposer } from "./goose_composer.js";
import { renderContextMessage, renderContextNotices } from "./goose_context.js";
import { modelLabel, mountModelPicker } from "./goose_models.js";
import { createToolTranscript, mountToolPermissionEditor, revealApproval } from "./goose_tools.js";
import { createConversation } from "./goose_conversation.js";
import { copyButton, renderMarkdown } from "./markdown.js";
import { createHistory } from "./goose_history.js";
import { renderSettingsForms } from "./goose_settings_forms.js";

const $ = (id) => document.getElementById(id);
const model = $("chat-model");
const prompt = $("prompt");
const picker = $("attachment-picker");
const attachButton = $("attach-files");
const composer = $("chat-form");
const previews = $("attachment-previews");
const thread = $("conversation");
const conversation = thread.parentElement;
const newChat = $("clear-chat");
const newChatDialog = $("new-chat-dialog");
const stopReply = $("cancel-chat");
const stopContextNote = $("stop-context-note");
const state = { chat: null, models: [], localModels: [], acting: false, workspace: "", configuring: false,
  defaults: {}, attachmentModels: {}, sending: false };
const attachmentFormats = {
  image: { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", webp: "image/webp", gif: "image/gif" },
  video: { mp4: "video/mp4", webm: "video/webm", mov: "video/quicktime", mkv: "video/x-matroska" },
  audio: { wav: "audio/wav", mp3: "audio/mpeg", flac: "audio/flac", ogg: "audio/ogg", m4a: "audio/mp4" },
  text: { txt: "text/plain", log: "text/plain", md: "text/markdown", csv: "text/csv",
    tsv: "text/tab-separated-values", json: "application/json" },
};
const attachments = [];
let attachmentError = "";
let composerFeature;
const rows = new Map();

let refreshing;

let savedChat;
let deletePending = false;
let transcriptStale = false;
let detailRequest = 0;
let historyUI;
let findPage;
const gooseSettings = $("goose-settings");
const gooseProvider = $("goose-provider");
const gooseMode = $("goose-mode");
const autoNaming = $("goose-auto-naming");
const modeLabels = {
  approve: "Ask before using tools",
  smart_approve: "Ask before sensitive tool use",
  auto: "Allow tools without asking",
};
let settingsRequest = 0;
let defaultsRequest = 0;
let hintsSnapshot;
let savingApproval = false;
const updateModelPicker = mountModelPicker({
  applyChange,
  setConfiguring: (value) => { state.configuring = value; controls(); },
});
const toolTranscript = createToolTranscript({
  thread, dock: $("tool-permissions"), summary: $("tool-activity"),
  list: $("tool-list"), attention: $("sandbox-attention"), command,
});
const toolPermissionEditor = mountToolPermissionEditor($("goose-tool-permission-editor"), {
  json, chat: () => state.chat, dialog: gooseSettings,
});

function settingsStatus(message, failed = false) {
  const status = $("goose-settings-status");
  status.textContent = message;
  status.classList.toggle("error", failed);
}

function renderModelChoices() {
  const old = model.value;
  const choices = !state.defaults.provider ? [] :
    state.defaults.local ? state.localModels : [state.defaults.model].filter(Boolean);
  if (JSON.stringify(choices) !== JSON.stringify(state.models)) {
    state.models = choices;
    model.replaceChildren();
    if (!choices.length) model.add(new Option(state.defaults.local ? "No model loaded" : "Choose a provider model", ""));
    for (const name of choices) model.add(new Option(state.defaults.local ? modelTitle(name) : modelLabel(state.defaults), name));
    if (choices.includes(old)) model.value = old;
    else if (choices.includes(state.chat?.model)) model.value = state.chat.model;
    else if (choices.includes(state.defaults.model)) model.value = state.defaults.model;
    if (!state.chat?.messages.length) renderMessages([]);
  }
  // Titles arrive with the catalog, which can come after the first list.
  if (state.defaults.local) for (const option of model.options) if (option.value) option.text = modelTitle(option.value);
  controls();
}

async function loadDefaults() {
  const request = ++defaultsRequest;
  state.defaults = {};
  renderModelChoices();
  try {
    const defaults = await json("/api/goose/defaults");
    if (request !== defaultsRequest) return;
    if (typeof defaults?.provider !== "string" || !defaults.provider.trim() ||
        defaults.local !== (defaults.provider === "brilliance-radiance") ||
        (!defaults.local && (typeof defaults.model !== "string" || !defaults.model.trim()))) {
      throw new Error("Choose a default provider and model in Goose settings.");
    }
    state.defaults = defaults;
    renderModelChoices();
  } catch (error) {
    if (request === defaultsRequest && !/unavailable/i.test(error.message)) displayError(error.message);
  }
}

function describeMode() {
  const text = $("goose-mode-description");
  text.textContent = gooseMode.value === "auto" ? "Goose can write files and run commands without asking." : "";
  text.hidden = !text.textContent;
}

async function saveSetting(action, fields, reload = true) {
  settingsStatus("Saving Goose setting…");
  try {
    await json("/api/goose/settings", { action, ...fields }, action === "mode" ? null : undefined);
    if (reload) await loadSettings(gooseProvider.value);
    settingsStatus("Saved.");
    if (action === "defaults" || action === "field" || action.startsWith("custom-provider-")) await loadDefaults();
    return true;
  } catch (error) {
    settingsStatus(error.message, true);
    return false;
  }
}

function renderProvider(data) {
  const definition = data.providers.find((entry) => entry.providerId === gooseProvider.value);
  $("goose-provider-description").textContent = definition?.description || "";
  // Brilliance (local) chats use the model loaded in Local Models, so it has no default model to choose.
  const local = gooseProvider.value === data.local_provider;
  $("goose-model-label").hidden = local;
  $("goose-default-model").required = !local;
  $("goose-default-model").value = local ? "" : gooseProvider.value === data.defaults.provider ? data.defaults.model :
    definition?.defaultModel || "";
  if (local) $("goose-provider-description").textContent = "Chats use the model loaded in Local Models.";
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
  hintsSnapshot = null;
  $("goose-hints").disabled = $("goose-save-hints").disabled = true;
  try {
    const data = await json(`/api/goose/settings?provider=${encodeURIComponent(provider)}`);
    if (request !== settingsRequest || !gooseSettings.open) return;
    gooseProvider.replaceChildren();
    for (const item of data.providers) gooseProvider.add(new Option(item.providerName, item.providerId));
    gooseProvider.value = data.providers.some((item) => item.providerId === provider) ? provider : data.defaults.provider;
    gooseMode.replaceChildren(...Object.entries(data.modes)
      .map(([id, description]) => new Option(modeLabels[id] || description, id)));
    gooseMode.value = data.mode;
    autoNaming.checked = !data.disable_naming;
    describeMode();
    renderProvider(data);
    renderSettingsForms(data, saveSetting, settingsStatus);
    $("goose-hints-path").textContent = data.hints_path;
    const editable = typeof data.hints === "string" && data.hints_path && data.hints_version;
    if (editable) hintsSnapshot = { hints_path: data.hints_path, hints_version: data.hints_version };
    $("goose-hints").disabled = $("goose-save-hints").disabled = !editable;
    $("goose-hints-error").textContent = editable ? "" : data.hints_error || "Cannot verify this file. Saving is disabled.";
    $("goose-hints").value = data.hints ?? "";
    toolPermissionEditor.refresh();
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
gooseSettings.addEventListener("close", () => {
  if (gooseSettings.open) return;
  ++settingsRequest;
  if (document.activeElement === document.body) $("open-goose-settings").focus();
});
gooseMode.addEventListener("change", describeMode);
gooseProvider.addEventListener("change", () => void loadSettings(gooseProvider.value));
$("goose-mode-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (savingApproval) return;
  if (gooseMode.value !== "auto" || window.confirm("Allow Goose to use tools without asking? Goose can write files and run commands automatically.")) {
    savingApproval = true;
    const save = event.currentTarget.querySelector("button");
    save.disabled = true;
    try {
      await saveSetting("mode", { mode: gooseMode.value, disable_naming: !autoNaming.checked });
      await refresh(true);
    } finally {
      save.disabled = savingApproval = false;
    }
  }
});
$("goose-defaults-form").addEventListener("submit", (event) => {
  event.preventDefault();
  void saveSetting("defaults", { provider: gooseProvider.value, model: $("goose-default-model").value });
});
$("goose-hints-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const shown = hintsSnapshot;
  const save = $("goose-save-hints");
  if (!shown || save.disabled || $("goose-hints").disabled) return;
  save.disabled = true;
  settingsStatus("Saving hints…");
  try {
    const result = await json("/api/goose/settings", { action: "hints", ...shown, text: $("goose-hints").value });
    if (shown !== hintsSnapshot) return;
    shown.hints_version = result.hints_version;
    settingsStatus("Saved.");
  } catch (error) {
    if (shown === hintsSnapshot) settingsStatus(error.message, true);
  } finally {
    if (shown === hintsSnapshot) save.disabled = !shown.hints_version;
  }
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
  const chat = state.chat;
  if (chat?.session) {
    return chat.state === "ready" && !chat.model_blocked && !chat.engine_unavailable ?
      chat.attachment_types || [] : [];
  }
  if (!model.value) return [];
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
  const refs = Array.isArray(message.file_refs) ? message.file_refs : [];
  if (!files.length && !refs.length) return;
  const list = add(parent, "ul", "", "message-attachments hint");
  for (const path of refs) add(list, "li", "File reference: " + path);
  for (const file of files) add(list, "li", "Attachment: " + file.name);
}

function messageText(message) {
  const refs = message.file_refs;
  if (!Array.isArray(refs) || !refs.length) return message.text;
  const suffix = "Workspace file references (relative paths):\n" + refs.map(path => "- " + JSON.stringify(path)).join("\n");
  if (message.text === suffix) return "";
  return message.text.endsWith("\n\n" + suffix) ? message.text.slice(0, -suffix.length - 2) : message.text;
}

function updateHistoryActions(locked, available) {
  const choosing = savedChat?.needs_provider === true;
  $("resume-chat").disabled = Boolean(locked || !savedChat || (choosing && (!available || !state.defaults.provider)));
  $("resume-chat").textContent = savedChat?.resumable === false ? "Continue with fresh context" : "Continue chat";
  $("history-choose-provider").hidden = !choosing;
  $("history-load-model").hidden = !savedChat || choosing || savedChat.local === false ||
    state.localModels.includes(savedChat.model);
  // A model on this PC with nothing loaded: one click loads it and continues this chat; otherwise Find model.
  const loadable = savedChat && !$("history-load-model").hidden ? loadableProfile(savedChat.model) : null;
  $("history-load-model").textContent = loadable ? `Load ${loadable.title || savedChat.model} and continue` : "Find model";
  $("history-load-model").className = loadable ? "primary" : "secondary";
  $("resume-chat").className = loadable ? "secondary" : "primary";
  $("history-load-model").disabled = Boolean(locked && loadable);
  $("delete-chat").disabled = Boolean(state.acting || !savedChat || savedChat.id === state.chat?.session);
  $("rename-saved-chat").disabled = $("export-saved-chat").disabled = !savedChat;
}

function controls() {
  const { chat, acting } = state;
  const available = Boolean(state.defaults.provider && model.value) && state.models.includes(model.value);
  const missing = chat?.state === "missing";
  const starting = chat?.state === "starting";
  const active = Boolean(chat?.session);
  const usable = active ? chat.state === "ready" && !chat.model_blocked && !chat.engine_unavailable :
    available && !missing;
  const locked = acting || composer.inert || starting || chat?.busy || chat?.operating || state.configuring || state.sending;
  const modeChoice = $("chat-mode");
  const chatMode = (active ? chat.mode : modeChoice.value) === "chat";
  const emptyTitle = $("chat-empty-title");
  const title = missing ? "Set up Goose to start chatting" :
    chat?.model_blocked || chat?.engine_unavailable ? "Choose a model to continue this chat" :
    available || active ? (chatMode ? "Start a conversation" : "Start a conversation with Goose") :
    state.defaults.local ? "Load a model to start chatting" : "Choose a model to start chatting";
  if (emptyTitle.textContent !== title) emptyTitle.textContent = title;
  $("goose-setup").hidden = !missing;
  const hideModels = !state.defaults.local || available;
  if ($("chat-open-models").hidden !== hideModels) {
    $("chat-open-models").hidden = hideModels;
    renderQuickLoad();
  }
  model.hidden = active;
  model.disabled = !state.models.length || locked;
  updateModelPicker(chat, locked);
  newChat.disabled = !available || missing || locked;
  prompt.disabled = composer.inert || !usable || starting || chat?.operating || state.configuring ||
    chat?.state === "failed" || state.sending;
  const types = attachmentTypes();
  picker.accept = types.flatMap(kind => Object.entries(attachmentFormats[kind])
    .flatMap(([ext, mime]) => ["." + ext, mime])).join(",");
  const warning = $("chat-policy-error");
  warning.hidden = !chat?.policy_error;
  warning.textContent = chat?.policy_error ? chat.policy_error + " Sending is blocked." : "";
  const inputLocked = Boolean(chat?.policy_error || prompt.disabled || acting || attachments.some(({ kind }) => !types.includes(kind)));
  attachButton.disabled = Boolean(!usable || prompt.disabled || acting || !types.length);
  prompt.required = !attachments.length && !composerFeature?.refs.length;
  for (const { row } of attachments) row.querySelector("button").disabled = state.sending;
  $("send").disabled = inputLocked;
  $("send").textContent = chat?.busy ? "Queue draft" : "Send";
  const awaitingApproval = Boolean(chat?.busy && chat.tools?.some(tool => tool.permission));
  $("send").classList.toggle("primary", !awaitingApproval);
  $("send").classList.toggle("secondary", awaitingApproval);
  // The mode choice shows the open chat's mode and switches it, or picks the mode of the next chat.
  if (active && chat.mode && !state.modeSwitching) modeChoice.value = chat.mode_error ? "" : chat.mode;
  modeChoice.disabled = Boolean(state.modeSwitching || (active && (chat.recipe_active || !usable || locked || chat.state !== "ready")));
  // Chat mode is a plain chat without Goose's extensions, so the composer doesn't offer / commands and @ files.
  const modelId = chat?.model || model.value;
  const localModel = active ? chat.local : state.defaults.local;
  prompt.placeholder = chatMode ? `Message ${modelId && localModel ? modelTitle(modelId) : modelId || "the model"}` : "Message Goose · / commands · @ files";
  composerFeature?.render(chat, inputLocked);
  renderAttachmentStatus(types);
  for (const id of ["workspace-path", "workspace-browse", "workspace-apply"]) $(id).disabled = Boolean(locked);
  $("workspace-apply").textContent = chat?.session ? "Start chat in folder" : "Use folder";
  for (const edit of thread.querySelectorAll(".edit-prompt")) edit.disabled = prompt.disabled || acting || composer.inert || chat?.busy;
  stopReply.hidden = !chat?.busy;
  stopReply.disabled = acting || chat?.cancelling;
  stopContextNote.hidden = !chat?.cancel_resets_context;
  if (stopContextNote.hidden) stopReply.removeAttribute("aria-describedby");
  else stopReply.setAttribute("aria-describedby", stopContextNote.id);
  updateHistoryActions(locked, available);
  historyUI?.update(chat, Boolean(locked));
  const chatStatus = $("chat-state");
  const status = (chat?.failure === "disconnected") ? "Goose disconnected. Reopen this chat from History." :
    (missing || chat?.state === "failed") ? "Goose unavailable" :
    chat?.cancelling ? "Cancelling reply…" :
    chat?.busy ? "Goose is working…" :
    starting ? "Starting Goose…" :
    chat?.operating || state.modeSwitching ? "Applying chat changes…" :
    chat?.mode_error ? "Choose Chat or Agent again to verify tools." :
    chat?.policy_error ? "Check tool approval in Goose settings." :
    chat?.engine_unavailable ? "The model stopped. Choose a loaded model to continue this chat." :
    chat?.model_blocked ? "Apply a model before sending another message." :
    chat?.stop_reason === "cancelled" ? (chat.context_reset ? "Reply cancelled. The next turn starts with fresh context." :
      "Reply cancelled.") :
    chat?.context_reset ? "Goose will start the next turn with fresh context." :
    chat?.stop_reason === "max_tokens" ? "Goose reached the model’s reply limit." :
    chat?.state === "ready" && usable ? (chatMode ? "Chat is ready." : "Goose is ready.") :
    available ? (chatMode ? "Send a message to start chatting." : "Send a message to start a Goose session.") :
    state.defaults.local ? "Load a model to enable chat." : "Choose a default model in Goose settings to enable chat.";
  if (chatStatus.textContent !== status) chatStatus.textContent = status;
}

function renderMessages(messages) {
  const nearEnd = conversation.scrollHeight - conversation.scrollTop - conversation.clientHeight < 45;
  $("chat-empty").hidden = messages.length > 0;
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
      add(heading, "span", "Transcript only", "message-context").hidden = true;
      if (message.role === "goose") add(heading, "span", "", "hint message-model");
      heading.dataset.sandboxMessage = message.id;
      add(row, "div", "", "message-text formatted");
      rows.set(message.id, row);
    }
    row.classList.toggle("display-only", Boolean(message.display_only && (!state.chat?.busy || message.status)));
    row.querySelector(".message-context").hidden = !row.classList.contains("display-only");
    row.dataset.conversationGeneration = String(state.chat?.generation ?? 0);
    if (message.role === "goose") {
      const native = message.goose?.inference;
      row.querySelector(".message-model").textContent = modelLabel(message.model_selection || {
        provider: native?.provider, model: native?.resolvedModel || native?.requestedModel,
      });
    }
    const body = row.querySelector(".message-text");
    const text = messageText(message);
    if (row.messageText !== text) {
      row.messageText = text;
      if (message.role === "goose" && !message.literal) renderMarkdown(body, text);
      else body.textContent = text;
    }
    const files = JSON.stringify([message.file_refs, message.images, message.attachments]);
    if (row.messageFiles !== files) {
      row.messageFiles = files;
      row.querySelector(".message-attachments")?.remove();
      recordAttachments(row, message);
    }
    renderContextMessage(row, message);
    conversationUI.actions(row.querySelector(".message-heading"), message, state.chat);
    if (message.status && !row.querySelector(".edit-prompt")) {
      const edit = add(row, "button", `Edit ${message.status} prompt`, "secondary edit-prompt");
      edit.type = "button";
      edit.addEventListener("click", async () => {
        const session = state.chat?.session;
        if (hasDraft() && !await confirmDraftReplacement()) return;
        if (!edit.isConnected || state.chat?.session !== session || state.sending) return;
        for (const attachment of [...attachments]) removeAttachment(attachment);
        attachmentError = "";
        prompt.value = messageText(message);
        composerFeature.clear();
        if (Array.isArray(message.file_refs)) composerFeature.refs = message.file_refs.slice(0, 8);
        composerFeature.renderRefs();
        const files = [...(message.images || []), ...(message.attachments || [])];
        if (files.length) composerFeature.say("Reattach any original files you want to send: " +
          files.map(file => file.name).join(", "));
        controls();
        prompt.focus();
      });
    }
  }
  renderContextNotices(thread, messages, state.chat?.context?.notices || [], rows);
  const approval = toolTranscript.render(state.chat, messages, rows);
  if (nearEnd) {
    if (approval) revealApproval(approval);
    else conversation.scrollTop = conversation.scrollHeight;
  }
}

function applyChange(path, body) {
  return applyChatChange(path, body, render);
}

async function command(action, body) {
  if (state.acting) return false;
  state.acting = true;
  displayError("");
  controls();
  try {
    if (action === "mode") {
      await applyChange("/api/chat/mode", body);
      return true;
    }
    const result = await json(action === "elicitation" ? "/api/goose/elicitation" : `/api/chat/${action}`, body);
    await refresh(true);
    return action === "session" ? result?.session : true;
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

function resetHistoryDetail() {
  detailRequest++;
  clearHistoryDetail();
}

// Drop the shown chat as an action target, synchronously. Resume, Delete (and its pending
// confirmation), Rename, Export and Find model then can't reach it while another chat loads,
// or after that load fails.
function clearHistoryDetail() {
  savedChat = undefined;
  deletePending = false;
  historyUI.select(null);
  $("history-detail").hidden = true;
  $("saved-title").textContent = "";
  $("saved-model").textContent = "";
  $("saved-messages").replaceChildren();
  $("delete-chat").textContent = "Delete chat";
  updateHistoryActions();
}

async function showHistory(id) {
  if (!$("history").open) return;
  resetHistoryDetail();
  const request = detailRequest;
  $("history-list").replaceChildren();
  historyStatus("Loading saved chats…");
  await historyUI.refreshList();
  if (id && request === detailRequest && $("history").open) await showSavedChat(id);
}

function openHistory(id) {
  if (!$("history").open) $("history").showModal();
  $("history-search").value = "";
  return showHistory(id);
}

function showFound(result) {
  findPage = result?.page;
  CSS.highlights?.delete("sandbox-find-match");
  if (!state.chat) return;
  renderMessages(findPage?.messages || state.chat.messages);
  for (const [id, row] of rows) row.classList.toggle("history-hit", id === result?.anchor);
  const row = rows.get(result?.anchor);
  const highlight = result && row ? highlightFind(row.querySelector(".message-text"), result) : null;
  (highlight?.startContainer.parentElement || row)?.scrollIntoView({ block: "center" });
}

function highlightFind(body, { text, ordinal }) {
  if (!body || !text || !CSS.highlights || !window.Highlight) return null;
  const iterator = document.createTreeWalker(body, NodeFilter.SHOW_TEXT);
  const pieces = [];
  let raw = "";
  while (iterator.nextNode()) {
    const element = iterator.currentNode;
    pieces.push({ element, offset: raw.length });
    raw += element.data;
  }
  const escaped = text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const matches = raw.matchAll(new RegExp(escaped, "giu"));
  let hit;
  for (let index = 0; index <= ordinal; index++) hit = matches.next().value;
  if (!hit || !hit[0].length) return null;
  const start = pieces.findLast(({ offset }) => offset <= hit.index);
  const endOffset = hit.index + hit[0].length;
  const end = pieces.findLast(({ offset }) => offset < endOffset);
  if (!start || !end) return null;
  const range = new Range();
  range.setStart(start.element, hit.index - start.offset);
  range.setEnd(end.element, endOffset - end.offset);
  CSS.highlights.set("sandbox-find-match", new Highlight(range));
  return range;
}

async function showSavedChat(id, { start, anchor } = {}) {
  if (!$("history").open) return;
  const request = ++detailRequest;
  historyStatus("");
  if (savedChat?.id !== id) {
    clearHistoryDetail();
    for (const row of $("history-list").querySelectorAll("button")) {
      row.setAttribute("aria-pressed", String(row.dataset.chat === id));
    }
  }
  try {
    const params = new URLSearchParams({ id });
    if (anchor) params.set("anchor", anchor);
    else if (start !== undefined) params.set("start", start);
    const chat = await json("/api/goose/history/detail?" + params);
    if (request !== detailRequest || !$("history").open) return;
    savedChat = chat;
    deletePending = false;
    $("delete-chat").textContent = "Delete chat";
    $("saved-title").textContent = chat.title;
    $("saved-model").textContent = chat.needs_provider ?
      [chat.model, chat.resumable ? "Choose a provider and model to resume." :
        "Choose a provider and model to continue with fresh context."].filter(Boolean).join(" · ") :
      chat.local === false ? `${chat.model} · ${chat.provider}` :
        state.localModels.includes(chat.model) ? modelTitle(chat.model) : `Load ${modelTitle(chat.model)} to continue this chat.`;
    if (chat.working_folder) $("saved-model").textContent += ` · ${chat.working_folder}`;
    const messages = $("saved-messages");
    messages.replaceChildren();
    const savedRows = new Map();
    for (const message of chat.messages) {
      const row = add(messages, "article", "", `message ${message.role}`);
      const heading = add(row, "header", "", "message-heading");
      heading.dataset.sandboxMessage = message.id;
      add(heading, "strong", message.role === "goose" ? "Goose" : "You");
      if (message.display_only) add(row, "span", "Transcript only", "hint");
      if (message.time) add(heading, "small", new Date(message.time).toLocaleString(), "hint");
      const content = add(row, "div", "", "formatted");
      if (message.role === "goose" && !message.literal) renderMarkdown(content, message.text);
      else content.textContent = messageText(message);
      renderContextMessage(row, message);
      if (message.id === anchor) row.classList.add("history-hit");
      recordAttachments(row, message);
      savedRows.set(message.id, row);
    }
    renderContextNotices(messages, chat.messages, (chat.events || [])
      .filter(({ kind }) => kind === "context_notice").map(({ time, data }) => ({ ...data, time })), savedRows);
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
    historyUI.select(chat);
    for (const row of $("history-list").querySelectorAll("button")) {
      row.setAttribute("aria-pressed", String(row.dataset.chat === id));
    }
    $("saved-title").tabIndex = -1;
    $("saved-title").focus();
    messages.scrollTop = 0;
    messages.querySelector(".history-hit")?.scrollIntoView({ block: "nearest" });
    controls();
  } catch (error) {
    if (request === detailRequest && $("history").open) historyStatus(error.message, true);
  }
}

function render(chat) {
  const previous = state.chat;
  if (previous?.revision === chat.revision || previous?.revision > chat.revision) return;
  state.chat = chat;
  if ((previous?.session || composer.inert) && previous?.session !== chat.session && !state.sending) {
    prompt.value = "";
    for (const attachment of [...attachments]) removeAttachment(attachment);
    attachmentError = "";
    composerFeature.clear();
    composerFeature.editing = null;
  }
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
  if (chat.session !== previous?.session) findPage = null;
  // State, controls and listeners stay current (Stop and cancellation work from any page), but
  // the transcript is painted only while Sandbox is on screen. paintSandbox catches up on return.
  if (sandboxShown()) paintTranscript();
  else transcriptStale = true;
  conversationUI.update(chat);
  controls();
  $("chat").dispatchEvent(new CustomEvent("sandboxchange", { detail: chat }));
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

$("chat").addEventListener("sandboxrefresh", () => void refresh(true));

function sandboxShown() {
  return !document.hidden && !$("chat").hidden;
}

function paintTranscript() {
  transcriptStale = false;
  renderMessages(findPage?.messages || state.chat.messages);
  toolPermissionEditor.refresh();
}

function paintSandbox() {
  if (!sandboxShown()) return;
  if (transcriptStale && state.chat) {
    paintTranscript();
    controls();
  }
  void refresh();
}
new MutationObserver(paintSandbox).observe($("chat"), { attributes: true, attributeFilter: ["hidden"] });
document.addEventListener("visibilitychange", paintSandbox);

// The fast cadence is only for a reply streaming on screen. Hidden, chat state still refreshes
// at the idle rate so cancellation and busy state stay current for the other pages.
async function poll() {
  if (!document.hidden) await refresh();
  const fast = sandboxShown() && (state.chat?.busy || state.chat?.state === "starting");
  setTimeout(poll, fast ? 220 : 1_100);
}

async function bind(workspace = state.workspace) {
  // From an open chat, a new chat starts in Chat; otherwise it takes the chosen mode.
  const mode = state.chat?.session ? "chat" : $("chat-mode").value;
  const { provider, local } = state.defaults;
  if (!provider || !model.value || !state.models.includes(model.value)) return false;
  const expected = { provider, local, model: model.value, mode };
  const session = await command("session", { ...expected, workspace, if_empty: !state.chat?.session });
  if (!session) return false;
  const deadline = performance.now() + 45_000;
  while (state.chat?.state === "starting" && performance.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 220));
    await refresh();
  }
  const chat = state.chat;
  if (chat?.state === "ready" && chat.session === session && !chat.operating && !chat.policy_error &&
      !chat.model_blocked && !chat.engine_unavailable && matches(chat, expected)) return { session, expected };
  displayError(chat?.error || "Goose could not confirm this chat. Review the provider, model and mode before sending.");
  return false;
}

function matches(chat, expected) {
  return chat?.provider === expected.provider && chat.local === expected.local &&
    chat.model === expected.model && chat.mode === expected.mode;
}

function workspaceStatus(message, failed = false) {
  const status = $("workspace-status");
  const field = $("workspace-path").value.trim();
  if (!failed && field && /^(?:Goose is working in|The next chat will use) /.test(message) && message.endsWith(field)) message = "";
  status.textContent = message;
  status.classList.toggle("error", failed);
  const current = state.chat?.workspace || state.workspace;
  $("workspace-summary").textContent = current ? `Working folder · ${current.split(/[\\/]/).at(-1) || current}` : "Working folder";
  $("workspace-summary").title = current || "";
}

async function applyWorkspace(raw, opener) {
  let restoreFocus = false;
  state.configuring = true;
  controls();
  try {
    const folder = raw.trim();
    const { path } = await json(`/api/working-folder?path=${encodeURIComponent(folder)}`);
    const existing = state.chat?.session;
    if (existing && path !== state.workspace) {
      if (!await confirmNewChat() || state.chat?.session !== existing) {
        restoreFocus = true;
        return;
      }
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
    if (restoreFocus) (opener.disabled ? $("chat-title") : opener).focus();
  }
}

function statusMessage(path) {
  if (state.chat?.workspace) return `Goose is working in ${state.chat.workspace}`;
  return path ? `The next chat will use ${path}` : "The next chat will use a desktop session folder.";
}

function hasDraft() {
  return Boolean(prompt.value || attachments.length || composerFeature?.refs.length);
}

// Check the live draft after any model load or recipe review. Keep it intact until the switch succeeds.
export function beginChatSwitch() {
  if (composer.inert || state.sending || state.acting || state.configuring) return null;
  if (hasDraft() && !window.confirm("Discard your unsent message, attachments and file references to switch chats?")) return null;
  composer.inert = true;
  controls();
  return async (refreshed = false) => {
    try {
      if (!refreshed) await refresh(true);
    } finally {
      composer.inert = false;
      controls();
    }
  };
}

function historySource() {
  return { session: state.chat?.session ?? null, revision: state.chat?.revision };
}

async function resumeHistory(body, source) {
  const current = historySource();
  if (!Number.isInteger(source.revision) || current.session !== source.session || current.revision !== source.revision ||
      state.chat.busy || state.chat.operating || state.chat.state === "starting") {
    displayError("The current chat changed or is busy. Review it before continuing from History.");
    return false;
  }
  const finish = beginChatSwitch();
  if (!finish) return false;
  let resumed = false;
  try {
    resumed = await command("resume", { ...body, source });
    return resumed;
  } finally {
    await finish(resumed);
  }
}

async function confirmDraftChange(dialog, choice) {
  // Esc removes "open" before the browser delivers close. Keep the first
  // choice isolated until its close event has actually been consumed.
  if (dialog.open || dialog.dataset.pending) return false;
  dialog.returnValue = "";
  dialog.showModal();
  dialog.dataset.pending = "true";
  await new Promise((resolve) => dialog.addEventListener("close", resolve, { once: true }));
  delete dialog.dataset.pending;
  return dialog.returnValue === choice;
}

function confirmDraftReplacement() {
  return confirmDraftChange($("replace-draft-dialog"), "replace");
}

// The current conversation is saved in History, so ask only if an unsent draft would be cleared.
async function confirmNewChat() {
  return !hasDraft() || confirmDraftChange(newChatDialog, "start");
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
  state.localModels = detail.chat_models ?? detail.models;
  state.attachmentModels = detail.attachment_models || {};
  renderModelChoices();
});
void loadDefaults();
model.addEventListener("change", controls);
$("chat-mode").addEventListener("change", async () => {
  const chat = state.chat, mode = $("chat-mode").value;
  if (!chat?.session || (chat.mode === mode && !chat.mode_error)) return controls();
  // Applies from the next message; the model re-reads the conversation once.
  state.modeSwitching = true;
  try {
    await command("mode", { session: chat.session, mode });
  } finally {
    state.modeSwitching = false;
    controls();
  }
});
historyUI = createHistory({
  showSaved: showSavedChat, openHistory, historyStatus, refreshChat: () => refresh(true), showFound,
});
const conversationUI = createConversation({ openHistory, refreshChat: () => refresh(true) });
$("open-history").addEventListener("click", () => void openHistory());
$("close-history").addEventListener("click", () => $("history").close());
$("history").addEventListener("close", () => {
  if ($("history").open) return;
  resetHistoryDetail();
  historyStatus("");
  $("open-history").focus();
});
$("history-load-model").addEventListener("click", () => {
  if (!savedChat) return;
  const { id, model: chatModel } = savedChat;
  const loadable = loadableProfile(chatModel);
  $("history").close();
  if (!loadable) {
    void findModelProfile(chatModel);
    return;
  }
  location.hash = "chat";
  const source = historySource();
  void loadAndContinue(chatModel, () => resumeHistory({ id }, source));
});
$("history-choose-provider").addEventListener("click", () => {
  $("history").close();
  $("open-goose-settings").click();
});
$("resume-chat").addEventListener("click", async () => {
  if (!savedChat) return;
  const body = { id: savedChat.id };
  if (savedChat.needs_provider) {
    const { local, provider } = state.defaults;
    const label = modelLabel({ provider, model: model.value });
    const action = savedChat.resumable ? "Resume this chat" : "Continue with fresh context";
    const sharing = local ? "" : " This provider will receive the conversation and compatible attachments.";
    if (!window.confirm(`${action} using ${label}?` + sharing)) return;
    body.providerSelection = { local, provider, model: model.value };
  }
  if (await resumeHistory(body, historySource())) $("history").close();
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
  if (await command("delete", { id: savedChat.id })) {
    await showHistory();
    void historyUI.refreshRecent();
  } else historyStatus($("chat-error").textContent, true);
});
newChat.addEventListener("click", async () => {
  const existing = state.chat?.session;
  if (await confirmNewChat() && !newChat.disabled && state.chat?.session === existing && await bind()) {
    prompt.focus();
  } else {
    (newChat.disabled ? $("chat-title") : newChat).focus();
  }
});
$("workspace-form").addEventListener("submit", (event) => {
  event.preventDefault();
  void applyWorkspace($("workspace-path").value, $("workspace-apply"));
});
$("workspace-browse").addEventListener("click", () => {
  chooseWorkingFolder($("workspace-path").value, (path) => {
    void applyWorkspace(path, $("workspace-browse"));
  });
});
stopReply.addEventListener("click", () => void command("cancel", { session: state.chat?.session }));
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
composerFeature = new SandboxComposer({
  root: $("chat"), mount: $("chat").querySelector('[data-sandbox-mount="composer"]'), field, input: prompt, json, refresh,
  controls, chat: () => state.chat, workspace: () => state.chat?.workspace || state.workspace, submit: submitDraft,
});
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
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && !event.defaultPrevented) {
    event.preventDefault();
    if (!$("send").disabled) $("chat-form").requestSubmit();
  }
});
composer.addEventListener("submit", (event) => {
  event.preventDefault();
  void submitDraft(state.chat?.busy ? "queue" : "send");
});

async function submitDraft(action) {
  const text = prompt.value.trim();
  if ((!text && !attachments.length && !composerFeature.refs.length) || $("send").disabled || state.sending) return;
  if (text.startsWith("/prompt <name> ")) {
    composerFeature.say("Enter the MCP prompt name.", true);
    prompt.focus();
    return;
  }
  let session = state.chat?.session;
  let expected = session && { provider: state.chat.provider, local: state.chat.local,
    model: state.chat.model, mode: state.chat.mode };
  const run = state.chat?.composer?.run_id;
  const pendingFiles = [...attachments];
  const data = composerFeature.payload(text, pendingFiles);
  state.sending = true;
  attachmentError = "";
  displayError("");
  composerFeature.say("");
  composerFeature.closeMenu();
  controls();
  try {
    if (action === "send" && !session) {
      const bound = await bind();
      if (!bound) return;
      ({ session, expected } = bound);
    }
    if (pendingFiles.some(({ kind }) => !attachmentTypes().includes(kind))) {
      throw new Error("Remove the unsupported attachment before sending.");
    }
    const files = await Promise.all(pendingFiles.map(encodeAttachment));
    if (state.chat?.session !== session || !matches(state.chat, expected) || state.chat.policy_error) {
      displayError("The chat changed. Review your draft before sending.");
      return;
    }
    if (await composerFeature.act(action, { ...data, attachments: files, run_id: run, expectedSelection: expected }, session)) {
      if (state.chat?.session !== session) return;
      // An explicit send follows the new turn, even after expanding details on an older reply.
      // Background updates and queued drafts still respect the reader's scroll position.
      if (action === "send" && !thread.querySelector(".permission")) conversation.scrollTop = conversation.scrollHeight;
      prompt.value = "";
      for (const attachment of [...attachments]) removeAttachment(attachment);
      composerFeature.clear();
    }
  } catch (error) {
    await refresh(true);
    if (state.chat?.session !== session) return;
    if (action === "steer") composerFeature.recovering = true;
    composerFeature.say(error.message, true);
  } finally {
    state.sending = false;
    controls();
  }
}
void poll();
