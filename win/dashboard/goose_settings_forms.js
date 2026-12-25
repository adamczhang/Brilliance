import { json } from "./dashboard.js";

const byId = (id) => document.getElementById(id);
const settingsHost = byId("goose-structured-settings");
const chatDialog = byId("chat-extensions");
const chatButton = byId("chat-extensions-button");
const inventoryHost = byId("chat-extension-inventory");
const liveStatus = byId("chat-extensions-status");
let currentChat;
let updating = false;
let shownRevision;
let settingsBusy = false;

function node(parent, tag, text = "", className = "") {
  const element = document.createElement(tag);
  element.textContent = text;
  if (className) element.className = className;
  parent.append(element);
  return element;
}

function button(parent, text, action, className = "secondary") {
  const element = node(parent, "button", text, className);
  element.type = "button";
  element.addEventListener("click", action);
  return element;
}

function section(parent, name, id) {
  const details = node(parent, "details", "", "model-section");
  details.id = id;
  node(details, "summary", name);
  return details;
}

function field(parent, label, { value = "", type = "text", max = 1024, required = false } = {}) {
  const input = node(node(parent, "label", label), "input");
  input.type = type;
  input.spellcheck = false;
  input.autocomplete = "off";
  input.required = required;
  if (type === "checkbox") {
    input.checked = value === true;
    input.parentElement.className = "extension-toggle";
    input.parentElement.prepend(input);
  } else {
    input.value = value;
    input.maxLength = max;
  }
  return input;
}

function select(parent, label, options) {
  const element = node(node(parent, "label", label), "select");
  for (const [value, name] of options) element.add(new Option(name, value));
  return element;
}

function inputRows(parent, title, items, build, limit, blank, addLabel) {
  const group = node(parent, "fieldset", "", "goose-form-group");
  node(group, "legend", title);
  const host = node(group, "div", "", "goose-form-grid");
  const rows = new Map();
  const add = (item) => {
    const row = node(host, "div", "", "goose-form-row");
    rows.set(row, build(row, item));
    const remove = button(row, "Remove", () => {
      rows.delete(row);
      row.remove();
      more.disabled = false;
      (rows.keys().next().value?.querySelector("input") || more).focus();
    }, "quiet");
    remove.setAttribute("aria-label", "Remove " + title.toLowerCase() + " row");
    return row;
  };
  const more = button(group, addLabel, () => {
    const row = add(blank);
    more.disabled = rows.size >= limit;
    row.querySelector("input").focus();
  });
  for (const item of items.slice(0, limit)) add(item);
  more.disabled = rows.size >= limit;
  return () => [...rows.values()].map((read) => read());
}

function extensionDetails(item) {
  const parts = [];
  if (item.transport === "stdio") {
    parts.push("Runs " + item.command);
    if (item.args?.length) parts.push("Arguments " + item.args.map((arg) => JSON.stringify(arg)).join(" "));
    if (item.args === null) parts.push("Includes saved private arguments");
    if (item.env_keys?.length) parts.push("Environment keys " + item.env_keys.join(", "));
  } else if (item.transport === "http") {
    parts.push(item.endpoint ? "Connects to " + item.endpoint : "Connects to a saved private endpoint");
    if (item.header_names?.length) parts.push("HTTP headers " + item.header_names.join(", "));
  } else {
    parts.push("Runs inside the bundled Goose engine");
  }
  return parts.join("\n");
}

function describeExtension(host, item) {
  node(host, "strong", item.name);
  if (item.description) node(host, "p", item.description, "hint");
  node(host, "p", extensionDetails(item), "hint goose-extension-details");
}

function editor(parent, title, onCancel) {
  parent.replaceChildren();
  const form = node(parent, "form", "", "goose-structured-editor goose-form-grid");
  const heading = node(form, "h3", title);
  heading.tabIndex = -1;
  const buttons = node(form, "div", "", "input-row");
  const save = node(buttons, "button", "Save", "primary");
  save.type = "submit";
  button(buttons, "Cancel", onCancel, "quiet");
  const fields = document.createElement("div");
  fields.className = "goose-form-grid";
  form.insertBefore(fields, buttons);
  heading.focus();
  return { form, fields };
}

function extensionEditor(parent, item, save, close) {
  const { form, fields } = editor(parent, item ? "Edit extension" : "Add an MCP extension", close);
  const review = node(parent, "dialog", "", "goose-extension-review");
  const heading = node(review, "h3", "Review extension");
  heading.id = "goose-extension-review-title";
  review.setAttribute("aria-labelledby", heading.id);
  const scope = node(review, "p");
  const summary = node(review, "p", "", "goose-extension-details");
  const actions = node(review, "div", "", "input-row");
  const back = button(actions, "Back", () => review.close(), "quiet");
  back.autofocus = true;
  let pending;
  button(actions, "Confirm save", () => {
    const body = pending;
    review.close();
    clearSecrets(form);
    void save("extension-save", body);
  }, "primary");
  review.addEventListener("close", () => {
    pending = undefined;
    summary.textContent = "";
  });
  const type = select(fields, "Transport", [["stdio", "stdio"], ["http", "Streamable HTTP"]]);
  const name = field(fields, "Extension name", { value: item?.name, max: 64, required: true });
  const description = field(fields, "Description", { value: item?.description, max: 240 });
  const timeout = field(fields, "Timeout in seconds", { type: "number", value: item?.timeout ?? 60, required: true });
  timeout.min = 1;
  timeout.max = 3600;
  if (item) {
    type.value = item.transport;
    type.disabled = true;
    name.readOnly = true;
  }
  const transport = node(fields, "div", "", "goose-form-grid");
  let read;
  function transportFields() {
    transport.replaceChildren();
    if (type.value === "stdio") {
      const command = field(transport, "Executable", { value: item?.command, required: true });
      const keep = item?.args === null
        ? field(transport, "Keep the saved private arguments", { type: "checkbox", value: true }) : null;
      const args = inputRows(transport, "Arguments", item?.args || [], (row, value) => {
        const input = field(row, "Argument", { value, max: 2048 });
        return () => input.value;
      }, 64, "", "Add argument");
      node(transport, "p", "Enter one argument per field. Use environment keys for secrets.", "hint");
      const env = inputRows(transport, "Environment keys", (item?.env_keys || []).map((name) => ({ name })),
        secretRow("Key name"), 32, {}, "Add environment key");
      read = () => ({ command: command.value, args: args(), keep_args: keep?.checked === true, env: env() });
    } else {
      const endpoint = field(transport, "Endpoint URL", { value: item?.endpoint, type: "url", required: true, max: 2048 });
      const headers = inputRows(transport, "HTTP headers", (item?.header_names || []).map((name) => ({ name })),
        secretRow("Header name"), 32, {}, "Add header");
      read = () => ({ endpoint: endpoint.value, headers: headers() });
    }
  }

  type.addEventListener("change", transportFields);
  transportFields();
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const details = read();
    const body = { ...(item ? { key: item.key } : {}), name: name.value, description: description.value,
      transport: type.value, timeout: Number(timeout.value), ...details };
    const target = { ...body, env_keys: details.env?.map(({ name }) => name),
      header_names: details.headers?.map(({ name }) => name) };
    if (body.keep_args) target.args = null;
    pending = body;
    scope.textContent = item?.enabled ? "This change affects new chats." : "This saves the setup for later use.";
    summary.textContent = extensionDetails(target);
    review.showModal();
  });
}

function secretRow(label) {
  return (row, item) => {
    const name = field(row, label, { value: item.name, required: true, max: 128 });
    const value = field(row, "New secret value", { type: "password", max: 4096 });
    value.placeholder = item.name ? "Leave blank to keep the saved value" : "Enter a value";
    return () => ({ name: name.value, value: value.value });
  };
}

function clearSecrets(parent) {
  for (const field of parent.querySelectorAll('input[type="password"]')) field.value = "";
}

function providerEditor(parent, item, save, status, close) {
  const { form, fields } = editor(parent, item ? "Edit custom provider" : "Add a custom provider", close);
  const templateState = { id: null };
  const settings = node(fields, "div", "", "goose-form-grid");
  let read;
  let templateRequest = 0;
  function providerFields(values = {}) {
    settings.replaceChildren();
    const name = field(settings, "Display name", { value: values.name, max: 80, required: true });
    const engine = select(settings, "API format", [["openai", "OpenAI"], ["anthropic", "Anthropic"], ["ollama", "Ollama"]]);
    if (values.engine) engine.value = values.engine;
    const endpoint = field(settings, "Endpoint URL", { value: values.endpoint, type: "url", max: 2048, required: true });
    const basePath = field(settings, "API path (optional)", { value: values.base_path, max: 512 });
    const requiresKey = field(settings, "Requires an API key", { type: "checkbox", value: values.requires_auth ?? true });
    const keyLabel = values.key_field ? "API key (" + values.key_field + ")" : "API key";
    const key = field(settings, keyLabel, { type: "password", max: 4096 });
    if (values.key_set) key.placeholder = "Leave blank to keep the saved key";
    function keyState() {
      key.disabled = !requiresKey.checked;
      key.required = requiresKey.checked && !values.key_set;
      if (!requiresKey.checked) key.value = "";
    }
    requiresKey.addEventListener("change", keyState);
    keyState();
    const models = inputRows(settings, "Models", values.models?.length ? values.models : [{}], (row, item) => {
      const id = field(row, "Model ID", { value: item.id, required: true, max: 256 });
      const vision = field(row, "Accepts images", { value: item.vision, type: "checkbox" });
      return () => ({ id: id.value, vision: vision.checked });
    }, 48, {}, "Add model");
    read = () => ({ ...(item ? { id: item.id } : {}), name: name.value, engine: engine.value,
      endpoint: endpoint.value, base_path: basePath.value, requires_auth: requiresKey.checked,
      api_key: key.value, models: models(), template_id: templateState.id });
  }

  if (!item) {
    const template = select(fields, "Provider template (optional)", [["", "Manual setup"]]);
    fields.insertBefore(template.parentElement, settings);
    void json("/api/goose/custom-providers").then(({ templates }) => {
      if (!form.isConnected) return;
      for (const row of templates) template.add(new Option(row.name, row.id));
    }).catch((error) => { if (form.isConnected) status(error.message, true); });
    template.addEventListener("change", async () => {
      const ticket = ++templateRequest;
      templateState.id = null;
      if (!template.value) {
        providerFields();
        return;
      }
      try {
        const selected = await json("/api/goose/custom-providers?template=" + encodeURIComponent(template.value));
        if (!form.isConnected || ticket !== templateRequest) return;
        templateState.id = selected.template_id;
        providerFields(selected);
      } catch (error) {
        if (ticket === templateRequest && form.isConnected) status(error.message, true);
      }
    });
  }
  providerFields(item ?? undefined);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const values = read();
    const trigger = event.submitter || form.querySelector("button[type=submit]");
    const review = node(form, "dialog", "", "goose-provider-review");
    review.setAttribute("aria-labelledby", "provider-review-title");
    node(review, "h2", "Save custom provider").id = "provider-review-title";
    node(review, "p", "Save " + values.name + " as a provider that connects to " + values.endpoint + "?");
    const actions = node(review, "div", "", "actions");
    button(actions, "Cancel", () => review.close()).autofocus = true;
    button(actions, "OK", () => {
      review.close("save");
      clearSecrets(form);
      void save("custom-provider-save", values);
    }, "primary");
    // WebView2 may group nested dialogs into a single Escape action.
    // Dismiss just this review and leave the editor and its draft intact.
    review.addEventListener("keydown", event => {
      if (event.key !== "Escape" || event.isComposing) return;
      event.preventDefault();
      event.stopPropagation();
      review.close();
    });
    review.addEventListener("close", () => {
      review.remove();
      if (review.returnValue !== "save" && trigger?.isConnected) trigger.focus();
    }, { once: true });
    review.showModal();
  });
}

export function renderSettingsForms(data, persist, status) {
  const old = new Set([...settingsHost.querySelectorAll("details[open]")].map(({ id }) => id));
  settingsHost.replaceChildren();
  const save = async (action, fields) => {
    if (settingsBusy) return false;
    settingsBusy = true;
    settingsHost.inert = true;
    try {
      return await persist(action, fields);
    } finally {
      settingsBusy = false;
      settingsHost.inert = false;
    }
  };
  const providers = section(settingsHost, "Custom providers", "goose-custom-providers");
  const extensions = section(settingsHost, "Extensions", "goose-default-extensions");
  for (const panel of [extensions, providers]) panel.open = old.has(panel.id);
  node(extensions.querySelector("summary"), "span", "Defaults for new chats", "hint");
  node(extensions, "p", "For DeepSeek Computer Use, open Extensions in an Agent chat. Each connection needs your confirmation.", "hint");
  const formHost = node(extensions, "div");
  const add = button(extensions, "Add an MCP extension",
    () => extensionEditor(formHost, null, save, () => { formHost.replaceChildren(); add.focus(); }));
  const installed = data.extensions.extensions;
  const cards = node(extensions, "div", "", "goose-extension-grid");
  for (const item of installed) {
    const row = node(cards, "article", "", "goose-extension-card");
    describeExtension(row, item);
    const actions = node(row, "div", "", "input-row");
    const enabled = field(actions, "Default for new chats", { type: "checkbox", value: item.enabled });
    enabled.addEventListener("change", async () => {
      if (enabled.checked && !window.confirm("Enable for new chats?\n\n" + extensionDetails(item))) {
        enabled.checked = item.enabled;
        return;
      }
      if (!await save("extension", { key: item.key, enabled: enabled.checked })) enabled.checked = item.enabled;
    });
    if (!item.catalog_id && ["stdio", "http"].includes(item.transport)) {
      const edit = button(actions, "Edit", () =>
        extensionEditor(formHost, item, save, () => { formHost.replaceChildren(); edit.focus(); }));
    }
    button(actions, "Uninstall", () => {
      if (window.confirm("Uninstall " + item.name + " from the extension defaults?")) {
        void save("extension-remove", { key: item.key });
      }
    }, "quiet");
  }
  for (const card of data.extensions.catalog) {
    if (installed.some((item) => item.key === card.id)) continue;
    const row = node(cards, "article", "", "goose-extension-card");
    node(row, "strong", card.name);
    node(row, "p", card.description, "hint");
    if (!card.available) {
      node(row, "p", "Unavailable in this Goose installation.", "hint");
      continue;
    }
    button(row, "Install", () => {
      const source = card.source === "native" ? "Brilliance Desktop" : "the bundled Goose engine";
      if (window.confirm("Install " + card.name + " from " + source + "? It will start disabled.")) {
        void save("extension-install", { key: card.id });
      }
    });
  }

  const providerHost = node(providers, "div");
  const create = button(providers, "Add a custom provider",
    () => providerEditor(providerHost, null, save, status, () => { providerHost.replaceChildren(); create.focus(); }));
  for (const provider of data.providers.filter(({ providerId }) => providerId.startsWith("custom_"))) {
    const row = node(providers, "div", "", "goose-extension-card");
    node(row, "strong", provider.providerName);
    const actions = node(row, "div", "", "input-row");
    const edit = button(actions, "Edit", async () => {
      try {
        const item = await json("/api/goose/custom-providers?id=" + encodeURIComponent(provider.providerId));
        if (edit.isConnected && byId("goose-settings").open) {
          providerEditor(providerHost, item, save, status, () => { providerHost.replaceChildren(); edit.focus(); });
        }
      } catch (error) {
        status(error.message, true);
      }
    });
    button(actions, "Remove", () => {
      if (window.confirm("Remove " + provider.providerName + " from Goose?")) {
        void save("custom-provider-remove", { id: provider.providerId });
      }
    }, "quiet");
  }
}

function canChange(chat) {
  return chat?.state === "ready" && !chat.busy && !chat.operating && Boolean(chat.session);
}

function liveMessage(message, failed = false) {
  liveStatus.textContent = message;
  liveStatus.classList.toggle("error", failed);
}

function computerUseCard(offer, session) {
  const row = node(inventoryHost, "article", "", "goose-extension-card");
  node(row, "strong", "DeepSeek Computer Use");
  if (offer.unavailable) {
    node(row, "p", offer.unavailable, "hint");
    return;
  }
  const warning = "Goose can see and control approved apps, including clicking and typing. " +
    "Window contents may reach your model provider. Check each app request before approving.";
  node(row, "p", warning);
  node(row, "p", "Use DeepSeek-V4.1-Flash-1214 or later. Queued prompts pause while connected.", "hint");
  const details = offer.command + " --profile cua-mcp\nDSH_CUA_CONSENT=elicit";
  node(row, "p", details, "hint goose-extension-details");
  button(row, "Connect for this chat", () => {
    if (window.confirm("Connect DeepSeek Computer Use for this Agent session?\n\n" + warning +
        "\n\nOnly continue if you trust this installation.\n" + details)) {
      void loadInventory(session, { action: "add", key: "dsh_cua", confirmed: true, consent: offer.consent });
    }
  });
}

function renderInventory(data, session) {
  inventoryHost.replaceChildren();
  node(inventoryHost, "h3", "This chat");
  if (!data.active.length) node(inventoryHost, "p", "No extensions selected.", "hint");
  for (const item of data.active) {
    const row = node(inventoryHost, "article", "", "goose-extension-card");
    describeExtension(row, item);
    node(row, "p", item.loaded ? "Loaded" : "Load failed", item.loaded ? "hint" : "hint error");
    if (item.key === "dsh_cua") {
      node(row, "p", "Check each app request. Remove Computer Use when you finish to disconnect it.", "hint");
    }
    button(row, "Remove", () => void loadInventory(session, { action: "remove", key: item.key }));
  }
  if (data.failed.some((key) => !data.active.some((item) => item.key === key))) {
    node(inventoryHost, "p", "Some extensions failed to load: " + data.failed
      .filter((key) => !data.active.some((item) => item.key === key)).join(", "), "hint error");
  }
  node(inventoryHost, "h3", "Available to add");
  if (data.computer_use) computerUseCard(data.computer_use, session);
  if (!data.available.length) node(inventoryHost, "p", "No other installed extensions.", "hint");
  for (const item of data.available) {
    const row = node(inventoryHost, "article", "", "goose-extension-card");
    describeExtension(row, item);
    button(row, "Add to chat", () => {
      if (window.confirm("Allow " + item.name + " in this chat?\n\n" + extensionDetails(item))) {
        void loadInventory(session, { action: "add", key: item.key, consent: item.consent });
      }
    });
  }
}

async function loadInventory(session, change) {
  if (updating || !canChange(currentChat) || currentChat.session !== session) {
    liveMessage("Wait for the conversation to finish its current operation.", true);
    return;
  }
  updating = true;
  inventoryHost.inert = true;
  liveMessage(change ? "Updating this chat…" : "Reading this chat’s extensions…");
  const route = "/api/goose/extensions";
  try {
    const result = change ? await json(route, { session, ...change }, 3_660_000) :
      await json(route + "?session=" + encodeURIComponent(session));
    if (chatDialog.open && currentChat?.session === session) {
      shownRevision = result.revision;
      renderInventory(result, session);
      liveMessage(change ? "Updated this chat." : currentChat.extension_error || "");
      if (change) byId("chat-extensions-title").focus();
    }
  } catch (error) {
    liveMessage(error.message, true);
  } finally {
    updating = false;
    inventoryHost.inert = !canChange(currentChat);
  }
}

chatButton.addEventListener("click", () => {
  if (!canChange(currentChat)) return;
  inventoryHost.replaceChildren();
  chatDialog.showModal();
  void loadInventory(currentChat.session);
});
chatDialog.addEventListener("close", () => {
  if (!chatButton.disabled) chatButton.focus();
});
byId("chat-extensions-title").tabIndex = -1;
byId("chat").addEventListener("sandboxchange", ({ detail }) => {
  if (chatDialog.open && currentChat?.session !== detail?.session) chatDialog.close();
  currentChat = detail;
  chatButton.textContent = detail?.computer_use ? "Extensions · Computer Use on" : "Extensions";
  chatButton.disabled = !canChange(detail);
  if (!chatDialog.open) return;
  inventoryHost.inert = !canChange(detail) || updating;
  if (!updating && canChange(detail) && detail.extension_revision !== shownRevision) {
    void loadInventory(detail.session);
  }
});
// History's “Choose provider” shortcut goes straight to the defaults, even on first use.
byId("history-choose-provider").addEventListener("click", () => { byId("goose-provider-setup").open = true; });
byId("goose-settings").addEventListener("close", () => clearSecrets(settingsHost));
