import { json } from "./dashboard.js";

const LOCAL = "brilliance-radiance";

export function modelLabel(selection) {
  if (!selection?.model) return "";
  const { provider, model, effort } = selection;
  return [provider === LOCAL ? "Local Radiance" : provider, model, effort === "off" ? "" : effort]
    .filter(Boolean).join(" · ");
}

function effortChoices(chat) {
  const entry = chat?.projection?.config_options?.find(option => option.id === "thinking_effort");
  return (entry?.options || []).flatMap(option => option.options || [option]).filter(option => option.value);
}

export function mountModelPicker({ refresh, setConfiguring }) {
  const mount = document.querySelector('[data-sandbox-mount="models"]');
  mount.innerHTML = `
    <button type="button" class="secondary sandbox-model-button" aria-haspopup="dialog"></button>
    <dialog class="sandbox-model-dialog" aria-labelledby="sandbox-model-heading">
      <header class="view-header">
        <h2 id="sandbox-model-heading">Chat model</h2>
        <button type="button" class="secondary" data-close>Close</button>
      </header>
      <form>
        <label>Provider <select name="provider" required></select></label>
        <label>Model <input name="model" list="sandbox-model-options" maxlength="1024" spellcheck="false" required></label>
        <datalist id="sandbox-model-options"></datalist>
        <button class="secondary" type="button" data-refresh>Refresh models</button>
        <label data-effort>Thinking effort <select name="effort"></select></label>
        <p class="hint" data-transfer hidden>Continuing with this provider shares the conversation and compatible attachments with it.</p>
        <label data-confirm hidden><input type="checkbox" name="confirmed"> Share this conversation with this provider</label>
        <p class="hint" role="status"></p>
        <button class="primary" type="submit">Apply</button>
      </form>
    </dialog>`;
  const button = mount.querySelector("button");
  const dialog = mount.querySelector("dialog");
  const form = dialog.querySelector("form");
  const provider = form.elements.provider;
  const model = form.elements.model;
  const effort = form.elements.effort;
  const confirmed = form.elements.confirmed;
  const refreshButton = form.querySelector("[data-refresh]");
  const apply = form.querySelector('[type="submit"]');
  const status = form.querySelector('[role="status"]');
  let chat;
  let providers = [];
  let busy = false;
  let loading = false;
  let request = 0;

  function showStatus(message, error = false) {
    status.textContent = message;
    status.classList.toggle("error", error);
  }

  function sync() {
    const current = providers.find(entry => entry.id === provider.value);
    const same = chat?.provider === provider.value && chat?.model === model.value;
    const options = same ? effortChoices(chat) : [];
    effort.replaceChildren(...options.map(option => new Option(option.name || option.value, option.value)));
    if (same && chat?.effort) effort.value = chat.effort;
    form.querySelector("[data-effort]").hidden = options.length < 2;
    const transfer = Boolean(chat?.local || chat?.messages.length || chat?.older_messages) &&
      provider.value && provider.value !== LOCAL && provider.value !== chat?.provider;
    form.querySelector("[data-transfer]").hidden = !transfer;
    form.querySelector("[data-confirm]").hidden = !transfer;
    confirmed.required = Boolean(transfer);
    refreshButton.hidden = !provider.value || provider.value === LOCAL;
    const ready = current && model.value && (provider.value !== LOCAL ||
      current.models.some(entry => entry.id === model.value));
    apply.disabled = busy || loading || !ready || (transfer && !confirmed.checked);
    provider.disabled = model.disabled = effort.disabled = confirmed.disabled = refreshButton.disabled = busy || loading;
  }

  function selectProvider(keepModel = false) {
    const current = providers.find(entry => entry.id === provider.value);
    form.querySelector("datalist").replaceChildren(
      ...(current?.models || []).map(entry => new Option(entry.label, entry.id)));
    if (!keepModel) model.value = current?.default_model || "";
    confirmed.checked = false;
    sync();
  }

  async function loadInventory(live = false) {
    const serial = ++request;
    const selectedProvider = live ? provider.value : chat.provider;
    loading = true;
    showStatus("Loading model choices…");
    sync();
    try {
      const query = live ? `?provider=${encodeURIComponent(selectedProvider)}&refresh=1` : "";
      const data = await json("/api/goose/chat-models" + query);
      if (serial !== request || !dialog.open) return;
      providers = data.providers;
      provider.replaceChildren(...providers.map(entry => new Option(entry.label, entry.id)));
      provider.value = selectedProvider;
      if (!provider.value) provider.value = providers[0]?.id || "";
      model.value = live ? model.value : chat.model;
      selectProvider(provider.value === selectedProvider);
      showStatus("");
    } catch (error) {
      if (serial === request) showStatus(error.message, true);
    } finally {
      if (serial === request) {
        loading = false;
        sync();
      }
    }
  }

  button.addEventListener("click", () => {
    providers = [];
    provider.replaceChildren();
    model.value = "";
    dialog.showModal();
    void loadInventory();
  });
  dialog.querySelector("[data-close]").addEventListener("click", () => { if (!busy) dialog.close(); });
  dialog.addEventListener("cancel", event => { if (busy) event.preventDefault(); });
  dialog.addEventListener("close", () => {
    if (dialog.open) return;
    ++request;
    button.focus();
  });
  provider.addEventListener("change", () => selectProvider());
  model.addEventListener("input", () => { confirmed.checked = false; sync(); });
  confirmed.addEventListener("change", sync);
  refreshButton.addEventListener("click", () => void loadInventory(true));
  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (apply.disabled || !chat?.session) return;
    const body = {
      session: chat.session, generation: chat.generation, provider: provider.value,
      model: model.value, effort: form.querySelector("[data-effort]").hidden ? null : effort.value,
      confirmed: confirmed.checked,
    };
    busy = true;
    setConfiguring(true);
    sync();
    showStatus("Applying model…");
    try {
      await json("/api/goose/chat-models", body);
      await refresh();
      dialog.close();
    } catch (error) {
      await refresh();
      showStatus(error.message, true);
    } finally {
      busy = false;
      setConfiguring(false);
      sync();
      if (!dialog.open) button.focus();
    }
  });

  return (snapshot, locked) => {
    chat = snapshot;
    mount.hidden = !chat?.session;
    button.textContent = modelLabel(chat) || "Chat model";
    button.title = button.textContent;
    button.disabled = Boolean(locked || chat?.state !== "ready");
  };
}
