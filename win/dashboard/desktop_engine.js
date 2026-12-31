// Local engine selection UI for Desktop. Loaded after dashboard.js and uses its
// protected loopback POST channel. All UI is built with DOM nodes and textContent.
import { json, serverStatus, setEngineConnected, chooseWorkingFolder } from "./dashboard.js";

const ENGINE_PATH = "/api/engine/selection";
const SOURCE_LABEL = { packaged: "Bundled engine", selected: "Selected installation", source: "Development engine" };
const VALIDATION = "Enter or browse to a local Brilliance installation folder.";
const SAVED_FEEDBACK = "Selection saved. Reopen Brilliance Desktop for this change to take effect.";
const CLEARED_FEEDBACK = "Selection cleared. Reopen Brilliance Desktop for this change to take effect.";

// Strip only the single pair of quotes Windows Explorer "Copy as path" adds,
// leaving any internal quotes for the backend's strict path validation.
function cleanPath(raw) {
  return String(raw || "").trim().replace(/^"(.*)"$/, "$1");
}

function el(tag, attributes = {}, text = "") {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text) node.textContent = text;
  return node;
}

let banner, bannerDetail, current, version, input, feedback, selectButton, browseButton, clearButton;
let initialized = false;
let startupSelection = "";   // engine.selection reported by this Dashboard process
let savedSelection = "";     // authoritative saved choice (startup, or last saved/cleared POST);
                              // when it differs from startupSelection, a reopen is pending
let feedbackKind = "";
let dirty = false;           // user has edited the input since it was last set
let busy = false;

function setFeedback(text, kind = "") {
  if (!feedback) return;
  feedback.textContent = text;
  feedback.classList.toggle("error", kind === "error");
  feedbackKind = kind;
}

function showPendingSelection() {
  if (savedSelection === startupSelection) setFeedback("");
  else if (savedSelection) setFeedback(SAVED_FEEDBACK, "saved");
  else setFeedback(CLEARED_FEEDBACK, "cleared");
}

function setInput(value) {
  if (!input) return;
  input.value = value;
  dirty = false;
}

function render() {
  if (!selectButton || !clearButton) return;
  selectButton.disabled = busy;
  if (browseButton) browseButton.disabled = busy;
  // Only an explicit Clear removes a saved selection; never a blank Select.
  clearButton.disabled = busy || !savedSelection;
}

function build() {
  const settings = document.getElementById("settings");
  if (settings && !document.getElementById("desktop-engine-settings")) {
    const section = el("section", { id: "desktop-engine-settings", class: "engine-setting" });
    section.append(el("h3", {}, "Local Brilliance engine"));
    current = el("p", { class: "hint", id: "engine-current", role: "status" });
    version = el("p", { class: "hint", id: "engine-version", role: "status", hidden: "" });
    feedback = el("p", { class: "hint", id: "engine-feedback", role: "status" });
    input = el("input", { id: "engine-root-input", type: "text", autocomplete: "off", spellcheck: "false",
      placeholder: "C:\\Brilliance", "aria-label": "Local Brilliance installation folder" });
    selectButton = el("button", { id: "engine-select", class: "primary", type: "button" }, "Select installation");
    browseButton = el("button", { id: "engine-browse", class: "secondary", type: "button" }, "Browse…");
    clearButton = el("button", { id: "engine-clear", class: "secondary", type: "button" }, "Clear selection");
    const actions = el("div", { class: "actions engine-actions" });
    actions.append(selectButton, browseButton, clearButton);
    const label = el("label", { for: "engine-root-input" }, "Brilliance installation folder");
    label.append(input);
    section.append(current, version, label, actions, feedback,
      el("p", { class: "hint" }, "Choose a local Brilliance install with bin\\radiance.exe, the bundled Python manager and profiles. "
        + "The change takes effect after you reopen Brilliance Desktop."));
    settings.insertBefore(section, document.getElementById("settings-status"));
  }
  const main = document.querySelector("main");
  if (main && !document.getElementById("engine-disconnected")) {
    banner = el("section", { id: "engine-disconnected", class: "engine-banner", role: "alert", hidden: "" });
    bannerDetail = el("p", { id: "engine-disconnected-detail" });
    const open = el("button", { id: "engine-open-settings", class: "secondary", type: "button" }, "Open Settings");
    open.addEventListener("click", () => document.getElementById("open-settings")?.click());
    const actions = el("div", { class: "actions engine-actions" });
    actions.append(open);
    banner.append(el("strong", {}, "No local Brilliance engine connected"), bannerDetail,
      el("p", { class: "hint" }, "Select a local Brilliance installation in Settings, then reopen Brilliance Desktop."), actions);
    main.prepend(banner);
  }
  input = document.getElementById("engine-root-input");
  current = document.getElementById("engine-current");
  version = document.getElementById("engine-version");
  feedback = document.getElementById("engine-feedback");
  selectButton = document.getElementById("engine-select");
  browseButton = document.getElementById("engine-browse");
  clearButton = document.getElementById("engine-clear");
  banner = document.getElementById("engine-disconnected");
  bannerDetail = document.getElementById("engine-disconnected-detail");
  input?.addEventListener("input", () => {
    dirty = true;
    if (feedbackKind === "saved" || feedbackKind === "cleared") setFeedback("", "");
  });
  input?.addEventListener("change", () => { dirty = true; });
  selectButton?.addEventListener("click", () => void save(input.value));
  browseButton?.addEventListener("click", () => {
    chooseWorkingFolder(cleanPath(input.value), (folder) => {
      if (typeof folder !== "string" || !cleanPath(folder)) return;
      setInput(folder);
      dirty = true;
      setFeedback("Choose Select installation to save this folder.");
    }, "Choose a Brilliance installation");
  });
  clearButton?.addEventListener("click", () => void save("", { clearing: true }));

  // Discard abandoned edits and errors, but keep a pending restart visible.
  const resetSettingsFeedback = () => {
    if (busy) return;
    showPendingSelection();
    setInput(savedSelection);
    const status = document.getElementById("settings-status");
    if (status) {
      status.textContent = "";
      status.classList.remove("error");
    }
  };
  document.getElementById("open-settings")?.addEventListener("click", resetSettingsFeedback);
  document.getElementById("settings")?.addEventListener("close", resetSettingsFeedback);
}

function update(engine, { syncSelection = true } = {}) {
  if (!engine) return;
  const connected = Boolean(engine.connected);
  setEngineConnected(connected);
  if (current) {
    current.textContent = connected
      ? `${SOURCE_LABEL[engine.source] || "Local engine"}: ${engine.root || ""}`
      : (engine.detail || "No local Brilliance engine is connected.");
  }
  if (version) {
    version.textContent = engine.version ? `Installed engine ${engine.version}` : "";
    version.hidden = !engine.version;
  }
  if (banner) banner.hidden = connected;
  if (bannerDetail && !connected) bannerDetail.textContent = engine.detail || "";

  const snapshot = typeof engine.selection === "string" ? engine.selection : "";
  if (!initialized) {
    initialized = true;
    startupSelection = snapshot;
    savedSelection = snapshot;
    setInput(snapshot);
  } else if (syncSelection && snapshot !== startupSelection) {
    // engine_info is frozen until Desktop reopens; a changed snapshot means the
    // saved choice is now active (or changed elsewhere), so trust the new root.
    startupSelection = snapshot;
    savedSelection = snapshot;
    if (!dirty) setInput(snapshot);
    if (feedbackKind === "saved" || feedbackKind === "cleared") setFeedback("", "");
  }
  render();
}

async function save(root, { clearing = false } = {}) {
  if (!selectButton || !clearButton || busy) return;
  const cleaned = cleanPath(root);
  if (!clearing && !cleaned) {
    setFeedback(VALIDATION, "error");
    input?.focus();
    return;
  }
  busy = true;
  render();
  setFeedback("Saving engine selection…");
  try {
    const result = await json(ENGINE_PATH, { root: cleaned });
    if (result?.error) throw new Error(result.error);
    const confirmed = result && Object.prototype.hasOwnProperty.call(result, "selection")
      ? (typeof result.selection === "string" ? result.selection : "")
      : cleaned;
    if (result?.engine) update(result.engine, { syncSelection: false });
    savedSelection = confirmed;
    setInput(confirmed);
    showPendingSelection();
  } catch (error) {
    setFeedback(error?.message || "Could not save the engine selection.", "error");
  } finally {
    busy = false;
    render();
  }
}

build();
document.addEventListener("brilliance:status", (event) => update(event.detail?.engine));
void json(ENGINE_PATH).then((data) => update(serverStatus()?.engine || data?.engine)).catch(() => {});
