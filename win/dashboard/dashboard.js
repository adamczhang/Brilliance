import { brandHeading, copyButton, renderMarkdown } from "./markdown.js";

const $ = (id) => document.getElementById(id);
const localFile = $("model-path");
const startup = $("launch-message");
copyButton($("copy-base-url"), "Copy URL", () => $("client-base-url").textContent);
copyButton($("copy-model-id"), "Copy model ID", () => $("client-model-id").textContent);
const state = { catalog: null, status: null, busy: false, profile: "", filter: "recommended" };
let verifiedFile = "";
let verifiedBytes;
let fileError = "";
let fileCheck = 0;
let fileTimer;
let estimateKey;
let estimateReply;
let estimatePending = false;
let estimateRevision = 0;
const workspaces = [...document.querySelectorAll(".workspace > .view")];
const nav = [...document.querySelectorAll(".nav-item")];
// Counts route changes, so a slow handler can tell the user has moved on before it opens anything.
let navigation = 0;

// Navigation saves only the view the user settles on. Bursts of clicks collapse into one write,
// and each write carries this page's sequence number so the companion never stores an older view
// after a newer one.
const viewWrite = {
  client: [...crypto.getRandomValues(new Uint8Array(8))].map((byte) => byte.toString(16).padStart(2, "0")).join(""),
  sequence: 0, pending: "", sent: "", timer: 0,
};
function saveView(view) {
  viewWrite.pending = view;
  clearTimeout(viewWrite.timer);
  viewWrite.timer = setTimeout(flushView, 400);
}
function flushView(leaving = false) {
  clearTimeout(viewWrite.timer);
  const view = viewWrite.pending;
  viewWrite.pending = "";
  if (!view || view === viewWrite.sent) return;
  viewWrite.sent = view;
  const body = JSON.stringify({ view, client: viewWrite.client, sequence: ++viewWrite.sequence });
  void fetch("/api/preferences/view", {
    method: "POST", body, keepalive: leaving,
    headers: { "X-Brilliance-Dashboard": "1", "Content-Type": "application/json" },
  }).then((response) => { if (!response.ok) throw new Error(response.statusText); }).catch(() => {
    if (viewWrite.sent === view) viewWrite.sent = "";
  });
}
window.addEventListener("pagehide", () => flushView(true));

function showWorkspace(event) {
  if (event) navigation++;
  if (location.hash === "#monitor") history.replaceState(null, "", "#running-model");
  const runningRoute = location.hash === "#running-model";
  const name = runningRoute ? "models" : location.hash.slice(1);
  const active = workspaces.find((view) => view.id === name) || workspaces[0];
  const focusedView = document.activeElement?.closest(".view");
  for (const view of workspaces) view.hidden = view !== active;
  for (const link of nav) {
    if (link.hash === `#${active.id}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (runningRoute) {
    const running = $("running-model");
    running.scrollIntoView({ block: "nearest" });
    running.focus({ preventScroll: true });
  } else if (event && focusedView && focusedView !== active) {
    const heading = active.querySelector("h1");
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
  }
  if (event) saveView(runningRoute ? "running-model" : active.id);
}

window.addEventListener("hashchange", showWorkspace);
document.addEventListener("click", (event) => {
  if (!event.defaultPrevented && event.button === 0 && !event.ctrlKey && !event.metaKey &&
      !event.shiftKey && !event.altKey && location.hash === "#running-model" &&
      event.target.closest('a[href="#running-model"]')) {
    event.preventDefault();
    showWorkspace();
  }
});
showWorkspace();

export async function api(path, body, timeout = path.startsWith("/api/benchmarks") ? 30_000 : 12_000) {
  const headers = { "X-Brilliance-Dashboard": "1" };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {
    headers, signal: AbortSignal.timeout(timeout),
    method: body === undefined ? "GET" : "POST",
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.error?.message || data.error || response.statusText);
  }
  return response;
}

export async function json(path, body, timeout) {
  const response = await api(path, body, timeout);
  return response.status === 204 ? null : response.json();
}

function append(parent, tag, text, className) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  parent.append(node);
  return node;
}

function button(parent, label, handler, className = "secondary") {
  const control = append(parent, "button", label, className);
  control.type = "button";
  control.addEventListener("click", handler);
  return control;
}

function link(parent, label, url) {
  const anchor = append(parent, "a", label);
  anchor.href = url;
  anchor.target = "_blank";
  anchor.rel = "noreferrer";
  return anchor;
}

const gib = (bytes) => `${(bytes / (1024 ** 3)).toLocaleString(undefined, { maximumFractionDigits: 1 })} GiB`;
function fileSize(bytes) {
  if (bytes >= 1024 ** 3) return gib(bytes);
  if (bytes >= 1024 ** 2) return `${(bytes / (1024 ** 2)).toLocaleString(undefined, { maximumFractionDigits: 1 })} MiB`;
  return `${bytes.toLocaleString()} bytes`;
}
const selected = () => state.catalog?.profiles.find((x) => x.profile === state.profile);
function visibleSelection() {
  const item = selected();
  if (!item) return null;
  return [...$("model-list").querySelectorAll("[data-profile]")].some((row) =>
    row.dataset.profile === item.profile && (!row.dataset.file || row.dataset.file === state.localChoice))
    ? item : null;
}
const errorText = (error) => error instanceof Error ? error.message : String(error);
const filename = (path) => path.split(/[\\/]/).at(-1).toLowerCase();

function showError(node, message) {
  node.textContent = message;
  node.classList.toggle("error", Boolean(message));
}

function describe(item, showDetection = true) {
  const tp = item.entries[0].defaults.tp;
  const cards = tp ? `${tp} GPU${tp === "1" ? "" : "s"}` : item.source;
  const size = item.download_gib == null ? "" : ` · ${item.download_gib} GiB`;
  const found = showDetection && item.entries[0].detected ? " · Detected" : "";
  const capability = item.entries[0].capability;
  return `${capability ? `${capability} · ` : ""}${cards}${size}${found}`;
}

function setProfile(name) {
  if (state.profile === name) return;
  state.profile = name;
  state.localChoice = "";
  localFile.value = "";
  const needed = Number(selected()?.entries[0].defaults.tp || 1);
  const existing = pickedBuses();
  const active = state.status?.active;
  const assigned = active?.devices.map((card) => String(pciBus(card.bdf))).filter((bus) => bus !== "null") || [];
  const prior = assigned.length ? assigned : (active?.requested_buses || []).map(String);
  const compatible = (ids) => ids.length === needed && new Set(ids).size === needed && ids.every((id) =>
    state.status?.adapters?.some((card) => String(card.bus) === id && !card.integrated));
  $("buses").value = compatible(existing) ? existing.join(",") : compatible(prior) ? prior.join(",") : "";
  $("context").value = "";
  $("parallel").value = "";
  $("drafting").value = "default";
  $("api-mode").checked = false;
  $("api-auth").value = "";
  $("api-auth-fields").hidden = true;
  validateLocalFile();
}

function updateSelection() {
  const item = visibleSelection();
  const model = item?.entries[0];
  const detected = model?.detected;
  const manual = localFile.value.trim();
  $("profile-title").textContent = item?.title || "Select a model profile";
  $("profile-name").textContent = item ? `Selected profile · ${item.profile} · ${describe(item, false)}` : "";
  $("launch").hidden = !item;
  localFile.placeholder = detected ? "Use the detected file" : "Paste a local .rad path";
  $("context").placeholder = model?.defaults["max-model-len"] || "Profile default";
  $("parallel").placeholder = model?.defaults["max-num-seqs"] || "Profile default";
  const bytes = manual ? verifiedBytes : model?.detected_bytes;
  const info = manual ? fileError || (manual === verifiedFile ? manual : "Checking file…") :
    detected || "No local copy detected.";
  $("model-info").textContent = bytes == null ? info : `${info} · ${fileSize(bytes)} on disk`;
  $("model-info").classList.toggle("error", Boolean(manual && fileError));
  $("source-links").replaceChildren();
  if (item) {
    const modelSource = item.downloads.find((source) => source.kind === "model");
    if (modelSource) link($("source-links"), "Model files on Hugging Face ↗", modelSource.url);
  }
  for (const row of $("model-list").querySelectorAll("button")) {
    if (row.dataset.profile) row.setAttribute("aria-pressed", String(row.dataset.profile === item?.profile &&
      (!row.dataset.file || row.dataset.file === state.localChoice)));
  }
  updateBusChoices();
  updateButtons();
}

function pickedBuses() {
  return $("buses").value.split(",").map((bus) => bus.trim()).filter(Boolean)
    .map((bus) => /^(?:[0-9]{1,3}|0x[0-9a-f]{1,2})$/i.test(bus) ? String(Number(bus)) : bus);
}

function pciBus(bdf) {
  const match = /^(?:[\da-f]{4}:)?([\da-f]{2}):[\da-f]{2}\.[0-7]$/i.exec(bdf || "");
  return match ? parseInt(match[1], 16) : null;
}

function gpuLabel(card, bus, bytes) {
  const kind = card.integrated ? "integrated graphics" : "";
  return [card.name || "GPU", kind, bus == null ? "" : `PCI bus ${bus}`,
    bytes ? `${gib(bytes)} ${card.integrated ? "GPU memory" : "VRAM"}` : ""].filter(Boolean).join(" · ");
}

function updateBusChoices() {
  const host = $("bus-options");
  const adapters = state.status?.adapters || [];
  const needed = Number(selected()?.entries[0].defaults.tp || 1);
  const picked = pickedBuses();
  const discrete = adapters.filter((card) => !card.integrated);
  const capacity = (discrete.length ? discrete : adapters).length;
  const description = `Profile requests ${countOf(needed, "GPU")}.`;
  const labels = picked.map((bus) => {
    const card = adapters.find((device) => String(device.bus) === bus);
    return card ? gpuLabel(card, bus, card.bytes) : `PCI bus ${bus}`;
  });
  $("selected-devices").textContent = labels.join(" / ") ||
    (needed === 1 && discrete.length === 1 ? `Profile default · ${gpuLabel(discrete[0], discrete[0].bus, discrete[0].bytes)}`
      : `GPU selection · Profile default (${countOf(needed, "GPU")})`);
  $("profile-fit").textContent = picked.length && needed !== picked.length ?
    `${description} Select ${needed} buses or clear the field to use profile defaults.` :
    capacity && capacity < needed ? `${description} This PC reports fewer eligible adapters than the profile requires.` : description;
  const fingerprint = JSON.stringify([adapters, picked]);
  if (host.dataset.devices === fingerprint) return;
  host.dataset.devices = fingerprint;
  host.replaceChildren();
  for (const card of adapters) {
    const id = String(card.bus);
    const control = button(host, gpuLabel(card, card.bus, card.bytes), () => {
      $("buses").value = (picked.includes(id) ? picked.filter((bus) => bus !== id) : [...picked, id]).join(",");
      updateBusChoices();
      updateButtons();
      host.querySelector(`[data-bus="${id}"]`)?.focus();
    });
    control.dataset.bus = id;
    control.setAttribute("aria-pressed", String(picked.includes(id)));
  }
}

function updateButtons() {
  const item = visibleSelection();
  const status = state.status;
  const running = status?.active;
  const switchable = item && running && status.ready && status.can_stop && running.profile !== item.profile;
  const manual = localFile.value.trim();
  const local = manual ? manual === verifiedFile : Boolean(item?.entries[0].detected);
  const review = Boolean(item?.downloads.length && !manual && !local);
  const title = switchable && item.title === running.title ? `${item.title} (${item.profile})` : item?.title;
  $("start").hidden = !item || review;
  $("start").textContent = title ? `${switchable ? "Switch to" : "Load"} ${title}` : "Load model";
  $("start").disabled = state.busy || estimatePending || !item || !local || !(status?.can_start || switchable);
  $("review-download").hidden = !review;
  $("review-download").textContent = item ? `Review download for ${item.title}…` : "Review download…";
  $("review-download").disabled = !review || state.busy || estimatePending || !status?.can_start;
  $("confirm-download").disabled = state.busy || estimatePending || !status?.can_start || !review || !reviewedDownload;
  $("stop").disabled = !status?.can_stop || state.busy;
  $("stop").hidden = !running || status.observe || (!status.can_stop && status.stage !== "stopping");
  $("stop").textContent = `Stop ${running?.title || "Radiance"}`;
  $("open-chat").hidden = !running?.chat_model;
  $("open-chat").textContent = `Chat with ${running?.title || "Radiance"} in Desktop Sandbox`;
  $("open-chat").disabled = state.busy;
  $("load-blocked").textContent = switchable && local ? `Switching stops ${running.title} before loading ${title}.` :
    switchable && review ? `Stop ${running.title} to download and load this profile.` : "";
  displayMemoryEstimate(item, status);
}

function renderCatalog() {
  const catalog = $("model-list");
  catalog.replaceChildren();
  const search = $("model-search").value.trim().toLowerCase();
  if (state.filter === "local") {
    const files = (state.catalog?.local_models || []).filter((item) => item.path.toLowerCase().includes(search));
    for (const file of files) {
      const match = state.catalog.profiles.find((item) =>
        filename(item.entries[0].configured) === filename(file.name));
      const row = button(catalog, "", () => {
        if (!match) return;
        setProfile(match.profile);
        state.localChoice = file.path;
        localFile.value = file.path;
        ++fileCheck;
        verifiedFile = file.path;
        verifiedBytes = file.bytes;
        fileError = "";
        updateSelection();
      }, "catalog-row");
      row.disabled = !match;
      if (match) {
        row.dataset.profile = match.profile;
        row.dataset.file = file.path;
      }
      append(row, "strong", file.name);
      append(row, "small", `${gib(file.bytes)} · ${file.path}`);
      if (row.disabled) append(row, "small", "No matching profile");
    }
    if (!files.length) append(catalog, "p", "No scanned model files match.", "hint");
    updateSelection();
    return;
  }
  const profiles = state.catalog?.profiles || [];
  const choices = profiles.filter((item) => {
    if (state.filter === "recommended" && (!item.recommended || item.source === "Custom")) return false;
    if (state.filter === "detected" && !item.entries[0].detected) return false;
    return `${item.title} ${item.profile}`.toLowerCase().includes(search);
  });
  if (state.filter === "recommended") {
    choices.sort((a, b) => (a.download_gib ?? Infinity) - (b.download_gib ?? Infinity));
  }
  for (const item of choices) {
    const row = button(catalog, "", () => setProfile(item.profile), "catalog-row");
    row.dataset.profile = item.profile;
    row.setAttribute("aria-pressed", String(state.profile === item.profile));
    append(row, "strong", item.title);
    append(row, "small", `${item.profile} · ${describe(item)}`);
  }
  if (!choices.length) append(catalog, "p", "No profiles match.", "hint");
  updateSelection();
}

let catalogRequest;
export const preferences = json("/api/preferences").catch(() => null);
const settings = $("settings");
const theme = $("theme");
const systemTheme = matchMedia("(prefers-color-scheme: dark)");
let savedTheme = "dark";

function applyTheme(value) {
  theme.value = value;
  document.documentElement.dataset.theme = value === "system" ? (systemTheme.matches ? "dark" : "light") : value;
}

$("open-settings").addEventListener("click", async () => {
  settings.showModal();
  try {
    const saved = await json("/api/preferences");
    $("tray-setting").hidden = !saved.desktop;
    $("keep-running").checked = saved.keep_running;
  } catch (error) {
    showError($("settings-status"), errorText(error));
  }
});
settings.addEventListener("close", () => $("open-settings").focus());
$("keep-running").addEventListener("change", async ({ currentTarget: box }) => {
  const wanted = box.checked;
  box.disabled = true;
  showError($("settings-status"), "");
  try {
    const saved = await json("/api/preferences/tray", { enabled: wanted });
    box.checked = saved.keep_running;
    if (box.checked !== wanted) {
      showError($("settings-status"), "Could not update the notification-area setting.");
    }
  } catch (error) {
    box.checked = !wanted;
    showError($("settings-status"), errorText(error));
  } finally {
    box.disabled = false;
  }
});
systemTheme.addEventListener("change", () => { if (theme.value === "system") applyTheme("system"); });
theme.addEventListener("change", async () => {
  const value = theme.value;
  applyTheme(value);
  theme.disabled = true;
  showError($("settings-status"), "");
  try {
    await json("/api/preferences/theme", { theme: value });
    savedTheme = value;
  } catch (error) {
    applyTheme(savedTheme);
    showError($("settings-status"), errorText(error));
  } finally {
    theme.disabled = false;
  }
});
const welcome = $("welcome");
const welcomeHide = $("welcome-hide");
const welcomePrompt = $("welcome-prompt");
const welcomeDocs = [...welcome.querySelectorAll("[data-welcome-doc]")];
const guides = {
  agent: ["/api/guide/agent", "AGENT-INSTRUCTIONS.md"],
  server: ["/api/guide/server", "SERVER.md"],
  dashboard: ["/api/guide/dashboard", "DASHBOARD.md"],
  readme: ["/api/readme", "README.txt"],
  support: ["/api/guide/support", "SUPPORT.md"],
  preview: ["/api/guide/preview", "PREVIEW.md"],
  memory: ["/api/guide/memory", "MEMORY.md"],
  reference: ["/api/guide/reference", "REFERENCE.md"],
  service: ["/api/guide/service", "SERVICE.md"],
  "support-uploads": ["/api/guide/support-uploads", "SUPPORT-UPLOADS.md"],
  "terms-of-use": ["/api/guide/terms-of-use", "TERMS-OF-USE.md"],
};
let guideRequest = 0;

function updateWelcomePrompt(install) {
  welcomePrompt.value = [
    "Help me use the Brilliance installation in this folder.",
    install.install_path,
    "",
    "First read and follow the bundled agent instructions.",
    install.agent_instructions,
  ].join("\n");
  $("welcome-copy").disabled = false;
  $("welcome-copy-status").textContent = "";
}

function openWelcome() {
  if (welcome.open) return;
  $("welcome-document").hidden = true;
  for (const button of welcomeDocs) button.setAttribute("aria-expanded", "false");
  $("welcome-error").textContent = "";
  welcome.showModal();
  $("welcome-title").focus();
}

function closeWelcome() {
  ++guideRequest;
  welcome.close();
}

function finishWelcome() {
  closeWelcome();
  $("open-welcome").focus();
}

$("open-welcome").addEventListener("click", openWelcome);
$("welcome-start").addEventListener("click", () => {
  closeWelcome();
  if (location.hash || $("chat").hidden) location.hash = "#chat";
  showWorkspace();
  $("chat-title").focus();
});
$("welcome-close").addEventListener("click", finishWelcome);
welcome.addEventListener("cancel", (event) => { event.preventDefault(); finishWelcome(); });
welcomeHide.addEventListener("change", async () => {
  const hidden = welcomeHide.checked;
  welcomeHide.disabled = true;
  try {
    await json("/api/preferences/welcome", { hidden });
  } catch (error) {
    welcomeHide.checked = !hidden;
    $("welcome-error").textContent = error.message;
  } finally {
    welcomeHide.disabled = false;
  }
});
$("welcome-copy").addEventListener("click", async () => {
  const status = $("welcome-copy-status");
  try {
    await navigator.clipboard.writeText(welcomePrompt.value);
    status.textContent = "Prompt copied.";
  } catch {
    welcomePrompt.focus();
    welcomePrompt.select();
    status.textContent = document.execCommand("copy") ? "Prompt copied." : "Press Ctrl+C to copy the selected prompt.";
  }
});
function localGuideLink(parent, label, address, current) {
  const [path, fragment] = address.split("#", 2);
  const file = path.replace(/^https:\/\/github\.com\/adamczhang\/Brilliance\/blob\/main\//i, "")
    .replace(/^(?:\.\.?\/|docs\/)+/i, "");
  const key = !path && fragment ? current :
    Object.keys(guides).find((id) => guides[id][1].toLowerCase() === file.toLowerCase());
  if (!key) return false;
  const control = append(parent, "a", label);
  control.href = `#${fragment || "welcome-document-title"}`;
  control.addEventListener("click", (event) => { event.preventDefault(); void openGuide(key, fragment); });
  return true;
}

async function openGuide(key, fragment, button) {
  const request = ++guideRequest;
  const doc = $("welcome-document");
  const close = button?.getAttribute("aria-expanded") === "true";
  for (const other of welcomeDocs) other.setAttribute("aria-expanded", "false");
  doc.hidden = true;
  $("welcome-error").textContent = "";
  if (close) return;
  const [route, title] = guides[key];
  try {
    const content = await (await api(route)).text();
    if (guideRequest !== request) return;
    const body = $("welcome-text");
    if (key === "readme") {
      body.replaceChildren();
      append(body, "pre", content);
    } else {
      renderMarkdown(body, content, (parent, label, address) => localGuideLink(parent, label, address, key));
      body.querySelectorAll("h1, h2, h3, h4, h5, h6").forEach(brandHeading);
    }
    $("welcome-document-title").textContent = title;
    doc.hidden = false;
    button?.setAttribute("aria-expanded", "true");
    const anchor = fragment && [...body.querySelectorAll("[data-section]")].find((node) => node.dataset.section === fragment);
    const focus = anchor || $("welcome-document-title");
    focus.tabIndex = -1;
    focus.focus();
  } catch (error) {
    if (guideRequest === request) $("welcome-error").textContent = error.message;
  }
}
for (const button of welcomeDocs) {
  button.addEventListener("click", () => void openGuide(button.dataset.welcomeDoc, "", button));
}
void preferences.then((saved) => {
  if (saved) {
    const value = saved.preferences.theme;
    savedTheme = ["system", "dark", "light"].includes(value) ? value : "dark";
    applyTheme(savedTheme);
    copyButton($("welcome-copy-command"), "Copy PowerShell example", () =>
      `& '${saved.install_path.replaceAll("'", "''")}\\Brilliance Server.cmd' minicpm5-2b-1card`);
    updateWelcomePrompt(saved);
    welcomeHide.checked = saved.preferences.welcome_hidden === true;
    welcomeHide.disabled = false;
    if (saved.desktop && !welcomeHide.checked) openWelcome();
  }
  if (saved && !viewWrite.sent) viewWrite.sent = saved.preferences.view;
  const view = saved?.preferences.view === "monitor" ? "running-model" : saved?.preferences.view;
  if (!location.hash && view && view !== "chat" &&
      (view === "running-model" || workspaces.some((entry) => entry.id === view))) {
    location.hash = view;
  }
});

function loadCatalog() {
  if (catalogRequest) return catalogRequest;
  catalogRequest = json("/api/catalog")
    .then(async (catalog) => {
      const first = !state.catalog;
      const choices = [...catalog.profiles].sort((a, b) => (a.download_gib ?? Infinity) - (b.download_gib ?? Infinity));
      const suggested = choices.find((item) => item.recommended && item.entries[0].detected)
        || choices.find((item) => item.entries[0].detected)
        || choices.find((item) => item.recommended && item.downloads.length && item.download_gib != null);
      const remembered = first ? (await preferences)?.models.selected : null;
      const savedProfile = catalog.profiles.find((item) => item.profile === remembered?.profile);
      const wanted = first ? savedProfile?.profile || catalog.default_profile || suggested?.profile : state.profile;
      state.catalog = catalog;
      setProfile(catalog.profiles.some((item) => item.profile === wanted) ? wanted : "");
      if (selected() && (selected().source === "Custom" || !selected().recommended) && state.filter === "recommended") {
        setFilter(selected().entries[0].detected ? "detected" : "all");
      }
      $("roots").replaceChildren();
      for (const root of new Set([...catalog.roots, ...catalog.drives])) {
        button($("roots"), root, () => void openFolder(root), "secondary");
      }
      renderCatalog();
      updateSelection();
      document.dispatchEvent(new CustomEvent("brilliance:catalog", { detail: catalog }));
      if (savedProfile && remembered.path && !localFile.value) {
        localFile.value = remembered.path;
        validateLocalFile();
      }
    })
    .catch((error) => showError($("model-info"), errorText(error)))
    .finally(() => {
      catalogRequest = undefined;
    });
  return catalogRequest;
}

export async function findModelProfile(model) {
  location.hash = "models";
  await loadCatalog();
  const match = state.catalog?.profiles.find((profile) => profile.entries[0].id === model);
  if (match) {
    $("model-search").value = "";
    setFilter(match.recommended && match.source !== "Custom" ? "recommended" : "all");
    setProfile(match.profile);
  } else {
    $("model-search").value = model || "";
    setFilter("all");
    $("model-search").focus();
  }
}

const scanSettings = $("scan-settings");
const scanScope = $("scan-scope-choice");
const scanScopes = { known: "Known model folders", folders: "Folders I choose", drives: "All fixed local drives" };
let scanPhase;
let scanPoll;
let scanRequest = 0;
let scanSubmitting = false;
const countOf = (count, singular) => `${count} ${singular}${count === 1 ? "" : "s"}`;
function setScanStatus(scan) {
  const active = scan.phase === "scanning";
  $("scan-settings-open").disabled = active;
  $("scan-cancel").hidden = !active;
  $("scan-cancel").disabled = scan.cancelling;
  $("scan-activity").hidden = scan.phase === "idle";
  $("scan-scope").textContent = [scanScopes[scan.scope], ...(scan.roots || [])].filter(Boolean).join(" · ");
  const folders = countOf(scan.folders, "folder");
  const models = countOf(scan.found, "local model");
  const messages = {
    scanning: `${scan.cancelling ? "Cancelling scan" : `Scanning ${scan.folder || "local folders"}`} · ${folders} · ${models}`,
    complete: `Found ${models} in ${folders}.`,
    cancelled: "Scan cancelled. Showing the last completed catalog.",
    error: scan.error,
  };
  showError($("scan-progress"), scan.phase === "error" ? scan.error : "");
  $("scan-progress").textContent = messages[scan.phase] || "";
  if (scan.phase === "complete" && scanPhase !== "complete") {
    if (catalogRequest) void catalogRequest.then(loadCatalog);
    else void loadCatalog();
  }
  scanPhase = scan.phase;
  clearTimeout(scanPoll);
  if (active) scanPoll = setTimeout(pollScan, 800);
}

async function pollScan() {
  const request = ++scanRequest;
  try {
    const scan = await json("/api/model-scan");
    if (request === scanRequest) setScanStatus(scan);
  } catch (error) {
    if (request !== scanRequest) return;
    scanPhase = undefined;
    $("scan-settings-open").disabled = false;
    $("scan-activity").hidden = false;
    showError($("scan-progress"), errorText(error));
    clearTimeout(scanPoll);
    scanPoll = setTimeout(pollScan, 2500);
  }
}

async function scanAction(action, body = {}) {
  const request = ++scanRequest;
  clearTimeout(scanPoll);
  if (action === "start") scanPhase = undefined;
  try {
    const scan = await json(`/api/model-scan/${action}`, body);
    if (request === scanRequest) setScanStatus(scan);
  } catch (error) {
    if (request !== scanRequest) return;
    $("scan-activity").hidden = false;
    showError($("scan-progress"), errorText(error));
    if (scanPhase === "scanning") scanPoll = setTimeout(pollScan, 2500);
  }
}

function updateScanScope() {
  $("scan-known").hidden = scanScope.value !== "known";
  $("scan-custom").hidden = scanScope.value !== "folders";
  $("scan-broad").hidden = scanScope.value !== "drives";
  $("rescan").textContent = scanScope.value === "drives" ? "Save and scan fixed drives" : "Save and scan";
}

scanScope.addEventListener("change", updateScanScope);
const scanFolders = () => $("scan-folders").value.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
// The opener's page must still be the one showing when the reads finish. Otherwise the dialog
// would open over whatever page the user moved to (#chat after Detect local models → Sandbox).
const scanOpenerShown = (route) => route === navigation && !$("scan-settings-open").closest(".view").hidden;
$("scan-settings-open").addEventListener("click", async () => {
  const opener = $("scan-settings-open");
  const route = navigation;
  opener.disabled = true;
  showError($("scan-error"), "");
  try {
    const saved = (await json("/api/preferences")).preferences.model_scan;
    await loadCatalog();
    if (!scanOpenerShown(route) || scanSettings.open) return;
    const known = (state.catalog?.roots || []).filter((path) => !/^[a-z]:[\\/]$/i.test(path));
    $("scan-known-folders").textContent = known.join(" · ") || "No known model folders were found. Choose a folder to scan.";
    $("scan-folders").value = (saved.folders || []).join("\n");
    $("scan-exclusions").value = (saved.exclude || []).join("\n");
    scanScope.value = saved.scope || (saved.folders?.length ? "folders" : "known");
    updateScanScope();
    scanSettings.showModal();
  } catch (error) {
    $("scan-activity").hidden = false;
    showError($("scan-progress"), errorText(error));
  } finally {
    opener.disabled = scanPhase === "scanning";
  }
});
window.addEventListener("hashchange", () => {
  // A dialog already open when the user leaves Local Models (keyboard routes, links) closes with it.
  if (scanSettings.open && $("scan-settings-open").closest(".view").hidden) scanSettings.close();
});
$("choose-scan-folder").addEventListener("click", () => {
  openPicker(scanFolders().at(-1) || "", (folder) => {
    $("scan-folders").value = [...new Set([...scanFolders(), folder])].join("\n");
    $("choose-scan-folder").focus();
  }, null, "Choose a folder to scan");
});
$("scan-settings-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (scanSubmitting) return;
  scanSubmitting = true;
  const scope = scanScope.value;
  const exclude = $("scan-exclusions").value.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  try {
    await json("/api/model-scan/settings", { scope, folders: scanFolders(), exclude });
    scanSettings.close();
    if (event.submitter?.value === "scan") await scanAction("start", { scope });
    else void loadCatalog();
  } catch (error) {
    showError($("scan-error"), errorText(error));
  } finally {
    scanSubmitting = false;
  }
});
scanSettings.addEventListener("close", () => {
  const opener = $("scan-settings-open");
  if (!opener.closest(".view").hidden) opener.focus();
});
$("scan-cancel").addEventListener("click", () => {
  $("scan-cancel").disabled = true;
  void scanAction("cancel");
});
window.addEventListener("hashchange", () => {
  if (["#models", "#running-model"].includes(location.hash)) void pollScan();
});
void preferences.then(() => pollScan());

let folderRequest = 0;
let folderChoice;
let fileChoice;
let pickerOpener;
let currentFolder = "";
async function openFolder(folder) {
  if (!folder.trim()) return;
  const request = ++folderRequest;
  currentFolder = "";
  $("use-picker-folder").disabled = true;
  $("picker-message").textContent = "Looking for model files…";
  $("folder-list").replaceChildren();
  try {
    const data = await json(`/api/browse?folder=${encodeURIComponent(folder)}`);
    if (request !== folderRequest) return;
    $("folder").value = data.folder;
    currentFolder = data.folder;
    $("use-picker-folder").disabled = false;
    if (data.parent !== data.folder) button($("folder-list"), "↑ Parent folder", () => void openFolder(data.parent));
    for (const entry of data.entries) {
      if (entry.directory) {
        button($("folder-list"), `${entry.name} /`, () => void openFolder(entry.path));
      } else if (!folderChoice) {
        button($("folder-list"), `${entry.name} · ${gib(entry.bytes)}`, () => {
          if (!fileChoice) pickFile(entry);
          else {
            const choose = fileChoice;
            $("picker").close();
            choose(entry);
          }
        });
      }
    }
    $("picker-message").textContent = data.more ? "Showing the first 500 entries. Enter a more specific folder." :
      folderChoice || data.entries.length ? "" : "No folders or .rad files here.";
  } catch (error) {
    if (request === folderRequest) showError($("picker-message"), errorText(error));
  }
}

function pickFile(entry) {
  if (!selected() || filename(selected().entries[0].configured) !== filename(entry.name)) {
    const match = state.catalog?.profiles.find((item) => item.recommended && filename(item.entries[0].configured) === filename(entry.name));
    if (match) {
      setProfile(match.profile);
      if (!visibleSelection()) {
        $("model-search").value = "";
        setFilter(match.source !== "Custom" && match.recommended ? "recommended" : "all");
      }
    }
  }
  localFile.value = entry.path;
  ++fileCheck;
  verifiedFile = entry.path;
  verifiedBytes = entry.bytes;
  fileError = "";
  $("picker").close();
  updateSelection();
  localFile.focus();
}

function openPicker(folder, pickFolder = null, pickModel = null, title = "Choose a working folder") {
  ++folderRequest;
  folderChoice = pickFolder;
  fileChoice = pickModel;
  pickerOpener = document.activeElement;
  currentFolder = "";
  $("picker-title").textContent = pickFolder ? title : "Choose a model file";
  $("use-picker-folder").hidden = !pickFolder;
  $("use-picker-folder").disabled = true;
  $("folder-list").replaceChildren();
  $("picker-message").textContent = "";
  $("picker").showModal();
  const last = folder || state.catalog?.roots[0] || state.catalog?.drives[0];
  if (last) void openFolder(last);
}

export function chooseWorkingFolder(folder, onChoose) {
  openPicker(folder, onChoose);
}

export function chooseModelFile(onChoose) {
  openPicker($("folder").value, null, onChoose);
}

function validateLocalFile() {
  clearTimeout(fileTimer);
  const request = ++fileCheck;
  const path = localFile.value.trim();
  verifiedFile = fileError = "";
  verifiedBytes = undefined;
  updateSelection();
  if (!path) return;
  fileTimer = setTimeout(async () => {
    try {
      const file = await json(`/api/model-file?path=${encodeURIComponent(path)}`);
      if (request === fileCheck) {
        verifiedFile = path;
        verifiedBytes = file.bytes;
      }
    } catch (error) {
      if (request === fileCheck) fileError = errorText(error);
    }
    if (request === fileCheck) updateSelection();
  }, 180);
}

let reviewedDownload;
let queuedSwitch;

function launchOptions() {
  return {
    profile: state.profile, model_path: localFile.value.trim(),
    buses: $("buses").value, context: $("context").value === "" ? null : $("context").valueAsNumber,
    parallel: $("parallel").value === "" ? null : $("parallel").valueAsNumber,
    engine_port: $("engine-port").value === "" ? null : $("engine-port").valueAsNumber,
    drafting: $("drafting").value,
    api: $("api-mode").checked,
    api_auth: $("api-mode").checked ? $("api-auth").value.trim() : "",
  };
}

// The launch options the memory estimate reads. Its cache key and its request both use this.
const estimateInputs = ({ profile, model_path, buses, context, parallel, drafting }) =>
  ({ profile, model_path, buses, context, parallel, drafting });

const pathKey = (path) => path.replaceAll("/", "\\").toLowerCase();

function displayMemoryEstimate(item, status) {
  const panel = $("memory-estimate");
  panel.hidden = !item || !status?.desktop || status.observe;
  const entry = item?.entries[0];
  const options = launchOptions();
  const buses = pickedBuses();
  const adapters = status?.adapters || [];
  const matching = adapters.filter((card) => String(card.bus) === buses[0]);
  // Only what the estimate request sends decides whether a result still applies. The engine port,
  // API mode and API key don't change the plan, so editing them keeps a finished or pending estimate.
  const key = panel.hidden ? null : JSON.stringify([estimateInputs(options), entry, fileCheck, adapters, status.generation]);
  if (estimateKey !== key) {
    estimateKey = key;
    estimateRevision++;
    estimateReply = null;
    $("estimate-figures").open = false;
    $("estimate-components").replaceChildren();
  }
  let blocked = "";
  if (item?.source !== "Built-in" || Number(entry?.defaults.tp || 1) !== 1 || !entry?.detected) {
    blocked = "Available for detected local models with a built-in one-GPU profile.";
  } else if (options.model_path && (pathKey(options.model_path) !== pathKey(entry.detected) ||
      options.model_path !== verifiedFile)) {
    blocked = "Use this profile’s detected local file to estimate.";
  } else if (status?.active) {
    blocked = "Stop the running model to estimate GPU memory.";
  } else if (buses.length !== 1 || matching.length !== 1 || matching[0].integrated) {
    blocked = "Select one discrete PCI bus in GPU selection.";
  } else if (status?.estimating || estimatePending) {
    blocked = "Estimating GPU memory…";
  }
  $("estimate-memory").disabled = panel.hidden || Boolean(blocked) || state.busy || !status?.can_start;
  const budget = !blocked && estimateReply?.budget;
  showError($("estimate-status"), estimateReply?.error || "");
  if (!estimateReply?.error) {
    $("estimate-status").textContent = budget
      ? `PCI bus ${buses[0]} · ${budget.max_model_len.toLocaleString()} context tokens · ${countOf(budget.max_num_seqs, "parallel request")}`
      : blocked;
  }
  $("estimate-figures").hidden = !budget;
  if (budget && !$("estimate-components").childElementCount) {
    const rank = budget.ranks[0];
    $("estimate-summary").textContent = `Planned GPU memory · ${fileSize(rank.weights_pool_bytes)} weights pool · ${fileSize(rank.kv_budget_bytes)} KV`;
    const components = [
      ["Weights pool budget", rank.weights_pool_bytes],
      ["KV budget", rank.kv_budget_bytes],
      ["Arena and scratch", rank.arena_and_scratch_bytes],
      ["Batch and KV tier staging budget", rank.batch_and_tier_staging_bytes],
      ["Expert prefetch budget", rank.expert_prefetch_bytes],
    ];
    for (const [label, bytes] of components) {
      append($("estimate-components"), "dt", label);
      append($("estimate-components"), "dd", fileSize(bytes));
    }
  }
}

async function estimateMemory() {
  if ($("estimate-memory").disabled || !$("launch").reportValidity()) return;
  const revision = estimateRevision;
  const generation = state.status.generation;
  const inputs = estimateInputs(launchOptions());
  estimatePending = true;
  estimateReply = null;
  $("estimate-components").replaceChildren();
  updateButtons();
  let reply;
  try {
    const budget = await json("/api/model-memory-estimate", { ...inputs, generation }, 150_000);
    if (budget.generation === generation) reply = { budget };
  } catch (error) {
    reply = { error: errorText(error) };
  } finally {
    if (pendingRefresh) await pendingRefresh;
    await refresh();
    if (revision === estimateRevision) estimateReply = reply;
    estimatePending = false;
    updateButtons();
  }
}

async function reviewDownload(folder = null) {
  const item = visibleSelection();
  if (state.busy || !state.status?.can_start || !item?.downloads.length ||
      !$("launch").reportValidity()) return;
  const options = launchOptions();
  state.busy = true;
  updateButtons();
  try {
    const review = await json("/api/download-review",
      folder === null ? options : { ...options, download_dir: folder }, 22_000);
    if (!visibleSelection() || JSON.stringify(options) !== JSON.stringify(launchOptions())) return;
    if (folder !== null && (!$("download").open || $("download-destination").value.trim() !== folder)) return;
    $("download-files").replaceChildren();
    for (const source of review.files) {
      const row = append($("download-files"), "li", "");
      link(row, source.file || `${source.kind} files`, source.url);
      append(row, "span", ` · ${source.repo} @ ${source.revision} · ${source.bytes == null ? "Size unavailable" : fileSize(source.bytes)}`);
    }
    $("download-title").textContent = `Review download for ${item.title}`;
    $("confirm-download").textContent = `Download and load ${item.title}`;
    $("download-destination").value = review.destination;
    showError($("download-space"), "");
    $("download-space").textContent = `${gib(review.free_bytes)} available on this drive.`;
    const known = review.known_bytes || 0;
    if (review.free_bytes < Math.max(known, (review.model_gib || 0) * 1024 ** 3)) {
      showError($("download-space"), `${gib(review.free_bytes)} available. A fresh download may need more space. The fetcher checks the bytes remaining before it writes.`);
    }
    const unknown = review.unknown_sources || 0;
    $("download-size").textContent = unknown ?
      `${known ? `${fileSize(known)} of known files. ` : ""}Size unavailable for ${countOf(unknown, "source")}.` +
        (review.model_gib != null && review.files.some((file) => file.kind === "model" && file.bytes == null) ?
          ` Catalog estimate for the model file: ${review.model_gib} GiB.` : "") :
      `Combined file size: ${fileSize(known)}. Files already on disk may reduce the transfer.`;
    reviewedDownload = { ...options, download_dir: review.destination, confirmation: review.confirmation };
    if (!$("download").open) $("download").showModal();
  } catch (error) {
    showError($("download").open ? $("download-space") : startup, errorText(error));
  } finally {
    state.busy = false;
    updateButtons();
  }
}

async function launch(download = false) {
  const status = state.status;
  const item = visibleSelection();
  if (!item || state.busy || (download ? $("confirm-download").disabled : $("start").disabled) ||
      !$("launch").reportValidity()) return;
  const options = download ? reviewedDownload : launchOptions();
  let switching = false;
  state.busy = true;
  updateButtons();
  showError(startup, "");
  try {
    if (status.can_start) {
      await json("/api/launch", options);
      if (download) $("download").close();
    } else {
      const stopped = await json("/api/stop", { expected_generation: status.generation });
      switching = true;
      queuedSwitch = { options, generation: stopped.generation, title: item.title };
      runningNotice(`Switching to ${item.title} after Radiance stops.`);
    }
    await refresh();
  } catch (error) {
    if ($("download").open) $("download").close();
    showError(startup, errorText(error));
  } finally {
    if (!switching) state.busy = false;
    updateButtons();
  }
}

async function completeSwitch(status) {
  const pending = queuedSwitch;
  if (!pending || status.generation < pending.generation ||
      (status.stage === "stopping" && status.generation === pending.generation)) return;
  queuedSwitch = undefined;
  try {
    if (status.generation !== pending.generation || status.stage !== "idle" || !status.can_start) {
      throw new Error(`Radiance did not finish stopping. Review the running server before switching to ${pending.title}.`);
    }
    await json("/api/launch", { ...pending.options, expected_generation: pending.generation });
    runningNotice("");
    await refresh();
  } catch (error) {
    runningNotice(errorText(error), true);
  } finally {
    state.busy = false;
    updateButtons();
  }
}

function resource(label, value, detail, fraction) {
  const tile = append($("resources"), "article", "", "resource");
  append(tile, "h3", label);
  append(tile, "strong", value);
  if (fraction != null) {
    const meter = append(tile, "meter");
    meter.min = 0;
    meter.max = 1;
    meter.value = Math.max(0, Math.min(1, fraction));
    meter.setAttribute("aria-label", `${label} used`);
  }
  if (detail) append(tile, "p", detail, "hint");
}

function displayObservedResources(status) {
  $("observed-resources").hidden = !status.observe;
  if (!status.observe) return;
  $("resources").replaceChildren();
  if (status.memory) {
    const { total, available } = status.memory;
    resource("System RAM", `${gib(total - available)} used`, `${gib(available)} available of ${gib(total)}`, (total - available) / total);
  }
  for (const card of status.cards) {
    const detail = [card.power_w != null ? `${Math.round(card.power_w)} W` : "",
      card.temp_c != null ? `${Math.round(card.temp_c)} °C` : "",
      card.busy != null ? `${Math.round(card.busy * 100)}% busy` : ""].filter(Boolean);
    const used = card.vram_bytes == null || card.free_bytes == null ? null : card.vram_bytes - card.free_bytes;
    if (used !== null) detail.unshift(`of ${gib(card.vram_bytes)} VRAM`);
    const name = gpuLabel(card, pciBus(card.bdf));
    resource(name, used === null ? "VRAM unavailable" : `${gib(used)} used`,
      detail.join(" · "), used === null ? null : used / card.vram_bytes);
  }
  if (!status.cards.length) {
    for (const adapter of status.adapters || []) {
      resource(gpuLabel(adapter, adapter.bus, adapter.bytes), "Windows inventory", "", null);
    }
  }
  $("gpu-note").textContent = status.cards.length ? "" : status.ready ?
    "Radiance did not report any GPU readings." : "GPU readings appear when Radiance is running.";
}

function displayDownload(download) {
  $("download-progress").hidden = !download;
  if (!download) return;
  const phases = { preparing: "Preparing download", transferring: "Downloading files",
    verifying: "Verifying files", complete: "Download complete" };
  const headline = download.cancelling ? "Cancelling download" : phases[download.phase] || phases.preparing;
  $("download-stage").textContent = download.repository ? `${headline} · ${download.repository}` : headline;
  const meter = $("download-meter");
  const details = [];
  if (download.total > 0) {
    meter.max = download.total;
    meter.value = download.bytes;
    details.push(`${download.bytes.toLocaleString()} / ${download.total.toLocaleString()} bytes`);
  } else {
    meter.removeAttribute("value");
  }
  if (!download.cancelling && download.phase === "transferring" && download.rate > 0) {
    details.push(`${(download.rate / 1048576).toFixed(1)} MiB/s`);
    if (download.eta != null) {
      details.push(download.eta < 60 ? `${download.eta} sec left` : `${Math.ceil(download.eta / 60)} min left`);
    }
  }
  $("download-rate").textContent = details.join(" · ");
  $("cancel-download").disabled = !download.can_cancel || state.busy;
}

function runningNotice(message, error = false) {
  const output = $("running-message");
  output.hidden = !message;
  output.textContent = message;
  output.classList.toggle("error", error);
}

function displayRunningServer(status, phase) {
  const active = status?.active;
  const title = active?.title;
  $("running-identity").textContent = active ? [title || "Radiance server",
    title && active.model && title !== active.model ? active.model : "", phase,
    `Port ${active.port}`].filter(Boolean).join(" · ") : phase;
  const placement = (active?.devices || []).map((card) => {
    const held = active.model_vram[String(card.card)];
    return gpuLabel(card, pciBus(card.bdf), card.vram_bytes) +
      (held == null ? "" : ` · ${gib(held)} held by model`);
  });
  if (!placement.length && active?.requested_buses.length) {
    placement.push(`Requested PCI ${active.requested_buses.length === 1 ? "bus" : "buses"} ${active.requested_buses.join(", ")}`);
  }
  const profile = active?.profile && active.profile !== active.model ? `Profile ${active.profile}` : "";
  $("running-placement").textContent = [profile, placement.join(" / ")].filter(Boolean).join(" · ");
  $("running-placement").hidden = !$("running-placement").textContent;
  const monitor = active?.monitor || "";
  $("open-monitor").hidden = !monitor;
  $("monitor-access").hidden = !monitor;
  $("monitor-address").textContent = monitor;
  $("copy-monitor-key").hidden = active?.monitor_key !== "temporary" || !monitor;
  $("monitor-instructions").textContent = active?.monitor_key === "temporary" ?
    "Copy this server’s temporary API key and paste it into the Radiance Fleet prompt in your browser." :
    active?.monitor_key === "configured" ? "Enter your configured Radiance API key in the Fleet prompt in your browser." :
      "Opens Radiance Fleet on this computer.";
  if (!monitor) $("monitor-access").open = false;
}

function displayStatus(status) {
  const previous = state.status;
  state.status = status;
  displayDownload(status.download);
  const phases = { idle: "No model loaded", launching: "Launching", downloading: "Downloading",
    starting: "Loading model", loading: "Loading model", observing: "Connecting", ready: "Ready",
    stopping: "Stopping", failed: "Startup failed", unauthorized: "API key required",
    unavailable: "Radiance unavailable", not_ready: "Model unavailable" };
  const failed = ["failed", "unauthorized", "unavailable"].includes(status.stage);
  $("connection").textContent = phases[status.stage] || "Unavailable";
  if (previous?.generation !== status.generation && !queuedSwitch) runningNotice("");
  displayRunningServer(status, phases[status.stage] || "Unavailable");
  $("engine-port").placeholder = status.engine_port || "Launcher default";
  $("connection-dot").classList.toggle("ready", status.ready);
  $("connection-dot").classList.toggle("working", ["launching", "downloading", "starting", "loading", "stopping"].includes(status.stage));
  if (!previous || status.message !== previous.message || status.stage !== previous.stage) {
    showError(startup, status.message);
    startup.classList.toggle("error", failed);
    displayEngineMessage(status.message, failed);
  }
  $("client-api").hidden = !status.client_api;
  $("client-base-url").textContent = status.client_api?.base_url || "";
  $("client-model-id").textContent = status.client_api?.model || "";
  $("connected-version").hidden = !status.engine_version;
  $("connected-version").textContent = status.engine_version ? `Connected engine ${status.engine_version}` : "";
  displayObservedResources(status);
  updateBusChoices();
  $("log-section").hidden = !status.log;
  if ($("log").textContent !== status.log) $("log").textContent = status.log;
  if (previous?.stage === "downloading" && !["downloading", "launching"].includes(status.stage)) void loadCatalog();
  if (previous?.can_stop && !status.can_stop && status.stage === "idle") {
    $("api-mode").checked = false;
    $("api-auth").value = "";
    $("api-auth-fields").hidden = true;
  }
  updateButtons();
  document.dispatchEvent(new CustomEvent("brilliance:status", { detail: status }));
  void completeSwitch(status);
}

function displayEngineMessage(message, failed) {
  const output = $("chat-engine-status");
  if (output.textContent !== message) output.textContent = message;
  output.classList.toggle("error", failed);
  output.hidden = !message;
}

let pendingRefresh;
async function refresh() {
  if (pendingRefresh) return pendingRefresh;
  pendingRefresh = (async () => {
    try {
      displayStatus(await json("/api/status"));
    } catch {
      state.status = null;
      $("connection").textContent = "Desktop offline";
      $("connection-dot").classList.remove("ready", "working");
      $("observed-resources").hidden = true;
      displayRunningServer(null, "Desktop offline");
      const saved = await preferences;
      displayEngineMessage(saved?.desktop ? "Brilliance Desktop is reconnecting. If it stays offline, close and reopen the app." :
        "The local companion is offline. Restart it, then reopen this page.", true);
      document.dispatchEvent(new CustomEvent("brilliance:status", { detail: { ready: false, models: [] } }));
      updateButtons();
    } finally {
      pendingRefresh = null;
    }
  })();
  return pendingRefresh;
}

const catalogFilters = [...document.querySelectorAll("[data-filter]")];
function setFilter(name) {
  state.filter = name;
  const label = name === "local" ? "Search local files" : "Search profiles";
  $("model-search").placeholder = label;
  $("model-search").labels[0].textContent = label;
  for (const filter of catalogFilters) filter.setAttribute("aria-pressed", String(filter.dataset.filter === name));
  renderCatalog();
}
localFile.addEventListener("input", validateLocalFile);
$("api-mode").addEventListener("change", () => { $("api-auth-fields").hidden = !$("api-mode").checked; });
$("buses").addEventListener("input", updateBusChoices);
$("launch").addEventListener("input", updateButtons);
$("launch").addEventListener("change", updateButtons);
$("estimate-memory").addEventListener("click", () => void estimateMemory());
$("model-search").addEventListener("input", renderCatalog);
for (const filter of catalogFilters) filter.addEventListener("click", () => setFilter(filter.dataset.filter));
$("browse").addEventListener("click", () => openPicker($("folder").value));
$("use-picker-folder").addEventListener("click", () => {
  if (!currentFolder || !folderChoice) return;
  const pick = folderChoice;
  $("picker").close();
  pick(currentFolder);
});
$("close-picker").addEventListener("click", () => $("picker").close());
$("picker").addEventListener("close", () => {
  ++folderRequest;
  if (document.activeElement === document.body) pickerOpener?.focus();
});
$("folder-form").addEventListener("submit", (event) => {
  event.preventDefault();
  void openFolder($("folder").value);
});
$("launch").addEventListener("submit", (event) => {
  event.preventDefault();
  void launch();
});
$("launch").addEventListener("invalid", (event) => {
  const details = event.target.closest("details");
  if (details) details.open = true;
}, true);
$("review-download").addEventListener("click", () => void reviewDownload());
$("download-destination").addEventListener("input", () => {
  reviewedDownload = undefined;
  $("download-space").textContent = "Check this folder to see its available space.";
  updateButtons();
});
$("check-destination").addEventListener("click", () => void reviewDownload($("download-destination").value.trim()));
$("browse-destination").addEventListener("click", () => {
  const destination = $("download-destination");
  openPicker(destination.value, (folder) => {
    destination.value = folder;
    reviewedDownload = undefined;
    void reviewDownload(folder);
  }, null, "Choose a download folder");
});
$("close-download").addEventListener("click", () => $("download").close());
$("download").addEventListener("close", () => {
  reviewedDownload = undefined;
  const target = $("review-download").hidden ? $("start") : $("review-download");
  if (!target.hidden) target.focus();
});
$("confirm-download").addEventListener("click", () => { if (reviewedDownload) void launch(true); });
$("cancel-download").addEventListener("click", async () => {
  state.busy = true;
  $("cancel-download").disabled = true;
  try {
    await json("/api/download-cancel", {});
  } catch (error) {
    showError(startup, errorText(error));
  } finally {
    state.busy = false;
  }
});
$("stop").addEventListener("click", async () => {
  const generation = state.status?.generation;
  if (state.busy || !state.status?.can_stop) return;
  state.busy = true;
  updateButtons();
  runningNotice("");
  try {
    await json("/api/stop", { expected_generation: generation });
    await refresh();
  } catch (error) {
    runningNotice(errorText(error), true);
  } finally {
    state.busy = false;
    updateButtons();
  }
});

$("open-chat").addEventListener("click", async () => {
  const status = state.status;
  const model = status?.active?.chat_model;
  if (!model || state.busy) return;
  const provider = "brilliance-radiance";
  state.busy = true;
  updateButtons();
  runningNotice("");
  try {
    const chat = await json("/api/chat");
    if (chat.session && !chat.local) {
      throw new Error("An external-provider chat is open. Use the model picker in Desktop Sandbox to choose Local Radiance when you’re ready.");
    }
    if (chat.session && (chat.model !== model || chat.engine_unavailable || chat.model_blocked)) {
      await json("/api/goose/chat-models", { session: chat.session, generation: chat.generation,
        provider, model, local_engine: status.generation }, 60_000);
    } else if (!chat.session) {
      const saved = await json("/api/preferences");
      await json("/api/chat/session", { provider, model, local_engine: status.generation,
        workspace: saved.workspaces.selected });
    }
    location.hash = "chat";
    $("chat").dispatchEvent(new Event("sandboxrefresh"));
  } catch (error) {
    runningNotice(errorText(error), true);
  } finally {
    state.busy = false;
    updateButtons();
  }
});

$("open-monitor").addEventListener("click", async () => {
  const status = state.status;
  if (!status?.active?.monitor) return;
  $("monitor-access").open = true;
  try {
    await json("/api/live-monitor", { action: "open", generation: status.generation });
  } catch (error) {
    runningNotice(errorText(error), true);
  }
});

$("copy-monitor-key").addEventListener("click", async () => {
  const generation = state.status?.generation;
  try {
    const { key } = await json("/api/live-monitor", { action: "copy-key", generation });
    await navigator.clipboard.writeText(key);
    runningNotice("API key copied. Paste it into the Radiance Fleet prompt.");
  } catch (error) {
    runningNotice(errorText(error), true);
  }
});

void loadCatalog();
void refresh();
setInterval(() => { if (!document.hidden || queuedSwitch) void refresh(); }, 2000);


// Feature scripts own the contents of named Dashboard mounts.
export function dashboardMount(name) {
  return document.querySelector('[data-sandbox-mount="' + CSS.escape(name) + '"]');
}
