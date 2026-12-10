import { brandHeading, copyButton, renderMarkdown } from "./markdown.js";

const $ = (id) => document.getElementById(id);
const localFile = $("model-path");
const startup = $("launch-message");
copyButton($("copy-base-url"), "Copy URL", () => $("client-base-url").textContent);
copyButton($("copy-model-id"), "Copy model ID", () => $("client-model-id").textContent);
const state = { catalog: null, status: null, busy: false, profile: "", filter: "recommended" };
let verifiedFile = "";
let fileError = "";
let fileCheck = 0;
let fileTimer;
const workspaces = [...document.querySelectorAll(".workspace > .view")];
const nav = [...document.querySelectorAll(".nav-item")];

function showWorkspace(event) {
  if (location.hash === "#monitor") history.replaceState(null, "", "#models");
  const name = location.hash.slice(1);
  const active = workspaces.find((view) => view.id === name) || workspaces[0];
  const focusedView = document.activeElement?.closest(".view");
  for (const view of workspaces) view.hidden = view !== active;
  for (const link of nav) {
    if (link.hash === `#${active.id}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (event && focusedView && focusedView !== active) {
    const heading = active.querySelector("h1");
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
  }
  if (event) void json("/api/preferences/view", { view: active.id }).catch(() => {});
}

window.addEventListener("hashchange", showWorkspace);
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
const selected = () => state.catalog?.profiles.find((x) => x.profile === state.profile);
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
  localFile.value = "";
  $("buses").value = "";
  $("context").value = "";
  $("parallel").value = "";
  $("drafting").value = "default";
  $("api-mode").checked = false;
  $("api-auth").value = "";
  $("api-auth-fields").hidden = true;
  validateLocalFile();
}

function updateSelection() {
  const item = selected();
  const model = item?.entries[0];
  const detected = model?.detected;
  const manual = localFile.value.trim();
  $("profile-title").textContent = item?.title || "Select a model profile";
  $("profile-name").textContent = item ? `${item.profile} · ${describe(item, false)}` : "";
  $("load-settings").hidden = !item;
  localFile.placeholder = detected ? "Use the detected file" : "Paste a local .rad path";
  $("context").placeholder = model?.defaults["max-model-len"] || "Profile default";
  $("parallel").placeholder = model?.defaults["max-num-seqs"] || "Profile default";
  const info = manual ? fileError || (manual === verifiedFile ? "" : "Checking file…") :
    detected || (item ? "No local copy detected." : "");
  $("model-info").textContent = info;
  $("model-info").classList.toggle("error", Boolean(manual && fileError));
  $("source-links").replaceChildren();
  if (item) {
    const modelSource = item.downloads.find((source) => source.kind === "model");
    if (modelSource) link($("source-links"), "Model files on Hugging Face ↗", modelSource.url);
  }
  for (const row of $("model-list").querySelectorAll("button")) {
    if (row.dataset.profile) row.setAttribute("aria-pressed", String(row.dataset.profile === state.profile));
  }
  updateBusChoices();
  updateButtons();
}

function updateBusChoices() {
  const host = $("bus-options");
  const adapters = state.status?.adapters || [];
  const needed = Number(selected()?.entries[0].defaults.tp || 1);
  const picked = $("buses").value.split(",").map((bus) => bus.trim()).filter(Boolean);
  const description = adapters.length ? `${countOf(adapters.length, "AMD adapter")} detected. Profile requests ${countOf(needed, "GPU")}.` : "";
  $("profile-fit").textContent = picked.length && needed !== picked.length ?
    `${description} Select ${needed} buses or clear the field to use profile defaults.` :
    adapters.length && adapters.length < needed ? `${description} This PC reports fewer adapters than the profile requires.` : description;
  const fingerprint = JSON.stringify([adapters, picked]);
  if (host.dataset.devices === fingerprint) return;
  host.dataset.devices = fingerprint;
  host.replaceChildren();
  for (const card of adapters) {
    const id = String(card.bus);
    const control = button(host, `Bus ${id}`, () => {
      $("buses").value = (picked.includes(id) ? picked.filter((bus) => bus !== id) : [...picked, id]).join(",");
      updateBusChoices();
      host.querySelector(`[data-bus="${id}"]`)?.focus();
    });
    control.dataset.bus = id;
    control.title = [card.name, card.bytes && gib(card.bytes)].filter(Boolean).join(" · ");
    control.setAttribute("aria-pressed", String(picked.includes(id)));
  }
}

function updateButtons() {
  const item = selected();
  const running = !state.status?.can_start || state.busy;
  const manual = localFile.value.trim();
  const local = manual ? manual === verifiedFile : Boolean(item?.entries[0].detected);
  const loaded = item && state.status?.ready && item.profile === state.status.profile;
  $("profile-state").textContent = loaded ? "Loaded" : local ? "On this PC" : "Download available";
  $("profile-state").hidden = !loaded && !local && (Boolean(manual) || !item?.downloads.length);
  $("start").disabled = running || !item || !local;
  $("review-download").hidden = !item?.downloads.length || Boolean(manual) || local;
  $("start").hidden = !$("review-download").hidden;
  $("review-download").disabled = running;
  $("confirm-download").disabled = running || !reviewedDownload;
  $("stop").disabled = !state.status?.can_stop || state.busy;
  $("stop").hidden = !state.status?.can_stop;
  $("open-chat").hidden = !state.status?.ready;
  $("load-blocked").textContent = running && state.status?.ready && state.status.profile !== state.profile ?
    `Stop ${state.status.profile || "the running model"} to load another profile.` : "";
}

function renderCatalog() {
  const catalog = $("model-list");
  catalog.replaceChildren();
  const search = $("model-search").value.trim().toLowerCase();
  if (state.filter === "local") {
    const files = (state.catalog?.local_models || []).filter((item) => item.path.toLowerCase().includes(search));
    for (const file of files) {
      const row = button(catalog, "", () => {
        const match = state.catalog.profiles.find((item) =>
          filename(item.entries[0].configured) === filename(file.name));
        if (!match) return;
        setProfile(match.profile);
        localFile.value = file.path;
        validateLocalFile();
        localFile.focus();
      }, "catalog-row");
      row.disabled = !state.catalog.profiles.some((item) =>
        filename(item.entries[0].configured) === filename(file.name));
      append(row, "strong", file.name);
      append(row, "small", `${gib(file.bytes)} · ${file.path}`);
      if (row.disabled) append(row, "small", "No matching profile");
    }
    if (!files.length) append(catalog, "p", "No scanned model files match.", "hint");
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

function finishWelcome() {
  ++guideRequest;
  welcome.close();
  $("open-welcome").focus();
}

$("open-welcome").addEventListener("click", openWelcome);
$("welcome-start").addEventListener("click", finishWelcome);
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
  const view = saved?.preferences.view === "monitor" ? "models" : saved?.preferences.view;
  if (!location.hash && view && view !== "chat" && workspaces.some((entry) => entry.id === view)) {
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
      if (selected() && !selected().recommended && state.filter === "recommended") {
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
    setFilter(match.recommended ? "recommended" : "all");
    setProfile(match.profile);
  } else {
    $("model-search").value = model || "";
    setFilter("all");
    $("model-search").focus();
  }
}

const scanSettings = $("scan-settings");
let scanPhase;
let scanPoll;
const countOf = (count, singular) => `${count} ${singular}${count === 1 ? "" : "s"}`;
function setScanStatus(scan) {
  const active = scan.phase === "scanning";
  $("rescan").disabled = active;
  $("scan-cancel").hidden = !active;
  $("scan-cancel").disabled = false;
  $("scan-activity").hidden = scan.phase === "idle";
  const folders = countOf(scan.folders, "folder");
  const models = countOf(scan.found, "local model");
  const messages = {
    scanning: `Scanning ${scan.folder || "local folders"} · ${folders} · ${models}`,
    complete: `Found ${models} in ${folders}.`,
    cancelled: "Scan cancelled. Showing the last completed catalog.",
    error: scan.error,
  };
  showError($("scan-progress"), scan.phase === "error" ? scan.error : "");
  $("scan-progress").textContent = messages[scan.phase] || "";
  if (scan.phase === "complete" && scanPhase !== "complete") void loadCatalog();
  scanPhase = scan.phase;
  clearTimeout(scanPoll);
  if (active) scanPoll = setTimeout(pollScan, 800);
}

async function pollScan() {
  try {
    setScanStatus(await json("/api/model-scan"));
  } catch (error) {
    scanPhase = undefined;
    $("rescan").disabled = false;
    $("scan-activity").hidden = false;
    showError($("scan-progress"), errorText(error));
  }
}

async function scanAction(action) {
  try {
    setScanStatus(await json(`/api/model-scan/${action}`, {}));
  } catch (error) {
    $("scan-activity").hidden = false;
    showError($("scan-progress"), errorText(error));
  }
}

$("scan-settings-open").addEventListener("click", async () => {
  showError($("scan-error"), "");
  scanSettings.showModal();
  try {
    const saved = (await json("/api/preferences")).preferences.model_scan;
    $("scan-folders").value = (saved.folders || []).join("\n");
    $("scan-exclusions").value = (saved.exclude || []).join("\n");
  } catch (error) {
    showError($("scan-error"), errorText(error));
  }
});
$("scan-settings-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const lines = (id) => $(id).value.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  try {
    await json("/api/model-scan/settings", { folders: lines("scan-folders"), exclude: lines("scan-exclusions") });
    scanSettings.close();
    void loadCatalog();
  } catch (error) {
    showError($("scan-error"), errorText(error));
  }
});
scanSettings.addEventListener("close", () => $("scan-settings-open").focus());
$("scan-cancel").addEventListener("click", () => void scanAction("cancel"));
window.addEventListener("hashchange", () => { if (location.hash === "#models") void pollScan(); });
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
    if (match) setProfile(match.profile);
  }
  localFile.value = entry.path;
  ++fileCheck;
  verifiedFile = entry.path;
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
  updateSelection();
  if (!path) return;
  fileTimer = setTimeout(async () => {
    try {
      await json(`/api/model-file?path=${encodeURIComponent(path)}`);
      if (request === fileCheck) verifiedFile = path;
    } catch (error) {
      if (request === fileCheck) fileError = errorText(error);
    }
    if (request === fileCheck) updateSelection();
  }, 180);
}

let reviewedDownload;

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

async function reviewDownload(folder = null) {
  const item = selected();
  if (state.busy || !item?.downloads.length || !$("launch").reportValidity()) return;
  const options = launchOptions();
  state.busy = true;
  updateButtons();
  try {
    const review = await json("/api/download-review", folder === null ? options : { ...options, download_dir: folder });
    if (JSON.stringify(options) !== JSON.stringify(launchOptions())) return;
    if (folder !== null && (!$("download").open || $("download-destination").value.trim() !== folder)) return;
    $("download-files").replaceChildren();
    for (const source of review.files) {
      const row = append($("download-files"), "li", "");
      link(row, source.file || `${source.kind} files`, source.url);
      append(row, "span", ` · ${source.repo} @ ${source.revision}`);
    }
    $("download-destination").value = review.destination;
    showError($("download-space"), "");
    $("download-space").textContent = `${gib(review.free_bytes)} available on this drive.`;
    if (review.model_gib && review.free_bytes < review.model_gib * 1024 ** 3) {
      showError($("download-space"), `${gib(review.free_bytes)} available. A fresh download may need more space. The fetcher checks the bytes remaining before it writes.`);
    }
    $("download-size").textContent = review.model_gib == null ? "Open the source link to check file sizes." :
      `About ${review.model_gib} GiB for the model. Extra files listed above may add to the download.`;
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
  if (!$("launch").reportValidity() || state.busy || !state.status?.can_start || !selected()) return;
  state.busy = true;
  updateButtons();
  showError(startup, "");
  try {
    await json("/api/launch", download ? reviewedDownload : launchOptions());
    if (download) $("download").close();
    await refresh();
  } catch (error) {
    if ($("download").open) $("download").close();
    showError(startup, errorText(error));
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
    const name = card.bdf ? `${card.name || "GPU"} · PCI ${card.bdf}` : card.name || "GPU";
    resource(name, used === null ? "VRAM unavailable" : `${gib(used)} used`,
      detail.join(" · "), used === null ? null : used / card.vram_bytes);
  }
  if (!status.cards.length) {
    for (const adapter of status.adapters || []) {
      resource(adapter.name, `PCI bus ${adapter.bus}`,
        adapter.bytes ? `${gib(adapter.bytes)} VRAM · Windows inventory` : "Windows inventory", null);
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
  for (const filter of catalogFilters) filter.setAttribute("aria-pressed", String(filter.dataset.filter === name));
  renderCatalog();
}
localFile.addEventListener("input", validateLocalFile);
$("api-mode").addEventListener("change", () => { $("api-auth-fields").hidden = !$("api-mode").checked; });
$("buses").addEventListener("input", updateBusChoices);
$("rescan").addEventListener("click", () => void scanAction("start"));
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
  state.busy = true;
  updateButtons();
  try {
    await json("/api/stop", {});
    await refresh();
  } catch (error) {
    showError(startup, errorText(error));
  } finally {
    state.busy = false;
    updateButtons();
  }
});

void loadCatalog();
void refresh();
setInterval(() => { if (!document.hidden) void refresh(); }, 2000);


// Feature scripts own the contents of named Dashboard mounts.
export function dashboardMount(name) {
  return document.querySelector('[data-sandbox-mount="' + CSS.escape(name) + '"]');
}
