import { brandHeading, copyButton, renderMarkdown } from "./markdown.js";

const $ = (id) => document.getElementById(id);
const localFile = $("model-path");
const startup = $("launch-message");
copyButton($("copy-base-url"), "Copy URL", () => $("client-base-url").textContent);
copyButton($("copy-model-id"), "Copy model ID", () => $("client-model-id").textContent);
// discover: a Discover community container replacing the selected profile's model ({ repo, file, ... }).
const state = { catalog: null, status: null, busy: false, profile: "", filter: "recommended", discover: null, localChoice: "" };
let verifiedFile = "";
let resolvedFile = "";
let verifiedBytes;
let fileError = "";
let fileCheck = 0;
let fileTimer;
const plugin = $("plugin");
let plugins = null;
let estimateKey;
let estimateReply;
let estimatePending = false;
let estimateRevision = 0;
// The memory reading compared with the shown estimate: { pending, sample, note }.
let estimateLive = null;
let estimateLiveSerial = 0;
// What the plan details were last drawn from, so a status tick only updates the age line.
let estimatePainted = null;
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
  if (active.id === "models" && !runningRoute) revealCatalogSelection();
  for (const link of nav) {
    if (link.hash === `#${active.id}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (runningRoute) {
    const running = $("running-model");
    running.hidden = false;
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
  if (path === "/api/status" && !$("log-section").open) headers["X-Brilliance-Log"] = "omit";
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {
    headers, signal: timeout === null ? undefined : AbortSignal.timeout(timeout),
    method: body === undefined ? "GET" : "POST",
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    const error = new Error(data.error?.message || data.error || response.statusText);
    // Only the memory estimate's engine refusal carries plan facts, for display. It stays an error.
    if (path === "/api/model-memory-estimate" && response.status === 400 && data?.refused === true) {
      error.estimate = { generation: data.generation, refused: true, plan_state: data.plan_state, plan: data.plan };
    }
    throw error;
  }
  return response;
}

export async function json(path, body, timeout) {
  const response = await api(path, body, timeout);
  return response.status === 204 ? null : response.json();
}

// Native changes can span several ACP deadlines. Post once and keep the
// controls pending until a fresh snapshot establishes the effective state.
export async function applyChatChange(path, body, render = () => {}) {
  let failure;
  try {
    await json(path, body, null);
  } catch (error) {
    failure = error;
  }
  for (;;) {
    const chat = await json("/api/chat").catch(() => null);
    if (chat) {
      render(chat);
      if (chat.session !== body.session) throw new Error("The chat changed. Review the current chat.");
      if (!chat.operating && chat.state !== "starting") {
        if (failure) throw failure;
        if (chat.state !== "ready" || (body.mode ? chat.mode !== body.mode || chat.mode_error :
            chat.model_blocked || chat.provider !== body.provider || chat.model !== body.model ||
            (body.effort != null && chat.effort !== body.effort))) {
          throw new Error("Goose could not confirm the requested change. Review the current chat.");
        }
        return;
      }
    }
    await new Promise(resolve => setTimeout(resolve, 500));
  }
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

// What the profile says about its model file (catalog.NOTE), with the model card it comes from.
function showNote(node, note) {
  node.hidden = !note;
  node.replaceChildren();
  if (!note) return;
  append(node, "span", `${note.text} `);
  link(node, "Model card ↗", note.url);
}

const gib = (bytes) => `${(bytes / (1024 ** 3)).toLocaleString(undefined, { maximumFractionDigits: 1 })} GiB`;
function fileSize(bytes) {
  if (bytes >= 1024 ** 3) return gib(bytes);
  if (bytes >= 1024 ** 2) return `${(bytes / (1024 ** 2)).toLocaleString(undefined, { maximumFractionDigits: 1 })} MiB`;
  return `${bytes.toLocaleString()} bytes`;
}
function profileByName(name) {
  if (typeof name === "string" && /^experimental[\\/][a-z0-9][a-z0-9._-]*$/i.test(name)) {
    name = name.slice(13);
    if (name === "hy4-2card-m300-batch2048") name += "-legacy";
  }
  const native = state.catalog?.native_profile;
  return native && name === native.profile ? native : state.catalog?.profiles.find((x) => x.profile === name);
}
const selected = () => profileByName(state.profile);
function visibleSelection() {
  const item = selected();
  if (!item) return null;
  if (state.filter === "local") {
    const path = localFile.value.trim() || item.entries[0].detected;
    return path && [...$("model-list").querySelectorAll("[data-file]")].some((row) =>
      pathKey(row.dataset.file) === pathKey(path)) ? item : null;
  }
  if (item === state.catalog.native_profile && !state.localChoice) return item;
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

// The GPUs a profile uses (catalog.profile_gpus): its tp, or stages x tp for a pipeline profile (PP2xTP2: 4).
export const gpusOf = (item) => Number(item?.gpus || item?.entries[0].defaults.tp || 1);
const modelSource = (item) => item?.downloads.find((source) => source.kind === "model");
const canDownload = (item) => item?.downloads.length && !modelSource(item)?.unavailable;

function describe(item, showDetection = true) {
  const gpus = item.entries[0].defaults.tp || item.pipeline ? gpusOf(item) : 0;
  const cards = gpus ? `${gpus} GPU${gpus === 1 ? "" : "s"}` : item.source;
  const here = showDetection && item.entries[0].detected;
  const size = !here && modelSource(item)?.unavailable ? " · Local copy required" :
    item.download_gib == null ? "" : ` · ${item.download_gib} GiB${here ? "" : " download"}`;
  const found = here ? " · On this PC" : "";
  const capability = item.entries[0].capability;
  return `${capability ? `${capability} · ` : ""}${cards}${size}${found}`;
}

// The fit hint the companion computed for a profile (discover.profile_fit), the same one Discover shows.
const STARTER = "minicpm5-2b-1card";
const fitText = { fits: "Likely fits", short: "Needs more hardware", unknown: "Fit unknown" };
function fitBadge(parent, fit) {
  if (!fit) return null;
  const badge = append(parent, "span", fitText[fit.state] || fitText.unknown, `fit-badge ${fit.state}`);
  badge.title = `${fit.reason ? `${fit.reason} ` : ""}A hint, not a promise.`;
  return badge;
}

function collapseEditors() {
  for (const panel of $("launch").querySelectorAll("details")) panel.open = false;
}
function showDetail(focus = true) {
  $("models").classList.add("show-detail");
  const panel = document.querySelector(".model-detail");
  panel.scrollTop = 0;
  if (focus) $("profile-title").focus({ preventScroll: true });
}
function showLibrary(search = false) {
  $("models").classList.remove("show-detail");
  const current = $("model-list").querySelector('[aria-pressed="true"]');
  const control = search || !current ? $("model-search") : current;
  control.focus({ preventScroll: true });
  control.scrollIntoView({ block: "nearest" });
}
function setProfile(name) {
  if (state.profile === name) return;
  state.profile = name;
  state.discover = null;
  state.localChoice = "";
  localFile.value = "";
  const needed = gpusOf(selected());
  const existing = pickedBuses();
  const active = state.status?.active;
  const assigned = active?.devices.map((card) => String(pciBus(card.bdf))).filter((bus) => bus !== "null") || [];
  // An isolated rank can report just its own GPU. Preserve the complete launch order.
  const requested = (active?.requested_buses || []).map(String);
  const prior = requested.length > assigned.length ? requested : assigned;
  const compatible = (ids) => ids.length === needed && new Set(ids).size === needed && ids.every((id) =>
    state.status?.adapters?.some((card) => String(card.bus) === id && !card.integrated));
  // This profile's settings from its last load (saved per profile, so nothing carries over to another).
  const saved = state.catalog?.load_settings?.[name];
  // Inventory may arrive later. Keep a stale selection visible for correction too.
  // Status polls never rewrite the field, and Switch verifies the effective cards.
  $("buses").value = saved ? saved.buses || "" :
    compatible(existing) ? existing.join(",") : compatible(prior) ? prior.join(",") : "";
  $("context").value = saved?.context ?? "";
  $("parallel").value = saved?.parallel ?? "";
  $("drafting").value = saved?.drafting === "off" ? "off" : "default";
  collapseEditors();
  $("engine-port").value = "";
  $("api-mode").checked = false;
  $("api-auth").value = "";
  $("api-auth-fields").hidden = true;
  validateLocalFile();
}

// Selecting a detected profile can replace a scanned or Discover file on the same profile.
function chooseCatalogProfile(name) {
  if (state.profile !== name) setProfile(name);
  else if (state.discover || state.localChoice || localFile.value || fileError) {
    state.discover = null;
    state.localChoice = "";
    localFile.value = "";
    validateLocalFile();
  }
}

function rememberLoadSettings(options) {
  if (!state.catalog || !options?.profile) return;
  const buses = options.buses.split(",").map((bus) => bus.trim()).filter(Boolean)
    .map((bus) => String(/^0x/i.test(bus) ? parseInt(bus, 16) : Number(bus))).join(",");
  state.catalog.load_settings = { ...state.catalog.load_settings, [options.profile]: {
    buses, context: options.context, parallel: options.parallel,
    drafting: options.discover ? "default" : options.drafting } };
}

// Several profiles can share a title (a family on two card counts); then the card count tells them apart.
// A profile's title, told apart from others with the same title by its variant (catalog.family_and_variant:
// "EAGLE drafter", "16 GB cards"), then by its GPU count.
function variantTitle(item) {
  return item.variant && !item.title.includes(item.variant) ? `${item.title} · ${item.variant}` : item.title;
}
function displayTitle(item) {
  const others = (state.catalog?.profiles || []).filter((other) => other !== item && other.title === item.title);
  if (!others.length) return item.title;
  const label = variantTitle(item);
  return others.some((other) => variantTitle(other) === label) ? `${label} (${countOf(gpusOf(item), "GPU")})` : label;
}

function revealCatalogSelection() {
  const list = $("model-list");
  const row = list.querySelector('[aria-pressed="true"]');
  if (!row || !list.clientHeight) return;
  // Scroll only the list. The detail pane and page keep their positions.
  const bounds = list.getBoundingClientRect();
  const selected = row.getBoundingClientRect();
  if (selected.top < bounds.top) list.scrollTop += selected.top - bounds.top;
  else if (selected.bottom > bounds.bottom) list.scrollTop += selected.bottom - bounds.bottom;
}

function updateSelection() {
  const item = visibleSelection();
  const model = item?.entries[0];
  const detected = model?.detected;
  const manual = localFile.value.trim();
  const path = state.discover?.file || manual || detected;
  const file = !$("preset-picker").hidden && state.localChoice && state.detailFile;
  const name = item && path ? path.split(/[\\/]/).at(-1) : file?.name;
  $("profile-title").textContent = name || (item ? displayTitle(item) : "Select a model");
  $("profile-title").title = item && path || file?.path || "";
  $("copy-file").hidden = !item || !path || Boolean(state.discover);
  $("profile-name").textContent = item ? `Profile ${item.profile} · ${item.source}` : "";
  $("launch").hidden = !item;
  const manualNative = item && item === state.catalog.native_profile && !state.localChoice;
  $("native-file").setAttribute("aria-pressed", String(Boolean(manualNative)));
  localFile.placeholder = detected ? "Use the detected file" : "Paste a local .rad path";
  $("context").placeholder = model?.defaults["max-model-len"] || "Profile default";
  $("parallel").placeholder = model?.defaults["max-num-seqs"] || "Profile default";
  updateContextHint();
  $("engine-port").placeholder = state.status?.engine_port ? String(state.status.engine_port) : "Automatic";
  const bytes = manual ? verifiedBytes : model?.detected_bytes;
  const info = manual ? fileError || (manual === verifiedFile ? "File verified" : "Checking file…") :
    detected || "No local copy detected.";
  $("model-info").textContent = bytes == null ? info : `${info} · ${fileSize(bytes)} on disk`;
  $("model-info").classList.toggle("error", Boolean(manual && fileError));
  $("preset-summary").textContent = item ? item === state.catalog.native_profile ? "No preset · 1 GPU" :
    displayTitle(item) : "Choose a preset";
  const community = item ? state.discover : null;
  if (community) {
    $("model-info").textContent = `${community.file} from Hugging Face · ${community.bytes == null ? "size unknown" : fileSize(community.bytes)} · not on this PC yet`;
    $("model-info").classList.remove("error");
    $("discover-choice-text").textContent = `${community.repo} · ${community.file}, loaded with ${displayTitle(item)}. Drafting is off.`;
  }
  // One plain line under the title; the profile name, file path and sources sit under Details and Model file.
  const tp = gpusOf(item);
  const where = manualNative && !manual ? "Choose a local .rad file" :
    community ? `${community.bytes == null ? "" : `${fileSize(community.bytes)} · `}from Hugging Face` :
    manual || detected ? `${bytes == null ? "" : `${fileSize(bytes)} · `}On this PC` :
    `${item?.download_gib == null ? "" : `${item.download_gib} GiB · `}Not downloaded`;
  $("profile-summary").textContent = item ? [model.capability, countOf(tp, "GPU"), where,
    $("preset-picker").hidden && path ? displayTitle(item) : ""].filter(Boolean).join(" · ") :
    file ? "Choose a preset or use this file without one." : "Choose a model from the library or open a .rad file.";
  if (item?.profile_warning) append($("profile-summary"), "strong", " · " + item.profile_warning);
  showNote($("profile-note"), community ? null : item?.note);
  $("file-summary").textContent = manualNative && !manual ? "Browse or paste a path" :
    community ? "Hugging Face" : manual ? "Selected file" : detected ? "Detected" : "Not downloaded";
  $("discover-choice").hidden = !community;
  $("drafting").disabled = Boolean(community);
  if (community) $("drafting").value = "off";
  $("source-links").replaceChildren();
  if (community) link($("source-links"), "Model files on Hugging Face ↗", community.url);
  else if (item) {
    const source = modelSource(item);
    if (source && !source.unavailable) link($("source-links"), "Model files on Hugging Face ↗", source.url);
  }
  const list = $("model-list");
  const previous = list.querySelector('[aria-pressed="true"]');
  for (const row of list.querySelectorAll("button")) {
    if (row.dataset.file) row.setAttribute("aria-pressed", String(pathKey(row.dataset.file) ===
      pathKey(state.localChoice || manual || detected || "")));
    else if (row.dataset.profile) row.setAttribute("aria-pressed", String(row.dataset.profile === item?.profile));
  }
  if (previous !== list.querySelector('[aria-pressed="true"]')) revealCatalogSelection();
  updateBusChoices();
  updateButtons();
  renderFirstRun();
  renderQuickLoad();
}

// The Sandbox's Goose spends about 9K tokens before the first message, so a small context can't chat.
const SANDBOX_SHORT_CONTEXT = 16384;
function updateContextHint() {
  const typed = $("context").value === "" ? null : $("context").valueAsNumber;
  const tokens = typed ?? Number($("context").placeholder);
  $("context-hint").hidden = !(Number.isFinite(tokens) && tokens > 0 && tokens < SANDBOX_SHORT_CONTEXT);
}

function pickedBuses() {
  return $("buses").value.split(",").map((bus) => bus.trim()).filter(Boolean)
    .map((bus) => /^(?:[0-9]{1,3}|0x[0-9a-f]{1,2})$/i.test(bus) ? String(Number(bus)) : bus);
}

function invalidBusOrder() {
  const raw = $("buses").value.trim();
  if (!raw) return false;
  const order = pickedBuses();
  return raw.split(",").some((id) => !/^(?:[0-9]{1,3}|0x[0-9a-fA-F]{1,2})$/.test(id.trim()) ||
    Number(id) > 255) || new Set(order).size !== order.length;
}

function pciBus(bdf) {
  const match = /^(?:[\da-f]{4}:)?([\da-f]{2}):[\da-f]{2}\.[0-7]$/i.exec(bdf || "");
  return match ? parseInt(match[1], 16) : null;
}

export function gpuLabel(card, bus, bytes) {
  const kind = card.integrated ? "integrated graphics" : "";
  return [card.name || "GPU", kind, bus == null ? "" : `PCI bus ${bus}`,
    bytes ? `${gib(bytes)} ${card.integrated ? "GPU memory" : "VRAM"}` : ""].filter(Boolean).join(" · ");
}

function shortGpu(card, bus, bytes) {
  const name = (card.name || "GPU").replace(/^AMD\s+/i, "").replace(/^Radeon\s+(?:AI\s+PRO\s+)?(?=\S)/i, "")
    .replace(/\(TM\)/g, "").trim() || "GPU";
  return [name, bus == null ? "" : `bus ${bus}`, bytes ? gib(bytes) : ""].filter(Boolean).join(" · ");
}

function updateBusChoices() {
  const host = $("bus-options");
  const adapters = state.status?.adapters || [];
  const needed = gpusOf(selected());
  const picked = pickedBuses();
  const discrete = adapters.filter((card) => !card.integrated);
  const capacity = (discrete.length ? discrete : adapters).length;
  const description = `Profile requests ${countOf(needed, "GPU")}.`;
  const labels = picked.map((bus) => {
    const card = adapters.find((device) => String(device.bus) === bus);
    return card ? shortGpu(card, bus, card.bytes) : `bus ${bus}`;
  });
  $("selected-devices").textContent = (labels.length > 1 ? `${labels.length} selected · buses ${picked.join(", ")}` : labels[0]) ||
    (needed === 1 && discrete.length === 1 ? `Automatic · ${shortGpu(discrete[0], discrete[0].bus, discrete[0].bytes)}`
      : `Automatic (${countOf(needed, "GPU")})`);
  $("selected-devices").title = picked.map((bus) => {
    const card = adapters.find((device) => String(device.bus) === bus);
    return card ? gpuLabel(card, bus, card.bytes) : `PCI bus ${bus}`;
  }).join(" / ");
  const unverified = adapters.length && picked.some((bus) => {
    const matches = adapters.filter((card) => String(card.bus) === bus);
    return matches.length !== 1 || matches[0].integrated;
  });
  $("profile-fit").textContent = picked.length && needed !== picked.length ?
    `${description} Choose ${countOf(needed, "GPU")}, or clear the box to let Brilliance pick.` :
    unverified ? "Windows cannot confirm a unique discrete GPU for each selected PCI bus. Check the selection." :
    capacity && capacity < needed ? `${description} This PC reports fewer eligible adapters than the profile requires.` :
    picked.length ? description :
    `${description} Automatic uses the cards configured in user\\settings.json, or the first discrete GPUs.`;
  $("automatic-buses").disabled = !$("buses").value.trim();
  const fingerprint = JSON.stringify([adapters, picked]);
  if (host.dataset.devices === fingerprint) return;
  host.dataset.devices = fingerprint;
  host.replaceChildren();
  for (const card of adapters) {
    const id = String(card.bus);
    const control = button(host, (picked.includes(id) ? `${picked.indexOf(id) + 1}. ` : "") +
      gpuLabel(card, card.bus, card.bytes) +
      (card.integrated ? " · not used for models" : ""), () => {
      $("buses").value = (picked.includes(id) ? picked.filter((bus) => bus !== id) : [...picked, id]).join(",");
      $("buses").dispatchEvent(new Event("input", { bubbles: true }));
      host.querySelector(`[data-bus="${id}"]`)?.focus();
    });
    control.dataset.bus = id;
    control.disabled = Boolean(card.integrated) && !picked.includes(id);
    control.setAttribute("aria-pressed", String(picked.includes(id)));
  }
}

// Status keeps the launch inputs distinct from capacity the engine actually served.
// A custom API reference stays in this window, never in status, summaries or storage.
let acceptedReference;
let previousSetup;
let attempt;
function activeSettings(status) {
  const active = status?.active;
  if (!active) return null;
  const saved = state.catalog?.load_settings?.[active.profile];
  const settings = active.launch_settings || {
    buses: active.requested_buses?.join(",") ?? saved?.buses ?? "",
    context: saved?.context ?? null,
    parallel: saved?.parallel ?? null,
    drafting: saved?.drafting || "default", engine_port: active.port, api: Boolean(status.client_api)
  };
  return { ...settings, api_auth: settings.custom_key && acceptedReference?.generation === status.generation ?
    acceptedReference.value : "" };
}

function applySettings(settings = {}) {
  $("buses").value = settings.buses || "";
  $("context").value = settings.context ?? "";
  $("parallel").value = settings.parallel ?? "";
  $("engine-port").value = settings.engine_port ?? "";
  $("drafting").value = settings.drafting || "default";
  $("api-mode").checked = Boolean(settings.api);
  $("api-auth").value = settings.api_auth || "";
  $("api-auth-fields").hidden = !settings.api;
  clearAttempt();
  updateSelection();
}

function changedSettings(before, next, defaults) {
  const changes = [];
  const compare = (title, old, value) => {
    if (old !== value) changes.push(`${title} ${old} → ${value}`);
  };
  const tokens = (n, key) => (n || Number(defaults[key]) || "Auto").toLocaleString();
  compare("GPUs", before.buses || "Auto", pickedBuses().join(",") || "Auto");
  for (const [key, title, flag] of [["context", "Context", "max-model-len"], ["parallel", "Parallel", "max-num-seqs"]]) {
    compare(title, tokens(before[key], flag), tokens(next[key], flag));
  }
  compare("Drafting", before.drafting, next.drafting);
  compare("Port", before.engine_port, next.engine_port ?? before.engine_port);
  compare("API", before.api ? "on" : "off", next.api ? "on" : "off");
  if (before.api && next.api && (before.api_auth !== next.api_auth || (before.custom_key && !next.api_auth))) {
    changes.push("API key reference changed");
  }
  return changes;
}

function clearAttempt() {
  if (!attempt) return;
  if (startup.textContent === attempt) showError(startup, "");
  attempt = "";
}

function recordAttempt(title, message, current) {
  $("last-attempt").hidden = false;
  $("last-attempt-info").textContent = `${title} · ${message}`;
  if (current) {
    attempt = message;
    showError(startup, message);
    if (!$("models").hidden) startup.scrollIntoView({ block: "nearest" });
  }
}

function updateButtons() {
  const item = visibleSelection();
  const status = state.status;
  const running = status?.active;
  const manual = localFile.value.trim();
  const target = manual || item?.entries[0].detected;
  // Explicit Auto bypasses a profile override. Compare the resolved identity.
  const requestedPatch = plugin.value === "auto" ? plugins?.choices[0]?.id || "auto" :
    plugin.value || plugins?.selected;
  const isRunning = Boolean(item && running && !state.discover && running.profile === item.profile &&
    target && target === verifiedFile && running.model_path && pathKey(resolvedFile) === pathKey(running.model_path) &&
    !needsPatch() && requestedPatch && running.plugin === requestedPatch);
  const options = launchOptions();
  const stopping = status?.stage === "stopping";
  const before = isRunning && !stopping && activeSettings(status);
  const changes = before ? changedSettings(before, options, item.entries[0].defaults) : [];
  const reload = changes.length > 0;
  const switchable = item && running && status.ready && status.can_stop && (!isRunning || reload);
  $("changes").hidden = !reload;
  const difference = reload ? `Next load · ${changes.join(" · ")}` : "";
  if ($("changes").textContent !== difference) $("changes").textContent = difference;
  $("discard-settings").hidden = !reload || Boolean(before.custom_key && !before.api_auth);
  $("reset-preset").hidden = stopping || reload || !item || state.discover || !(options.buses || options.context ||
    options.parallel || options.engine_port || options.api || options.drafting === "off" || options.plugin);
  const context = options.context || Number(item?.entries[0].defaults["max-model-len"]);
  $("context-summary").textContent = context ? `${context.toLocaleString()} tokens${options.context ? " · custom" : ""}` : "Automatic";
  $("advanced-summary").textContent = [options.parallel && countOf(options.parallel, "parallel request"),
    options.drafting === "off" && "Drafting off", options.engine_port && `Port ${options.engine_port}`,
    options.api && "API on"].filter(Boolean).join(" · ") || "Defaults";
  const local = manual ? manual === verifiedFile : Boolean(item?.entries[0].detected);
  const community = Boolean(item && state.discover);
  const patchBlock = !community && target && target !== verifiedFile ? fileError || "Checking file…" :
    needsPatch() ? "Choose a model patch or Off." : "";
  // A local model whose own files (a Looper adapter, drafter, weight sidecar or chat template) are not on
  // this PC reviews a download of those files alone; with drafting off a drafter is not needed.
  const missing = missingCompanions(item);
  const unavailable = !community && !local && modelSource(item)?.unavailable;
  const review = community || Boolean(item?.downloads.length && !manual && !unavailable && (!local || missing.length));
  const title = !item ? "" : switchable && item.title === running.title && target ?
    target.split(/[\\/]/).at(-1) : displayTitle(item);
  const needed = gpusOf(item);
  const picked = pickedBuses();
  const invalidOrder = invalidBusOrder();
  const orderHint = invalidOrder ? "Use distinct PCI buses from 0 to 255 under GPUs → Enter bus IDs." : "";
  $("buses").setCustomValidity(orderHint);
  const wrongCount = invalidOrder || picked.length > 0 && picked.length !== needed;
  const pipeline = Boolean(item?.pipeline);
  $("start").hidden = !item || review || pipeline;
  $("start").textContent = stopping && isRunning ? "Stopping…" : reload ? "Reload with changes" :
    isRunning ? "Running" : title ? (switchable ? "Switch" : "Load") : "Load model";
  $("start").className = isRunning && !reload ? "secondary" : "primary";
  $("start").title = stopping && isRunning ? `Stopping ${displayTitle(item)}` :
    reload ? `Reload ${title} with changes` : isRunning ? `${displayTitle(item)} is running` :
    title ? `${switchable ? "Switch to" : "Load"} ${title}` : "";
  $("start").disabled = state.busy || estimatePending || !item || !local || !(status?.can_start || switchable) ||
    wrongCount || pipeline || Boolean(patchBlock);
  $("review-download").hidden = !review || pipeline;
  displayPipelineCommand(item, pipeline);
  $("review-download").textContent = community ? "Review download (untested)…" :
    item && local && missing.length ? (missing.every((file) => file.kind === "adapter") ?
      "Review adapter download…" : "Review missing files…") : "Review download…";
  $("review-download").title = community ? `Review download (untested) for ${state.discover.file}` :
    item && local && missing.length ? (missing.every((file) => file.kind === "adapter") ?
      `Review the Looper adapter download for ${item.title}` : `Review the download of ${item.title}’s missing files`) :
    item ? `Review download for ${item.title}` : "";
  $("review-download").disabled = !review || state.busy || estimatePending || !status?.can_start || wrongCount || pipeline ||
    Boolean(patchBlock);
  $("confirm-download").disabled = state.busy || estimatePending || !status?.can_start || !review || !reviewedDownload ||
    Boolean(patchBlock);
  $("cancel-download").disabled = state.busy || !status?.download?.can_cancel;
  $("stop").disabled = !status?.can_stop || state.busy;
  $("stop").hidden = !running || status.observe || (!status.can_stop && status.stage !== "stopping");
  $("stop").textContent = `Stop ${running?.title || "model"}`;
  $("open-chat").hidden = !running?.chat_model;
  $("open-chat").textContent = `Chat with ${running?.title || "the model"}`;
  $("open-chat").disabled = state.busy;
  $("open-chat").className = status?.ready && !switchable ? "primary" : "secondary";
  $("start").setAttribute("aria-describedby", needsPatch() ? "patch-status" : "load-blocked changes");
  $("load-blocked").textContent = pipeline ? "This pipeline profile runs on two GPU pairs. To start it, run this command in PowerShell from the Brilliance folder." :
    needsPatch() ? "" :
    patchBlock ? patchBlock :
    unavailable ? unavailable :
    invalidOrder ? orderHint :
    wrongCount ? `This profile runs on ${countOf(needed, "GPU")}. Choose ${countOf(needed, "GPU")} under GPUs, or use automatic selection.` :
    reload && !switchable ? "These settings take effect after you stop and reload the model." :
    reload && before.custom_key && !before.api_auth && options.api && !options.api_auth ?
      "Reload will use the key reference from user\\settings.json. Re-enter your custom reference to keep it." :
    reload ? "Brilliance checks the changes first, then stops and reloads this model." :
    switchable && local && !review ? `Switching checks ${title} first, then stops ${running.title} before loading it.` :
    switchable && review ? `Stop ${running.title} to download and load this profile.` : "";
  displayMemoryEstimate(item, status);
  $("recover-previous").hidden = !previousSetup || !status?.can_start || Boolean(status?.active);
}

// A pipeline profile (PP2xTP2) starts with tools\serve-pipe.ps1, not from Desktop: its detail is that command,
// with a Copy button, instead of load controls it can't use. The buses are this PC's first two pairs when it has
// four discrete GPUs, else placeholders; the model is the detected file, else a placeholder.
function pipelineCommand(item) {
  const buses = (state.status?.adapters || []).filter((card) => !card.integrated).map((card) => card.bus).sort((a, b) => a - b);
  const [first, last] = buses.length >= 4 ? [buses.slice(0, 2).join(","), buses.slice(2, 4).join(",")] :
    ["<first-pair-buses>", "<last-pair-buses>"];
  const model = item.entries[0].detected || "<model-path>";
  const quote = (value) => /^<.*>$/.test(value) ? value : `'${value.replaceAll("'", "''")}'`;
  return `.\\tools\\serve-pipe.ps1 -Profile ${item.profile.replaceAll("/", "\\")} -First ${first} -Last ${last} -Model ${quote(model)}`;
}
function displayPipelineCommand(item, pipeline) {
  $("pipeline-command").hidden = !pipeline;
  document.querySelector("#launch .load-options").hidden = pipeline;
  if (pipeline) $("pipeline-command-text").textContent = pipelineCommand(item);
}
copyButton($("pipeline-command"), "Copy command", () => $("pipeline-command-text").textContent);

// A single library entry per path, even when several presets use the same weights.
export function libraryFiles() {
  const files = new Map();
  function add(file) {
    const key = pathKey(file.path);
    if (!files.has(key)) files.set(key, file);
  }
  for (const file of state.catalog?.local_models || []) add(file);
  for (const item of state.catalog?.profiles || []) {
    const entry = item.entries[0];
    if (!entry.detected || item.pipeline) continue;
    const choice = { path: entry.detected, name: entry.detected.split(/[\\/]/).at(-1),
      bytes: entry.detected_bytes, profile: item.profile, detected: true };
    const current = files.get(pathKey(entry.detected));
    const preferred = state.catalog.preferred_profiles?.[filename(entry.detected)];
    if (current?.detected && (preferred ? item.profile === preferred :
        item.recommended && !profileByName(current.profile)?.recommended)) {
      files.set(pathKey(entry.detected), choice);
    } else add(choice);
  }
  if (state.browsed) add(state.browsed);
  return [...files.values()];
}

function chooseLocalFile(file, profile) {
  // setProfile resets overrides and restores this preset's load settings. Apply the file last,
  // including when two different rows use the same preset or replace a Discover selection.
  if (state.localChoice !== file.path) collapseEditors();
  setProfile(profile);
  state.discover = null;
  state.localChoice = file.path;
  // Preserve the profile's normal download review for a detected model missing companions.
  localFile.value = (file.detected || selected()?.missing_companions?.length) &&
    pathKey(selected()?.entries[0].detected || "") === pathKey(file.path) ? "" : file.path;
  validateLocalFile();
}

// Only expand one row. Large scan catalogs shouldn't create a copy of every preset for every file.
function localPresetPicker(catalog, row, file, match) {
  state.detailFile = file;
  $("preset-picker").hidden = false;
  $("preset-picker").open = !state.profile;
  const pane = append(catalog, "div", "", "local-preset");
  const label = append(pane, "label", "Choose a preset");
  label.htmlFor = "local-preset";
  append(label, "span", ` for ${file.name}`, "sr-only");
  append(pane, "p", file.path, "hint local-path").id = "local-preset-path";
  const select = append(pane, "select");
  select.id = label.htmlFor;
  select.setAttribute("aria-describedby", "local-preset-path local-preset-hint");
  const native = state.catalog.native_profile;
  if (match) append(select, "option", `Matched · ${displayTitle(match)} · ${match.profile}`).value = match.profile;
  else append(select, "option", "Select a profile…").value = "";
  if (native) append(select, "option", "Native · 1 GPU · No preset").value = native.profile;
  const likely = (item) => filename(item.entries[0].configured || "") === filename(file.name) ||
    file.preset_family && item.preset_family === file.preset_family &&
    (!file.preset_scale || !item.preset_scale || item.preset_scale === file.preset_scale);
  const choices = state.catalog.profiles.filter((item) =>
    item !== match && !item.pipeline && item.profile !== "sandbox" && item.entries.length === 1);
  const suggested = choices.filter(likely);
  const other = choices.filter((item) => !likely(item));
  for (const [title, items] of [["Similar names", suggested], ["Other presets", other]]) {
    if (!items.length) continue;
    const group = append(select, "optgroup");
    group.label = suggested.length ? title : "Available presets";
    for (const item of items.sort((a, b) => Number(b.recommended) - Number(a.recommended) ||
      a.profile.localeCompare(b.profile))) {
      const text = [variantTitle(item), countOf(gpusOf(item), "GPU"), item.profile].join(" · ");
      append(group, "option", text).value = item.profile;
    }
  }
  const available = Boolean(native || match || choices.length);
  const hint = append(pane, "p", !available ? "No single-model presets are available for Desktop." :
    (file.plugin_missing ? "No plugin was found for the family suggested by this filename. " : "") +
    "Compatibility is unverified. Check the model family, size and any required companion files before loading.", "hint");
  hint.id = "local-preset-hint";
  hint.tabIndex = -1;
  select.disabled = !available;
  select.value = state.profile;
  if (select.value) row.dataset.profile = select.value;
  select.addEventListener("change", () => {
    if (!select.value) {
      delete row.dataset.profile;
      setProfile("");
      state.localChoice = file.path;
      updateSelection();
      return;
    }
    row.dataset.profile = select.value;
    chooseLocalFile(file, select.value);
    $("preset-picker").open = false;
    $("preset-picker").querySelector("summary").focus();
  });
}

function renderCatalog() {
  const catalog = $("model-list");
  catalog.replaceChildren();
  const search = $("model-search").value.trim().toLowerCase();
  $("preset-options").replaceChildren();
  $("preset-picker").hidden = true;
  if (state.filter === "local") {
    $("fit-toggle").hidden = true;
    const files = libraryFiles().filter((file) =>
      `${file.path} ${file.profile || ""} ${profileByName(file.profile)?.title || ""}`.toLowerCase().includes(search));
    const names = new Set(), duplicate = new Set();
    for (const file of files) {
      const key = filename(file.name);
      if (names.has(key)) duplicate.add(key);
      names.add(key);
    }
    for (const file of files) {
      const suggested = profileByName(file.profile);
      const match = suggested === state.catalog.native_profile || suggested?.pipeline ? null : suggested;
      const row = button(catalog, "", () => {
        if (!state.localChoice && row.getAttribute("aria-pressed") === "true" && selected() && !fileError) {
          state.localChoice = file.path;
        } else if (state.localChoice !== file.path || fileError) {
          if (match) chooseLocalFile(file, match.profile);
          else {
            setProfile("");
            state.localChoice = file.path;
            clearAttempt();
          }
          renderCatalog();
        }
        showDetail();
        if (!state.profile) $("local-preset")?.focus();
      }, "catalog-row");
      row.dataset.file = file.path;
      if (match) row.dataset.profile = match.profile;
      append(row, "strong", file.name);
      row.title = file.path;
      append(row, "small", [file.bytes == null ? "" : fileSize(file.bytes),
        match ? displayTitle(match) : "Choose a preset"].filter(Boolean).join(" · "));
      if (duplicate.has(filename(file.name))) append(row, "small", file.path, "local-path");
      const choice = state.localChoice || localFile.value.trim() || selected()?.entries[0].detected;
      if (choice && pathKey(choice) === pathKey(file.path)) {
        localPresetPicker($("preset-options"), row, file, match);
      }
    }
    // Before the first catalog arrives, #catalog-status says so; nothing is known about this PC's files yet.
    if (!files.length && state.catalog) append(catalog, "p", search ? "No matching files." :
      "No model files on this PC yet. Open a .rad file, scan folders or choose a recommended model.", "hint");
    updateSelection();
    return;
  }
  const profiles = state.catalog?.profiles || [];
  const showUnfit = $("show-unfit").checked;
  $("fit-toggle").hidden = state.filter !== "recommended";
  let hidden = 0;
  const choices = profiles.filter((item) => {
    if (state.filter === "recommended" && (!item.recommended || item.source === "Custom")) return false;
    if (state.filter === "recommended" && !showUnfit && item.fit?.state === "short" &&
        item.profile !== state.profile && `${item.title} ${item.profile}`.toLowerCase().includes(search)) {
      hidden++;
      return false;
    }
    return `${item.title} ${item.profile}`.toLowerCase().includes(search);
  });
  if (choices.some((item) => item.host_estimated)) {
    append(catalog, "p", state.catalog.memory_reading === "reading" ? "Reading this PC’s memory for the estimates…" :
      "Host memory estimated: machine report unavailable. Pin caps are unknown.", "hint");
  }
  if (state.filter === "recommended") {
    choices.sort((a, b) => (a.download_gib ?? Infinity) - (b.download_gib ?? Infinity));
  }
  const grouped = state.filter === "all";
  const familyOf = (item) => item.family || item.title;
  const sizes = new Map();
  const recommendedCounts = new Map();
  if (grouped) {
    for (const item of choices) {
      const family = familyOf(item);
      sizes.set(family, (sizes.get(family) || 0) + 1);
      if (item.recommended) recommendedCounts.set(family, (recommendedCounts.get(family) || 0) + 1);
    }
    choices.sort((a, b) => familyOf(a).localeCompare(familyOf(b), undefined, { sensitivity: "base" }) ||
      Number(b.recommended) - Number(a.recommended) || a.profile.localeCompare(b.profile));
  }
  let family;
  for (const item of choices) {
    const inGroup = grouped && sizes.get(familyOf(item)) > 1;
    if (inGroup && familyOf(item) !== family) append(catalog, "h3", familyOf(item), "catalog-family");
    family = inGroup ? familyOf(item) : undefined;
    const row = button(catalog, "", () => {
      chooseCatalogProfile(item.profile);
      showDetail();
    }, "catalog-row");
    row.dataset.profile = item.profile;
    row.setAttribute("aria-pressed", String(state.profile === item.profile));
    const head = append(row, "span", "", "catalog-head");
    if (inGroup) row.classList.add("in-family");
    let label = item.title;
    if (inGroup && item.recommended) {
      const detail = item.variant || (recommendedCounts.get(family) > 1 ? displayTitle(item) : "");
      label = detail ? `Recommended · ${detail}` : "Recommended";
    } else if (inGroup && item.variant) label = item.variant;
    append(head, "strong", label);
    if (inGroup) row.title = displayTitle(item);
    if (item.profile === STARTER && item.source === "Built-in") append(head, "span", "Start here: small and quick", "start-here");
    fitBadge(head, item.fit);
    append(row, "small", describe(item));
    if (item.fit?.state === "short" && item.fit.reason) append(row, "small", item.fit.reason, "fit-reason");
    if (item.pipeline) append(row, "small", "Pipeline profile: starts with tools\\serve-pipe.ps1, not from Desktop", "fit-reason");
  }
  if (!choices.length && state.catalog) {
    append(catalog, "p",
      hidden ? "No recommended model fits this PC's detected hardware. Turn on Show models that need more hardware." :
        "No profiles match.", "hint");
  } else if (hidden) {
    append(catalog, "p", `${countOf(hidden, "model")} that ${hidden === 1 ? "needs" : "need"} more hardware ${hidden === 1 ? "is" : "are"} hidden.`, "hint");
  }
  updateSelection();
}

let catalogRequest;
// Until the first catalog arrives the page keeps asking, one request at a time, waiting longer after each failure.
let catalogRetry;
let catalogFailures = 0;
// When status first said the machine reading had finished (performance.now()).
let memoryReadAt = -1;
function showCatalogStatus(message, failed = false) {
  const node = $("catalog-status");
  node.textContent = message;
  node.hidden = !message;
  node.classList.toggle("error", failed);
}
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
    $("show-discover").checked = saved.preferences.discover_hidden !== true;
  } catch (error) {
    showError($("settings-status"), errorText(error));
  }
});
settings.addEventListener("close", () => $("open-settings").focus());
function savingPreference(control) {
  const focused = document.activeElement === control;
  control.disabled = true;
  return () => {
    control.disabled = false;
    // Disabling the control blurs it in WebView2. Respect a later Tab or Close.
    if (focused && document.activeElement === document.body && control.closest("dialog")?.open) {
      control.focus({ preventScroll: true });
    }
  };
}
$("keep-running").addEventListener("change", async ({ currentTarget: box }) => {
  const wanted = box.checked;
  const restore = savingPreference(box);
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
    restore();
  }
});
$("show-discover").addEventListener("change", async ({ currentTarget: box }) => {
  const shown = box.checked;
  const restore = savingPreference(box);
  showError($("settings-status"), "");
  try {
    const saved = await json("/api/preferences/discover", { hidden: !shown });
    box.checked = saved.preferences.discover_hidden !== true;
    document.dispatchEvent(new CustomEvent("brilliance:discover-setting", { detail: { hidden: !box.checked } }));
  } catch (error) {
    box.checked = !shown;
    showError($("settings-status"), errorText(error));
  } finally {
    restore();
  }
});
systemTheme.addEventListener("change", () => { if (theme.value === "system") applyTheme("system"); });
theme.addEventListener("change", async () => {
  const value = theme.value;
  applyTheme(value);
  const restore = savingPreference(theme);
  showError($("settings-status"), "");
  try {
    await json("/api/preferences/theme", { theme: value });
    savedTheme = value;
  } catch (error) {
    applyTheme(savedTheme);
    showError($("settings-status"), errorText(error));
  } finally {
    restore();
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

let welcomeOpener;
function openWelcome(opener = $("open-welcome")) {
  welcomeOpener = opener;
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
  welcomeOpener.focus();
}

$("open-welcome").addEventListener("click", () => openWelcome());
$("open-help").addEventListener("click", () => {
  openWelcome($("open-help"));
  void openGuide("dashboard", "glossary");
});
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
  const restore = savingPreference(welcomeHide);
  try {
    await json("/api/preferences/welcome", { hidden });
  } catch (error) {
    welcomeHide.checked = !hidden;
    $("welcome-error").textContent = error.message;
  } finally {
    restore();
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
    renderMarkdown(body, content, (parent, label, address) => localGuideLink(parent, label, address, key));
    body.querySelectorAll("h1, h2, h3, h4, h5, h6").forEach(brandHeading);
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
    const example = copyButton($("welcome-copy-command"), "Copy PowerShell example", () =>
      `& '${saved.install_path.replaceAll("'", "''")}\\Brilliance Server.cmd' minicpm5-2b-1card`);
    example.className = "secondary";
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
  clearTimeout(catalogRetry);
  if (!state.catalog && !catalogFailures) showCatalogStatus("Loading the model list…");
  const asked = performance.now();
  // A retry allows a slow first start longer than the usual limit.
  catalogRequest = json("/api/catalog", undefined, catalogFailures ? 30_000 : undefined)
    .then(async (catalog) => {
      catalogFailures = 0;
      showCatalogStatus("");
      const first = !state.catalog;
      const choices = [...catalog.profiles].sort((a, b) => (a.download_gib ?? Infinity) - (b.download_gib ?? Infinity));
      const suggested = choices.find((item) => item.profile === STARTER && item.entries[0].detected)
        || choices.find((item) => item.recommended && item.entries[0].detected)
        || choices.find((item) => item.entries[0].detected)
        || choices.find((item) => item.recommended && canDownload(item) && item.download_gib != null);
      const remembered = first ? (await preferences)?.models.selected : null;
      const previousDetection = selected()?.entries[0].detected;
      state.catalog = catalog;
      $("native-file").hidden = !catalog.native_profile;
      const savedProfile = remembered && profileByName(remembered.profile);
      const wanted = first ? savedProfile?.profile || catalog.default_profile || suggested?.profile : state.profile;
      const next = profileByName(wanted);
      if (next && wanted === state.profile && !state.discover && !localFile.value.trim() && previousDetection !== next.entries[0].detected) {
        validateLocalFile();
      } else setProfile(next ? wanted : "");
      if (first && (remembered?.path || selected()?.entries[0].detected || (!savedProfile && libraryFiles().length))) {
        if (!remembered?.path && !selected()?.entries[0].detected && !savedProfile) {
          const file = libraryFiles()[0];
          if (file?.profile) chooseLocalFile(file, file.profile);
          else if (file) { setProfile(""); state.localChoice = file.path; }
        }
        setFilter("local");
      } else if (selected() && selected() !== catalog.native_profile &&
          (selected().source === "Custom" || !selected().recommended) && state.filter === "recommended") {
        setFilter(selected().entries[0].detected ? "local" : "all");
      }
      $("roots").replaceChildren();
      for (const root of new Set([...catalog.roots, ...catalog.drives])) {
        button($("roots"), root, () => void openFolder(root), "secondary");
      }
      renderCatalog();
      updateSelection();
      renderFirstRun();
      renderQuickLoad();
      // The machine reading finished while this catalog was on its way: ask again for its memory figures.
      if (memoryReadAt > asked && catalog.memory_reading !== "read") {
        catalogRetry = setTimeout(() => void loadCatalog(), 0);
      }
      document.dispatchEvent(new CustomEvent("brilliance:catalog", { detail: catalog }));
      if (savedProfile && typeof remembered.path === "string" && remembered.path && !localFile.value) {
        localFile.value = remembered.path;
        state.browsed = { path: remembered.path, name: remembered.path.split(/[\\/]/).at(-1), profile: savedProfile.profile };
        state.localChoice = remembered.path;
        renderCatalog();
        validateLocalFile();
      }
    })
    .catch((error) => {
      showError($("model-info"), errorText(error));
      if (state.catalog) return;
      catalogFailures++;
      showCatalogStatus(error?.name === "TimeoutError" ?
        "The model list is taking longer than usual. On a first start, Windows Security may still be checking the new files. Brilliance keeps trying." :
        `The model list did not load: ${errorText(error).replace(/\.$/, "")}. Brilliance keeps trying.`, true);
      catalogRetry = setTimeout(() => void loadCatalog(), Math.min(15_000, 2_000 * 2 ** (catalogFailures - 1)));
    })
    .finally(() => {
      catalogRequest = undefined;
    });
  return catalogRequest;
}

// Discover's Download: select the row's profile and open the usual download review. A community
// container (no shipped profile names it) replaces that profile's model; the server checks the pairing.
export async function openDiscoverDownload(row) {
  const action = row?.action;
  if (!action?.mode || state.busy) return;
  const route = navigation;
  await loadCatalog();
  if (route !== navigation || $("models").hidden) return;
  const item = state.catalog?.profiles.find((profile) => profile.profile === action.profile);
  showError(startup, "");
  if (!item) {
    showError(startup, "That profile is no longer available. Refresh Discover and try again.");
    return;
  }
  $("model-search").value = "";
  setFilter("all");
  setProfile(item.profile);
  state.localChoice = "";
  localFile.value = "";
  state.discover = action.mode === "community" ?
    { repo: row.id, file: row.file, bytes: row.bytes, parts: row.parts, url: row.url } : null;
  validateLocalFile();
  showDetail();
  if (!state.discover && item.entries[0].detected) {
    startup.textContent = `${item.title} is already on this PC. Load it here.`;
    $("start").focus();
    return;
  }
  if (!state.status?.can_start) {
    showError(startup, "Stop the running model, then review this download.");
    $("review-download").focus();
    return;
  }
  await reviewDownload();
  if (!$("download").open && !$("review-download").hidden) $("review-download").focus();
}

// History stores a served ID. Use the same local variant for display and one-click loading,
// even while the server is busy and a load can't start.
function localVariant(matches) {
  const local = matches.filter((profile) => profile.entries[0].detected && !profile.pipeline);
  return local.find((profile) => profile.profile === state.profile) ||
    local.find((profile) => profile.recommended) || local[0] || null;
}

export function modelTitle(id) {
  if (!id) return "";
  const active = state.status?.active;
  if (active?.model === id && active.title) return active.title;
  const matches = (state.catalog?.profiles || []).filter((profile) => profile.entries[0].id === id);
  const match = localVariant(matches) || matches.find((profile) => profile.entries[0].detected) ||
    matches.find((profile) => profile.recommended) || matches[0];
  return match?.title || id;
}

// The profile that would load a chat's model in one click: on this PC, and nothing else loaded or loading.
// The remembered selection first when it serves that model, then a recommended profile, then any.
export function loadableProfile(id) {
  if (!id || !state.status?.can_start || state.busy) return null;
  return localVariant((state.catalog?.profiles || []).filter((profile) => profile.entries[0].id === id));
}

// History's "Load <title> and continue": the Sandbox's one-click load, then `then` (the chat's resume) once
// the model is ready instead of opening a new chat.
export async function loadAndContinue(id, then) {
  const item = loadableProfile(id);
  if (!item) return findModelProfile(id);
  await startFirstRun(item.profile, true, then);
  if (!state.firstRun && startup.textContent) displayEngineMessage(startup.textContent, true);
  renderQuickLoad();
}

export async function findModelProfile(model) {
  location.hash = "models";
  await loadCatalog();
  const match = selected()?.entries[0].id === model ? selected() : state.catalog?.profiles.find((profile) => profile.entries[0].id === model);
  if (match) {
    $("model-search").value = "";
    setFilter(match.recommended && match.source !== "Custom" ? "recommended" : "all");
    if (state.profile !== match.profile) chooseCatalogProfile(match.profile);
    showDetail();
  } else {
    $("models").classList.remove("show-detail");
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
  // One quiet line above the list: the scope is in Scan folders… and in this line's tooltip.
  const scope = [scanScopes[scan.scope], ...(scan.roots || [])].filter(Boolean).join(" · ");
  $("scan-scope").textContent = scope;
  $("scan-scope").hidden = true;
  $("scan-progress").title = scope ? `Scan scope: ${scope}` : "";
  const folders = countOf(scan.folders, "folder");
  const models = countOf(scan.found, "local model");
  const messages = {
    scanning: `${scan.cancelling ? "Cancelling scan" : `Scanning ${scan.folder || "local folders"}`} · ${folders} · ${models}`,
    complete: `Scan only · Found ${models} in ${folders}.`,
    cancelled: "Scan cancelled · last catalog shown",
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
async function openScanSettings(folder = "") {
  const opener = $("scan-settings-open");
  if (opener.disabled) return;
  const route = navigation;
  opener.disabled = true;
  showError($("scan-error"), "");
  try {
    const saved = (await json("/api/preferences")).preferences.model_scan;
    await loadCatalog();
    if (!scanOpenerShown(route) || scanSettings.open) return;
    const known = (state.catalog?.roots || []).filter((path) => !/^[a-z]:[\\/]$/i.test(path));
    $("scan-known-folders").textContent = known.join(" · ") || "No known model folders were found. Choose a folder to scan.";
    const folders = new Set(saved.folders || []);
    if (folder) folders.add(folder);
    $("scan-folders").value = [...folders].join("\n");
    $("scan-exclusions").value = (saved.exclude || []).join("\n");
    scanScope.value = folder ? "folders" : saved.scope || (saved.folders?.length ? "folders" : "known");
    updateScanScope();
    scanSettings.showModal();
  } catch (error) {
    $("scan-activity").hidden = false;
    showError($("scan-progress"), errorText(error));
  } finally {
    opener.disabled = scanPhase === "scanning";
  }
}
$("scan-settings-open").addEventListener("click", () => void openScanSettings());
$("scan-model-folder").addEventListener("click", () => {
  const path = localFile.value.trim().replaceAll("/", "\\");
  const split = path.lastIndexOf("\\");
  if (split >= 0) void openScanSettings(path.slice(0, split === 2 ? 3 : split));
});
window.addEventListener("hashchange", () => {
  // A dialog already open when the user leaves Local Models (keyboard routes, links) closes with it.
  if (!$("models").hidden) return;
  if ((scanSettings.open || $("download").open) && $("picker").open) $("picker").close();
  if (scanSettings.open) scanSettings.close();
  if ($("download").open) $("download").close();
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
function invalidateFolder() {
  ++folderRequest;
  currentFolder = "";
  $("use-picker-folder").disabled = true;
  showError($("picker-message"), "");
  $("folder-list").replaceChildren();
}

async function openFolder(folder) {
  invalidateFolder();
  $("folder").value = folder;
  if (!folder.trim()) return;
  const request = folderRequest;
  $("picker-message").textContent = "Looking for model files…";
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
  const file = libraryFiles().find((f) => pathKey(f.path) === pathKey(entry.path));
  const matches = state.catalog.profiles.filter((item) => !item.pipeline &&
    filename(item.entries[0].configured || "") === filename(entry.name));
  const matched = profileByName(file?.profile || state.catalog.preferred_profiles?.[filename(entry.name)]);
  const match = (matched && !matched.pipeline && matched !== state.catalog.native_profile ? matched : null) ||
    matches.find((item) => item.recommended) || matches[0];
  const profile = match?.profile || state.catalog.native_profile?.profile;
  if (!profile) return;
  state.browsed = { ...entry, profile: match?.profile };
  $("model-search").value = "";
  chooseLocalFile(file || state.browsed, profile);
  setFilter("local");
  $("picker").close();
  showDetail();
}

function openPicker(folder, pickFolder = null, pickModel = null, title = "Choose a working folder") {
  folderChoice = pickFolder;
  fileChoice = pickModel;
  pickerOpener = document.activeElement;
  $("picker-title").textContent = pickFolder ? title : "Choose a model file";
  $("folder").placeholder = pickFolder ? "Enter a local folder" : "Enter a folder or paste a .rad path";
  $("folder").labels[0].textContent = pickFolder ? "Folder" : "Folder or .rad file";
  $("folder-form").querySelector("button").textContent = pickFolder ? "Open folder" : "Open";
  $("use-picker-folder").hidden = !pickFolder;
  $("picker").showModal();
  void openFolder(folder || state.catalog?.roots[0] || state.catalog?.drives[0] || "");
}

export function chooseWorkingFolder(folder, onChoose) {
  openPicker(folder, onChoose);
}

export function chooseModelFile(onChoose) {
  openPicker($("folder").value, null, onChoose);
}

function setPatchChoices(info) {
  plugins = info;
  fillPatchPicker(plugin, $("patch-picker"), $("patch-status"), info);
  $("patch-picker").open = Boolean(info?.required || info?.selected === "off" && info.off_warning);
  updatePatchStatus();
}

export function fillPatchPicker(plugin, picker, status, info) {
  plugin.replaceChildren();
  plugin.disabled = !info || Boolean(info.fixed);
  plugin.required = Boolean(info?.required);
  plugin.setCustomValidity("");
  picker.hidden = !info;
  status.textContent = "";
  if (!info) return;
  // An empty value inherits the profile. Auto and Off are explicit overrides even
  // when one of them happens to be the profile's current setting.
  if (info.fixed) {
    append(plugin, "option", info.choices[0].label).value = "";
    return;
  }
  const choices = [...(info.choices.length > 1 ? [] : [{ id: "auto", label: "Auto" }]),
    { id: "off", label: "Off" }, ...info.choices];
  const current = choices.find((choice) => choice.id === info.selected)?.label || info.selected;
  append(plugin, "option", info.required ? "Choose a patch…" : `Profile default · ${current}`).value = "";
  for (const { id, label } of choices) append(plugin, "option", label).value = id;
  plugin.value = "";
}

export function needsPatch(pluginChoice = plugin, info = plugins) {
  return pluginChoice.value === "auto" ? info?.choices.length > 1 : info?.required && !pluginChoice.value;
}

function updatePatchStatus() {
  showPatchStatus(plugin, $("patch-status"), plugins, "loading or estimating");
  const choice = plugin.value || plugins?.selected;
  $("patch-summary").textContent = needsPatch() ? "Choice required" :
    plugins?.choices.find((p) => p.id === choice)?.label || (choice === "off" ? "Off" : "Auto");
}

export function showPatchStatus(plugin, status, plugins, action) {
  if (!plugins) return;
  const prompt = needsPatch(plugin, plugins) ? `Choose a specific patch or Off before ${action}.` : "";
  plugin.setCustomValidity(prompt);
  status.textContent = [
    plugin.value && !plugins.required ? `${plugin.options[0].textContent}.` : "",
    plugin.value ? plugin.selectedOptions[0].textContent : plugins.reason || prompt,
    (plugin.value || plugins.selected) === "off" ? plugins.off_warning : "",
  ].filter(Boolean).join(" ");
}

function validateLocalFile(restorePatch = "") {
  clearAttempt();
  clearTimeout(fileTimer);
  const request = ++fileCheck;
  const item = selected();
  const manual = localFile.value.trim();
  const path = !state.discover && item && !item.pipeline && (manual || item.entries[0].detected);
  verifiedFile = resolvedFile = fileError = "";
  verifiedBytes = undefined;
  setPatchChoices(null);
  updateSelection();
  if (!path) return;
  const profile = encodeURIComponent(item.profile);
  const preset = state.localChoice === path && state.catalog.local_models?.some((f) => f.path === path) ?
    `&preset=${profile}` : "";
  fileTimer = setTimeout(async () => {
    try {
      const file = await json(`/api/model-file?path=${encodeURIComponent(path)}&plugins_for=${profile}${preset}`);
      if (request !== fileCheck) return;
      if (!file.plugins && state.catalog.native_profile) throw new Error("Could not check model patches.");
      setPatchChoices(file.plugins);
      if (needsPatch() && !$("models").hidden && (document.activeElement === $("profile-title") ||
          document.activeElement === $("preset-picker").querySelector("summary"))) {
        plugin.focus();
        plugin.scrollIntoView({ block: "nearest" });
      }
      if (restorePatch && restorePatch !== plugins?.selected) {
        plugin.value = restorePatch;
        updatePatchStatus();
        if (!plugin.value) throw new Error("The previous patch is unavailable. Select a compatible file or preset.");
      }
      verifiedFile = path;
      resolvedFile = file.path || path;
      verifiedBytes = file.bytes;
    } catch (error) {
      if (request !== fileCheck) return;
      setPatchChoices(null);
      fileError = errorText(error);
    }
    updateSelection();
  }, 180);
}

let reviewedDownload;
let queuedSwitch;

export function benchmarkSelection() {
  const item = visibleSelection();
  const path = localFile.value.trim() || item?.entries[0].detected;
  if (!item || state.discover || item.pipeline || !path || verifiedFile !== path || needsPatch()) return null;
  const { profile, plugin, buses } = launchOptions();
  return { profile, model_path: path, plugin: plugin || "", buses };
}

function launchOptions() {
  return {
    profile: state.profile, model_path: localFile.value.trim(),
    ...(plugin.value ? { plugin: plugin.value } : {}),
    buses: $("buses").value, context: $("context").value === "" ? null : $("context").valueAsNumber,
    parallel: $("parallel").value === "" ? null : $("parallel").valueAsNumber,
    engine_port: $("engine-port").value === "" ? null : $("engine-port").valueAsNumber,
    drafting: state.discover ? "off" : $("drafting").value,
    api: $("api-mode").checked,
    api_auth: $("api-mode").checked ? $("api-auth").value.trim() : "",
    ...(state.discover ? { discover: { repo: state.discover.repo, file: state.discover.file } } : {}),
  };
}

// The launch options the memory estimate reads. Its cache key and its request both use this.
const estimateInputs = ({ profile, model_path, buses, context, parallel, drafting, plugin }) =>
  ({ profile, model_path, buses, context, parallel, drafting, ...(plugin ? { plugin } : {}) });

const pathKey = (path) => path.replaceAll("/", "\\").toLowerCase();

// Estimates are advisory. Load checks resources again independently.
// A value of the wrong type is unavailable and must never count as zero.
const STALE_AFTER_MS = 600_000;
const OTHERS_GROWTH_BYTES = 268_435_456;
const TIERS = [["vram", "GPU memory"], ["pool", "Pinned RAM pool"], ["ram", "RAM store"], ["drive", "Drive"],
  ["mapped", "Mapped from the model file"]];
const SETTING_NAMES = {
  "--max-num-seqs": "Parallel requests", "--max-model-len": "Context tokens", "--expert-ram-mib": "Expert RAM store",
  "--host-pool-mib": "Pinned RAM pool", "--vram-weights-mib": "GPU weights budget", "--vram-kv-mib": "GPU KV budget",
  "--prefix-cache-mib": "Prefix cache", "--tp": "GPUs", "--process-per-card": "Process per card",
  "--weights-disk-tier": "Drive tier", "--weights-file-relayout": "Model file relayout",
};
// Shown as the planned budget alone, never as a change from a request: no flag sets the two GPU budgets (the
// report's requested copy is a placeholder zero).
const PLANNED_ONLY = new Set(["--vram-weights-mib", "--vram-kv-mib"]);
// Shown with a request only when the companion passed one: it keeps the pinned pool's requested size only when the
// profile or command line set a positive size. A derived default's copy arrives as null and a zero is never a
// request, so either shows the planned size alone.
const EXPLICIT_ONLY = new Set(["--host-pool-mib"]);
const explicitRequest = (value) => Number.isSafeInteger(value) && value > 0;

// Compare the launch or estimate snapshot, never the editable fields for the next load.
function limitSummary(limits, plan = null) {
  const parts = [];
  let reduced = false;
  function add(key, flag, label) {
    const value = limits?.[key];
    const row = plan?.changed.find((item) => item.key === flag && item.effective === value);
    const asked = explicitRequest(row?.requested) ? row.requested : limits?.requested?.[key];
    if (!explicitRequest(value)) {
      if (explicitRequest(asked)) parts.push(`${label} not reported (${asked.toLocaleString()} requested)`);
      return;
    }
    const differs = explicitRequest(asked) && asked !== value;
    if (differs && value < asked) reduced = true;
    const text = key === "max_num_seqs" ? countOf(value, "concurrent slot") :
      `${value.toLocaleString()} context tokens per request`;
    parts.push(text + (differs ? ` (${asked.toLocaleString()} requested)` : ""));
  }
  add("max_model_len", "--max-model-len", "Context");
  add("max_num_seqs", "--max-num-seqs", "Concurrent slots");
  const cap = limits?.max_in_flight;
  if (explicitRequest(cap) && (!explicitRequest(limits.max_num_seqs) || cap < limits.max_num_seqs)) {
    parts.push(`Live cap of ${countOf(cap, "request")} at a time`);
  }
  const detailStart = parts.length;
  const batch = limits?.max_num_batched_tokens;
  if (explicitRequest(batch)) parts.push(`Batch budget of ${batch.toLocaleString()} tokens per step`);
  const ring = limits?.prefill_staging_bytes;
  if (ring === 0) parts.push("No prefill staging ring");
  else if (explicitRequest(ring)) parts.push(`Prefill staging ring of ${(ring / 1048576).toFixed(1)} MiB`);
  return { text: parts.join(" · "), summary: parts.slice(0, detailStart).join(" · "),
    budget: parts.slice(detailStart).join(" · "), reduced };
}

// The plan's RAM need leaves out pins the plan makes (pins_lower_bound true), or the report does not say (unknown).
// Either way it is a minimum: never shown as an exact total or as proof that memory is sufficient.
const PIN_NOTES = {
  true: "Some pinned memory is missing from this estimate. The plan may need more RAM. Current describes the readings. Load checks whether the model fits.",
  unknown: "This estimate may omit some pinned memory. The plan may need more RAM. Current describes the readings. Load checks whether the model fits.",
};
const pinNote = (facts) => facts.pinsLowerBound === false ? "" :
  PIN_NOTES[facts.pinsLowerBound === true ? "true" : "unknown"];
const atLeast = (facts, text) => facts.pinsLowerBound === false ? text : `at least ${text}`;
const CHANGED_BY = {
  "busy-card-fit": "the engine lowered it because other programs use memory on this card",
  "startup-resolution": "the engine set it at startup",
};
const LIMITS = { "host-ram": "available RAM", "pin-cap": "the pinned-memory limit", commit: "the Windows commit limit",
  "job-object": "the job memory limit", vram: "GPU memory" };
const UTC = /^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?Z$/;
const PCI_CARD = /^pci-bus:\d{1,4}$/;
const isRecord = (value) => Boolean(value) && typeof value === "object" && !Array.isArray(value);
const byteCount = (value) => Number.isSafeInteger(value) && value >= 0 ? value : null;
function utcMs(value) {
  const match = typeof value === "string" ? UTC.exec(value) : null;
  if (!match) return null;
  const ms = Date.parse(`${match[1]}.${(match[2] || "").padEnd(3, "0").slice(0, 3)}Z`);
  return Number.isFinite(ms) && new Date(ms).toISOString().slice(0, 19) === match[1] ? ms : null;
}
// Engine text is shown as written and never parsed, and only when it is plain: no markup, paths or controls.
function plainText(value, limit = 240) {
  if (typeof value !== "string") return null;
  const text = value.replace(/[ \t\r\n]+/g, " ").trim();
  return text && text.length <= limit && !/[\u0000-\u001f\u007f<>{}\\`]|[a-z]:\/|(^|[\s(])\/\w/i.test(text) ? text : null;
}
function cardReadings(cards) {
  const readings = new Map();
  if (isRecord(cards)) {
    for (const [id, card] of Object.entries(cards)) {
      if (PCI_CARD.test(id)) readings.set(id, byteCount(isRecord(card) ? card.other_processes : null));
    }
  }
  return readings;
}

// The plan facts the companion normalized (plan_state "ok"), checked again before display.
function planFacts(plan) {
  if (!isRecord(plan) || !isRecord(plan.verdict) || typeof plan.verdict.ok !== "boolean") return null;
  const tiers = (value) => isRecord(value) ? Object.fromEntries(TIERS.map(([tier]) => [tier, byteCount(value[tier])])) : null;
  const setting = (value) => value === null || typeof value === "boolean" || Number.isSafeInteger(value) ? value : undefined;
  return {
    ok: plan.verdict.ok,
    taken: utcMs(plan.snapshot_to), stamped: plan.snapshot_to !== undefined && plan.snapshot_to !== null,
    cards: cardReadings(plan.cards),
    required: byteCount(plan.required_available), available: byteCount(plan.available),
    shortfall: byteCount(plan.shortfall),
    // Exactly true or false; anything else (missing, null, a string) is unknown and never read as an exact need.
    pinsLowerBound: typeof plan.pins_lower_bound === "boolean" ? plan.pins_lower_bound : null,
    limiting: isRecord(plan.limiting) && typeof plan.limiting.resource === "string" ? plan.limiting.resource : null,
    changed: (Array.isArray(plan.changed) ? plan.changed : []).filter((row) => isRecord(row) && typeof row.key === "string")
      .map((row) => ({ key: row.key, requested: setting(row.requested), effective: setting(row.effective),
        by: typeof row.changed_by === "string" ? row.changed_by : null })),
    ranks: (Array.isArray(plan.ranks) ? plan.ranks : []).filter(isRecord).map((rank) => ({
      rank: Number.isSafeInteger(rank.rank) ? rank.rank : null, planned: rank.planned === true,
      units: tiers(rank.units), bytes: tiers(rank.bytes) })),
    unknown: (Array.isArray(plan.unknown) ? plan.unknown : []).filter((field) => typeof field === "string"),
    notice: plainText(plan.fit_notice),
  };
}

// A successful reply's plan details. Anything but a coherent "ok" keeps today's budgets alone.
function estimateDetails(budget) {
  const state = budget.plan_state;
  if (state === "ok") {
    const facts = planFacts(budget.plan);
    return facts?.ok === true ? { facts } : { note: "Plan details could not be read." };
  }
  if (state === "unsupported-major") return { note: "Plan details need a newer Brilliance Desktop." };
  if (state === undefined || state === "legacy") {
    return { note: "This engine reported budgets only, without a capture time or plan details." };
  }
  return { note: "Plan details could not be read." };
}

// The plan facts of an engine refusal (HTTP 400, refused), or null. A refusal never becomes a budget.
function refusalFacts(error, generation) {
  const estimate = error?.estimate;
  if (!isRecord(estimate) || estimate.refused !== true || estimate.plan_state !== "ok" ||
      estimate.generation !== generation) return null;
  const facts = planFacts(estimate.plan);
  return facts?.ok === false ? facts : null;
}

// When one reading of a machine report was taken: { state: "ok", from, to } for two valid UTC times in order,
// else "missing" (no time given), "unknown" (the engine could not time it) or "malformed".
function sampleSpan(value) {
  if (value === undefined || value === null) return { state: "missing" };
  if (value === "unknown") return { state: "unknown" };
  if (!isRecord(value)) return { state: "malformed" };
  const from = utcMs(value.from);
  const to = utcMs(value.to);
  return from === null || to === null || from > to ? { state: "malformed" } : { state: "ok", from, to };
}

// A host-only memory reading (/api/model-memory-snapshot): its time, Available RAM and each card's other programs,
// with when each of those two readings was actually taken.
function liveSample(snapshot) {
  if (!isRecord(snapshot)) return null;
  const samples = isRecord(snapshot.samples) ? snapshot.samples : {};
  return { taken: utcMs(snapshot.captured_utc), available: byteCount(snapshot.available), cards: cardReadings(snapshot.cards),
    spans: { ram: sampleSpan(samples.machine), others: sampleSpan(samples.other_processes) } };
}

// Whether one reading may be compared with a plan measured at `taken`: "newer" only when it began after the plan's
// own reading ended and is not timed later than this PC's clock.
function spanState(span, taken, now) {
  if (span.state !== "ok") return span.state;
  if (span.to > now) return "future";
  if (span.to <= taken) return "older";
  if (span.from <= taken) return "overlapping";
  return "newer";
}
const SPAN_NOTES = {
  missing: "does not say when it was taken",
  unknown: "was taken at a time the engine could not read",
  malformed: "has a time that could not be read",
  future: "is timed later than this PC’s clock",
  older: "was taken before this estimate",
  overlapping: "began before this estimate was measured",
};

// fresh, stale or unknown, with plain reasons and notes. Only a valid reading taken after the plan's own
// snapshot is compared, and each card only with the same PCI bus. Available RAM and other programs' GPU memory
// are each compared only when their own reading began after the plan's reading ended.
function estimateFreshness(facts, sample, now) {
  const reasons = [];
  const notes = [];
  if (facts.taken === null) {
    notes.push(facts.stamped ? "This estimate’s capture time could not be read." : "This estimate has no capture time.");
    return { state: "unknown", reasons, notes, age: null };
  }
  const age = now - facts.taken;
  if (age < 0) {
    notes.push("This estimate’s capture time is later than this PC’s clock.");
    return { state: "unknown", reasons, notes, age: null };
  }
  if (age >= STALE_AFTER_MS) reasons.push("Measured 10 minutes ago or more.");
  if (sample) {
    if (sample.taken === null) {
      notes.push("The latest memory reading has no valid time, so it was not compared.");
    } else if (sample.taken > now) {
      notes.push("The latest memory reading is timed later than this PC’s clock, so it was not compared.");
    } else if (sample.taken <= facts.taken) {
      notes.push("The latest memory reading is not newer than this estimate, so it was not compared.");
    } else {
      const ram = spanState(sample.spans.ram, facts.taken, now);
      const others = spanState(sample.spans.others, facts.taken, now);
      if (ram !== "newer" && ram === others) {
        notes.push(`The latest memory reading ${SPAN_NOTES[ram]}, so it was not compared.`);
      } else {
        if (ram !== "newer") notes.push(`The latest RAM reading ${SPAN_NOTES[ram]}, so it was not compared.`);
        if (others !== "newer") {
          notes.push(`The latest reading of other programs’ GPU memory ${SPAN_NOTES[others]}, so it was not compared.`);
        }
      }
      if (ram === "newer") {
        if (facts.required === null || sample.available === null) {
          notes.push("Available RAM now: not known.");
        } else if (sample.available < facts.required) {
          const short = facts.required - sample.available;
          const amount = short === 1 ? "1 byte" : fileSize(short);
          const need = fileSize(facts.required);
          reasons.push(facts.pinsLowerBound === false
            ? `Available RAM is ${amount} short of the ${need} this plan needs.`
            : `This plan needs at least ${need} of available RAM. It is short by at least ${amount}.`);
        }
      }
      for (const [id, before] of others === "newer" ? facts.cards : []) {
        const after = sample.cards.get(id);
        const bus = id.slice("pci-bus:".length);
        if (before === null || after === undefined || after === null) {
          notes.push(`Other programs’ GPU memory on PCI bus ${bus} now: not known.`);
        } else if (after - before >= OTHERS_GROWTH_BYTES) {
          reasons.push(`Other programs now use ${fileSize(after - before)} more GPU memory on PCI bus ${bus}.`);
        }
      }
    }
  }
  // Age alone cannot confirm a current fit. A known shortfall still counts when other facts are missing.
  const complete = sample && !notes.length && facts.cards.size > 0;
  return { state: reasons.length ? "stale" : complete ? "fresh" : "unknown", reasons, notes, age };
}

function ageText(ms) {
  const seconds = Math.floor(ms / 1000);
  if (seconds < 60) return `${seconds} s ago`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes} min ago`;
  return `${countOf(Math.floor(minutes / 60), "hour")}${minutes % 60 ? ` ${minutes % 60} min` : ""} ago`;
}
function settingText(key, value) {
  if (value === undefined) return "unreadable";
  if (value === null) return "not reported";
  if (typeof value === "boolean") return value ? "on" : "off";
  return key.endsWith("-mib") ? fileSize(value * 1024 ** 2) : value.toLocaleString();
}
function unknownText(fields) {
  const names = new Set();
  let other = 0;
  for (const field of fields) {
    const name = /vram_free$/.test(field) ? "free GPU memory" : /other_processes$/.test(field) ? "other programs’ GPU memory" :
      /available$/.test(field) ? "available RAM" : /_utc$/.test(field) ? "capture time" :
      /(^|\.)checkpoint_pins$/.test(field) ? "pinned memory for checkpoints" : "";
    if (name) names.add(name);
    else other++;
  }
  const parts = [...names, ...(other ? [countOf(other, "other figure")] : [])];
  return parts.length ? `Not reported for this plan: ${parts.join(", ")}.` : "";
}
function definition(list, label, value) {
  append(list, "dt", label);
  append(list, "dd", value);
}
const sizeOrUnknown = (bytes) => bytes === null ? "not reported" : fileSize(bytes);

// Draws the plan details once per reply and memory reading. A status tick only refreshes the age line.
function paintEstimatePlan(reply) {
  const facts = reply?.facts || reply?.refusal || null;
  const live = reply?.facts ? estimateLive : null;
  if (estimatePainted?.reply !== reply || estimatePainted?.live !== live) {
    estimatePainted = reply ? { reply, live, line: "" } : null;
    $("estimate-note").textContent = reply?.budget ? reply.note || "" : "";
    const changes = $("estimate-changes");
    changes.replaceChildren();
    for (const row of reply?.facts?.changed || []) {
      const name = SETTING_NAMES[row.key] || (/^--[a-z0-9-]{1,48}$/.test(row.key) ? row.key : "Another setting");
      const from = PLANNED_ONLY.has(row.key) || EXPLICIT_ONLY.has(row.key) && !explicitRequest(row.requested) ? "" :
        `${settingText(row.key, row.requested)} requested, `;
      append(changes, "li", `${name}: ${from}${settingText(row.key, row.effective)} planned` +
        ` (${CHANGED_BY[row.by] || "reason not reported"}).`);
    }
    if (reply?.facts?.notice) append(changes, "li", `Engine: ${reply.facts.notice}`);
    const tiers = $("estimate-tiers");
    tiers.replaceChildren();
    for (const rank of reply?.facts?.ranks || []) {
      const prefix = reply.facts.ranks.length > 1 && rank.rank !== null ? `Rank ${rank.rank} · ` : "";
      if (!rank.planned) {
        definition(tiers, `${prefix}Experts`, "Not planned");
        continue;
      }
      for (const [tier, label] of TIERS) {
        const units = rank.units?.[tier] ?? null;
        definition(tiers, prefix + label, `${units === null ? "count not reported" :
          `${units.toLocaleString()} expert${units === 1 ? "" : "s"}`} · ` +
          sizeOrUnknown(rank.bytes?.[tier] ?? null));
      }
    }
    $("estimate-tiers-title").hidden = !tiers.childElementCount;
    $("estimate-unknown").textContent = facts ? unknownText(facts.unknown) : "";
    const refusal = reply?.refusal;
    $("estimate-refusal").hidden = !refusal;
    const shortfall = $("estimate-shortfall");
    shortfall.replaceChildren();
    if (refusal) {
      $("estimate-limit").textContent = `Limited by ${LIMITS[refusal.limiting] || "a memory limit the engine did not name"}.` +
        (refusal.ranks.some((rank) => rank.planned) ? "" : " The engine stopped before placing experts.");
      // A minimum need gives a minimum shortfall; the available figure is a reading and stays exact.
      const minimum = (bytes) => bytes === null ? sizeOrUnknown(bytes) : atLeast(refusal, fileSize(bytes));
      definition(shortfall, "Needs available", minimum(refusal.required));
      definition(shortfall, "Available", sizeOrUnknown(refusal.available));
      definition(shortfall, "Short by", minimum(refusal.shortfall));
    }
  }
  $("estimate-freshness").hidden = !facts;
  $("estimate-refresh").hidden = !reply?.facts;
  $("estimate-refresh").disabled = Boolean(live?.pending);
  $("estimate-refresh").textContent = live?.pending ? "Checking memory…" : "Check memory now";
  if (!facts) return;
  const now = Date.now();
  const sample = live?.sample || null;
  const fresh = estimateFreshness(facts, sample, now);
  if (live?.note && fresh.state === "fresh") fresh.state = "unknown";
  const checked = sample?.taken != null && sample.taken <= now && (facts.taken === null || sample.taken > facts.taken) ? ` · memory checked ${ageText(now - sample.taken)}` : "";
  const age = fresh.age === null ? "Capture time unknown" : `Measured ${ageText(fresh.age)}`;
  // The pin note is fixed text about the plan, not about the readings, so it never changes the freshness state.
  const notes = [...fresh.notes, ...(live?.note ? [live.note] : []), ...(pinNote(facts) ? [pinNote(facts)] : [])];
  if (fresh.state === "stale") notes.unshift("Estimate again for current figures. Load is not blocked: it checks memory when it starts.");
  const line = JSON.stringify([fresh.state, age + checked, fresh.reasons, notes]);
  if (estimatePainted.line === line) return;
  estimatePainted.line = line;
  const badge = $("estimate-state");
  badge.textContent = { fresh: "Current", stale: "Stale", unknown: "Freshness unknown" }[fresh.state];
  // Freshness is not fit: "Current" takes a neutral style, never the "Fits this PC" one.
  badge.className = `fit-badge ${{ fresh: "current", stale: "short", unknown: "unknown" }[fresh.state]}`;
  badge.dataset.state = fresh.state;
  $("estimate-age").textContent = age + checked;
  $("estimate-reasons").replaceChildren(...fresh.reasons.map((reason) => {
    const item = document.createElement("li");
    item.textContent = reason;
    return item;
  }));
  $("estimate-live").textContent = notes.join(" ");
}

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
    // A memory reading still on its way belongs to the old estimate: it is dropped when it arrives.
    estimateLive = null;
    estimateLiveSerial++;
    $("estimate-figures").open = false;
    $("estimate-components").replaceChildren();
  }
  let blocked = "";
  let needsGpu = false;
  $("scan-model-folder").hidden = true;
  if (state.discover) {
    blocked = "Estimates use local files. Download the Discover model first.";
  } else if (!options.model_path && !entry?.detected && modelSource(item)?.unavailable) {
    blocked = "Detect a local copy of this model to estimate GPU memory.";
  } else if (item?.source !== "Built-in" || gpusOf(item) !== 1) {
    blocked = "Estimates require a built-in one-GPU profile.";
  } else if (!options.model_path && !entry?.detected) {
    blocked = item === state.catalog.native_profile ? "Choose a local .rad file to estimate GPU memory." :
      "After you download this model, Brilliance can plan its exact GPU memory use.";
  } else if ((options.model_path || entry.detected) !== verifiedFile) {
    blocked = fileError || "Checking file…";
  } else if (needsPatch()) {
    blocked = "Choose a model patch or Off.";
  } else if (options.model_path && pathKey(options.model_path) !== pathKey(entry.detected || "") &&
      !state.catalog.local_models?.some((file) => pathKey(file.path) === pathKey(options.model_path))) {
    blocked = "Use the detected file or choose a scanned model in My models to estimate.";
    $("scan-model-folder").hidden = false;
    $("scan-model-folder").disabled = scanPhase === "scanning";
  } else if (status?.active) {
    blocked = "Stop the running model to estimate GPU memory.";
  } else if (invalidBusOrder() || buses.length !== 1 || matching.length !== 1 || matching[0].integrated) {
    needsGpu = true;
    blocked = "Select one discrete PCI bus under GPUs.";
  } else if (status?.estimating || estimatePending) {
    blocked = "Estimating GPU memory…";
  }
  $("estimate-memory").disabled = panel.hidden || Boolean(blocked) || state.busy || !status?.can_start;
  $("estimate-memory").textContent = estimateReply ? "Estimate again" : "Estimate GPU memory";
  const budget = !blocked && estimateReply?.budget;
  const refusal = !blocked && estimateReply?.refusal;
  showError($("estimate-status"), estimateReply?.error || "");
  const summary = limitSummary(budget, estimateReply?.facts);
  $("estimate-status").classList.toggle("reduced-limits", summary.reduced);
  if (!estimateReply?.error) {
    $("estimate-status").textContent = budget
      ? `PCI bus ${buses[0]} · ${summary.reduced ? "Reduced plan" : "Planned"} · ${summary.text}`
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
  paintEstimatePlan(budget || refusal ? estimateReply : null);
  $("memory-summary").textContent = summary.reduced ? "Reduced plan" : refusal ? "Estimate refused" : estimateReply?.error ? "Check failed" :
    budget ? $("estimate-state").textContent || "Estimated" :
    !blocked ? "Estimate available" : needsGpu ? "Select a GPU to estimate" :
    !$("scan-model-folder").hidden ? "Scan to estimate" : "Estimate unavailable";
}

// One host-only memory reading for the shown estimate: when it arrives and on Check memory now, never on a
// status tick. It never holds Load. A reply that comes after the estimate changed, after a newer check began
// or for another generation is dropped.
async function checkLiveMemory() {
  const reply = estimateReply;
  if (!reply?.facts || estimateLive?.pending) return;
  const serial = ++estimateLiveSerial;
  const generation = reply.budget.generation;
  estimateLive = { sample: null, note: "", ...estimateLive, pending: true };
  updateButtons();
  let data;
  let failed = false;
  try {
    data = await json("/api/model-memory-snapshot", { generation }, 15_000);
  } catch {
    failed = true;
  }
  if (serial !== estimateLiveSerial || reply !== estimateReply || !estimateLive) return;
  const previous = estimateLive;
  if (failed) {
    estimateLive = { sample: previous.sample, note: "Couldn’t read memory use now. Try again.", pending: false };
  } else if (!isRecord(data) || data.generation !== generation) {
    estimateLive = { sample: previous.sample, note: previous.note, pending: false };
  } else if (data.snapshot === null) {
    estimateLive = { sample: null, note: "A memory reading is not available on this PC now.", pending: false };
  } else {
    const sample = liveSample(data.snapshot);
    estimateLive = { sample, note: sample ? "" : "The memory reading could not be read.", pending: false };
  }
  updateButtons();
}

async function estimateMemory() {
  if ($("estimate-memory").disabled || !$("launch").reportValidity()) return;
  const revision = estimateRevision;
  const generation = state.status.generation;
  const inputs = estimateInputs(launchOptions());
  estimatePending = true;
  estimateReply = null;
  estimateLive = null;
  estimateLiveSerial++;
  $("estimate-components").replaceChildren();
  updateButtons();
  let reply;
  try {
    const budget = await json("/api/model-memory-estimate", { ...inputs, generation }, 300_000);
    if (budget.generation === generation) reply = { budget, ...estimateDetails(budget) };
  } catch (error) {
    reply = { error: errorText(error), refusal: refusalFacts(error, generation) };
  } finally {
    if (pendingRefresh) await pendingRefresh;
    await refresh();
    if (revision === estimateRevision) estimateReply = reply;
    estimatePending = false;
    updateButtons();
  }
  if (reply?.facts && reply === estimateReply) void checkLiveMemory();
}

async function reviewDownload(folder = null) {
  const item = visibleSelection();
  const route = navigation;
  if (state.busy || !state.status?.can_start || !item?.downloads.length ||
      !$("launch").reportValidity()) return;
  const options = launchOptions();
  const current = () => route === navigation && !$("models").hidden && visibleSelection() &&
    JSON.stringify(options) === JSON.stringify(launchOptions()) &&
    (folder === null || ($("download").open && $("download-destination").value.trim() === folder));
  state.busy = true;
  updateButtons();
  try {
    const review = await json("/api/download-review",
      folder === null ? options : { ...options, download_dir: folder }, 22_000);
    if (!current()) return;
    $("download-files").replaceChildren();
    for (const source of review.files) {
      const row = append($("download-files"), "li", "");
      link(row, source.file || `${source.kind} files`, source.url);
      append(row, "span", ` · ${source.repo} @ ${source.revision} · ${source.bytes == null ? "Size unavailable" : fileSize(source.bytes)}`);
    }
    const community = review.community;
    $("download-community").hidden = !community;
    showNote($("download-note"), community ? null : item.note);
    $("download-title").textContent = community ? "Review download: community container" : `Review download for ${item.title}`;
    $("confirm-download").textContent = community ? `Download (untested) and load with ${item.title}` :
      review.files.length ? `Download and load ${item.title}` : `Load ${item.title} without downloading`;
    if (community) {
      const bytes = review.unknown_sources ? community.bytes : review.known_bytes;
      $("download-community-profile").textContent =
        `${community.repo} · ${community.file} loads with the shipped profile ${community.title} (${community.profile}), with drafting off.`;
      $("download-community-size").textContent = `Download size: ${bytes == null ? "unknown" : fileSize(bytes)}` +
        (community.parts ? `, in ${community.parts} parts joined after download` : "") + ".";
      $("download-community-risk").textContent = "The load may fail. If it does, or you don't keep the model, you can delete " +
        `the file afterwards from ${review.destination}\\${community.repo.replaceAll("/", "\\")}.`;
    }
    $("download-destination").value = review.destination;
    $("download-package").hidden = !review.inside_package;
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
    $("download-time").hidden = !review.download_time;
    $("download-time").textContent = review.download_time ? `Download time: ${review.download_time}.` : "";
    const fit = community ? null : item.fit;
    $("download-fit").hidden = !fit;
    if (fit) {
      $("download-fit").textContent = `${fitText[fit.state] || fitText.unknown}${fit.reason ? `: ${fit.reason}` : "."} ` +
        "This is a hint from the GPUs and memory this PC reports, not a promise.";
      $("download-fit").classList.toggle("error", fit.state === "short");
    }
    reviewedDownload = { ...options, download_dir: review.destination, confirmation: review.confirmation };
    if (!$("download").open) $("download").showModal();
  } catch (error) {
    if (current()) showError($("download").open ? $("download-space") : startup, errorText(error));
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
  const signature = JSON.stringify(launchOptions());
  const revision = fileCheck;
  const unchanged = () => revision === fileCheck && signature === JSON.stringify(launchOptions()) &&
    state.status?.generation === status.generation && visibleSelection()?.profile === item.profile;
  let switching = false;
  state.busy = true;
  updateButtons();
  showError(startup, "");
  try {
    if (status.can_start) {
      await json("/api/launch", options);
      rememberLoadSettings(options);
      acceptedReference = { generation: status.generation + 1, value: options.api_auth };
      // Statuses from before this launch (a poll already in flight) don't count for the first run.
      if (state.firstRun?.profile === item.profile) Object.assign(state.firstRun, { armed: true, after: status.generation });
      if (download) $("download").close();
      if (download && state.discover) {
        state.discover = null;
        validateLocalFile();
      }
    } else {
      await json("/api/switch-check", { ...options, expected_generation: status.generation }, 30_000);
      // A late validation of a previous draft must never authorize stopping the live model.
      if (!unchanged()) return;
      const previous = { ...activeSettings(status), profile: status.active.profile,
        model_path: status.active.model_path, plugin: status.active.plugin };
      const stopped = await json("/api/stop", { expected_generation: status.generation });
      previousSetup = previous.model_path && previous.plugin ? previous : null;
      switching = true;
      queuedSwitch = { options, generation: stopped.generation, title: item.title };
      runningNotice(`Switching to ${item.title} after the current model stops.`);
    }
    await refresh(true);
  } catch (error) {
    if ($("download").open) $("download").close();
    const message = status.active && !status.can_start ?
      `Couldn’t switch to ${item.title}. ${errorText(error)}${state.status?.ready && state.status.generation === status.generation ?
        ` ${status.active.title} is still running.` : ""}` : errorText(error);
    recordAttempt(item.title, message, unchanged());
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
  const canSwitch = status.generation === pending.generation && status.stage === "idle" && status.can_start;
  try {
    if (!canSwitch) {
      throw new Error(`The server state changed. Check ${$("running-title").textContent} before switching to ${pending.title}.`);
    }
    await json("/api/launch", { ...pending.options, expected_generation: pending.generation });
    rememberLoadSettings(pending.options);
    acceptedReference = { generation: pending.generation + 1, value: pending.options.api_auth };
    runningNotice("");
    await refresh(true);
  } catch (error) {
    const message = canSwitch ?
      `${pending.title} could not start. No model is running. ${errorText(error)}` : errorText(error);
    runningNotice(message, true);
    recordAttempt(pending.title, message, false);
    await refresh(true);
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
    "The server did not report any GPU readings." : "GPU readings appear when a model is running.";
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
    details.push(`${fileSize(download.bytes)} / ${fileSize(download.total)}`);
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
}

function runningNotice(message, error = false) {
  const output = $("running-message");
  output.hidden = !message;
  output.textContent = message;
  output.classList.toggle("error", error);
  if (message) $("running-model").hidden = false;
}

function displayRunningServer(status, phase) {
  const active = status?.active;
  const title = active?.title;
  $("running-title").textContent = status?.ready ? "Running now" : "Model status";
  // The model's name and state; the served model ID and profile are the line's tooltip.
  const managed = status?.ready && !status.observe;
  const file = active?.model_path?.split(/[\\/]/).at(-1) || (managed ? "File unknown" : "");
  const patch = active?.plugin ? `Patch ${active.plugin}` : managed ? "Patch unknown" : "";
  $("running-identity").textContent = active ? [title || "Model server", phase, file,
    status.client_api ? `Port ${active.port}` : "", patch].filter(Boolean).join(" · ") : phase;
  $("running-identity").title = active ? [active.model && `Model ID ${active.model}`,
    active.profile && `Profile ${active.profile}`, active.model_path].filter(Boolean).join(" · ") : "";
  const limits = limitSummary(status?.stage === "ready" && status.ready ? active?.limits : null);
  const served = limits.summary ? `${limits.reduced ? "Serving less than requested" : "Serving"} · ${limits.summary}` : "";
  $("running-budget").textContent = limits.budget;
  for (const [id, text] of [["running-limits", served],
    ["chat-limits", limits.reduced ? `${title || "Local model"} · ${served}` : ""]]) {
    const node = $(id);
    if (node.textContent !== text) node.textContent = text;
    node.hidden = !text;
    node.classList.toggle("reduced-limits", limits.reduced);
  }
  const placement = (active?.devices || []).map((card) => {
    const held = active.model_vram[String(card.card)];
    return gpuLabel(card, pciBus(card.bdf), card.vram_bytes) +
      (held == null ? "" : ` · ${gib(held)} held by model`);
  });
  // Show the launch request alongside partial telemetry, without inventing per-rank readings.
  if (active?.requested_buses?.length > placement.length) {
    placement.push(`Requested PCI ${active.requested_buses.length === 1 ? "bus" : "buses"} ${active.requested_buses.join(", ")}`);
  }
  $("running-placement").textContent = placement.join(" / ");
  $("running-placement").hidden = !$("running-placement").textContent;
  $("held-term").hidden = !placement.some((line) => line.includes("held by model"));
  $("running-placement").parentElement.hidden = !placement.length;
  const monitor = active?.monitor || "";
  $("open-monitor").hidden = !monitor;
  $("monitor-access").hidden = !monitor && !placement.length && !limits.budget;
  $("monitor-address").textContent = monitor;
  $("copy-monitor-key").hidden = active?.monitor_key !== "temporary" || !monitor;
  $("monitor-instructions").textContent = active?.monitor_key === "temporary" ?
    "Copy this server’s temporary API key and paste it into the Fleet prompt in your browser." :
    active?.monitor_key === "configured" ? "Enter your configured API key in the Fleet prompt in your browser." :
      "Opens the server dashboard (Fleet) on this computer.";
  $("monitor-instructions").hidden = !monitor;
  if ($("monitor-access").hidden) $("monitor-access").open = false;
}

function displayConnection(phase) {
  if ($("connection").textContent !== phase) $("connection").textContent = phase;
}

let refreshedDownload;
function displayStatus(status) {
  const previous = state.status;
  state.status = status;
  displayDownload(status.download);
  const phases = { idle: "No model loaded", launching: "Launching", downloading: "Downloading",
    starting: "Loading model", loading: "Loading model", observing: "Connecting", ready: "Ready",
    stopping: "Stopping", failed: "Load failed", unauthorized: "API key required",
    unavailable: "Server unavailable", not_ready: "Model unavailable" };
  const failed = ["failed", "unauthorized", "unavailable"].includes(status.stage);
  displayConnection(phases[status.stage] || "Unavailable");
  if (previous?.generation !== status.generation) {
    clearAttempt();
    if (!queuedSwitch) runningNotice("");
  }
  if (status.ready && !queuedSwitch) previousSetup = null;
  displayRunningServer(status, phases[status.stage] || "Unavailable");
  // With nothing loaded, loading or downloading, the rail already says "No model loaded": no empty band.
  $("running-model").hidden = location.hash !== "#running-model" && !status.active && !status.download && !status.observe && status.stage === "idle" &&
    $("running-message").hidden;
  $("engine-port").placeholder = status.engine_port || "Launcher default";
  $("connection-dot").classList.toggle("ready", status.ready);
  $("connection-dot").classList.toggle("working", ["launching", "downloading", "starting", "loading", "stopping"].includes(status.stage));
  const shown = statusMessage(status);
  if (!previous || shown !== statusMessage(previous) || status.stage !== previous.stage) {
    if (status.stage === "failed" && shown) {
      const name = status.profile || status.active?.profile;
      // The engine can exit before the catalog arrives, or after the user has edited
      // another file. Keep process failures on the server, independent of the draft.
      const title = profileByName(name)?.title || name || "Model";
      recordAttempt(title, shown, false);
      runningNotice(name ? `${title} · ${shown}` : shown, true);
      showError(startup, "");
    } else {
      showError(startup, shown);
      startup.classList.toggle("error", failed);
    }
    displayEngineMessage(shown, failed);
  }
  displayLoad(status);
  finishFirstRun(status);
  renderFirstRun();
  renderQuickLoad();
  $("client-api").hidden = !status.client_api;
  $("client-base-url").textContent = status.client_api?.base_url || "";
  $("client-model-id").textContent = status.client_api?.model || "";
  $("connected-version").hidden = !status.engine_version;
  $("connected-version").textContent = status.engine_version ? `Connected engine ${status.engine_version}` : "";
  displayObservedResources(status);
  updateBusChoices();
  $("log-section").hidden = !(status.has_log ?? status.log);
  const logText = status.log || (status.has_log && $("log-section").open ? "Loading startup log…" : "");
  if ($("log").textContent !== logText) $("log").textContent = logText;
  // A machine reading that started, finished or failed changes the catalog's memory figures: ask for them again.
  const reading = status.memory_reading;
  if (reading === "read" && previous?.memory_reading !== "read") memoryReadAt = performance.now();
  if (reading && reading !== previous?.memory_reading && state.catalog &&
      (catalogRequest || reading !== state.catalog.memory_reading)) {
    if (catalogRequest) void catalogRequest.then(loadCatalog);
    else void loadCatalog();
  }
  // Completion persists through intermediate stages and even downloads shorter than a poll.
  if (status.completed_download != null && status.completed_download !== refreshedDownload) {
    refreshedDownload = status.completed_download;
    if (catalogRequest) void catalogRequest.then(loadCatalog);
    else void loadCatalog();
  }
  if (!queuedSwitch && previous?.can_stop && !status.can_stop && status.stage === "idle") {
    $("api-mode").checked = false;
    $("api-auth").value = "";
    $("api-auth-fields").hidden = true;
  }
  updateButtons();
  document.dispatchEvent(new CustomEvent("brilliance:status", { detail: status }));
  void completeSwitch(status);
}

// A failed load names its cause in plain words when the log shows a known one (load_failures.py). A stop
// that outlasted stop-server.ps1's wait says how long it has taken: the app waits, and sends no second stop.
function statusMessage(status) {
  const cause = status.stage === "failed" ? status.cause : null;
  if (status.stage === "stopping" && status.stop_waiting && status.stop_elapsed != null) {
    return `Still stopping · ${elapsed(status.stop_elapsed)} so far. ${status.message}`;
  }
  return cause ? `Loading failed. ${cause.summary} ${cause.next} The startup log below has the details.` :
    status.message;
}

const loadPhases = { preparing: "Preparing the model", reading: "Reading the model file", starting: "Starting the model" };
function elapsed(seconds) {
  return seconds < 60 ? `${seconds} s` : `${Math.floor(seconds / 60)} min ${seconds % 60} s`;
}
function displayLoad(status) {
  const loading = ["launching", "starting", "loading"].includes(status.stage);
  $("load-progress").hidden = !loading;
  if (!loading) return;
  const progress = status.load_progress;
  $("load-stage").textContent = loadPhases[progress?.phase] || "Starting the model";
  const meter = $("load-meter");
  if (progress?.total_bytes) {
    meter.max = progress.total_bytes;
    meter.value = progress.read_bytes;
  } else {
    meter.removeAttribute("value");
  }
  const parts = [];
  if (status.load_elapsed != null) parts.push(`${elapsed(status.load_elapsed)} so far`);
  if (progress?.total_bytes) {
    parts.push(`${gib(progress.read_bytes)} of ${gib(progress.total_bytes)} read`);
    parts.push(`Copying ${gib(progress.total_bytes)} from disk into GPU memory. Large models take a few minutes.`);
  } else if (status.first_start_note) {
    // The launcher's own words, on the first start of this unpacked copy once the engine log has been
    // silent for the launcher's threshold (serve.ps1 decides; dashboard.py first_start_state).
    parts.push(status.first_start_note);
  }
  $("load-detail").textContent = parts.join(" · ");
}

// First run: on a PC with no model yet, the Sandbox suggests one to start with, by the largest card:
// 32 GB cards get README's recommended one-card Qwen4-35B, 16 GB RDNA4 cards (RX 9060 XT 16 GB, RX 9070)
// the 16 GB profile, smaller or unknown cards MiniCPM5-2B. Only a profile the catalog lists with its download
// size is offered (recommended.json); otherwise MiniCPM5-2B. CARD16 is the 16 GB profile's name: until a build
// lists it, 16 GB cards get MiniCPM5-2B.
const FIRST_RUN = { card32: "qwen4-35b-1card-df2", card16: "qwen4-35b-1card-16g" };
const modelCardBytes = () => (state.status?.adapters || [])
  .filter((card) => !card.integrated && card.bytes >= 4 * 1024 ** 3).map((card) => card.bytes).sort((a, b) => b - a);
function firstRunChoice() {
  const largest = modelCardBytes()[0] || 0;
  const find = (name) => state.catalog?.profiles.find((item) =>
    item.profile === name && item.fit?.state !== "short" && canDownload(item) && item.download_gib != null);
  const main = largest >= 28 * 1024 ** 3 ? find(FIRST_RUN.card32) : largest >= 15 * 1024 ** 3 ? find(FIRST_RUN.card16) : null;
  const starter = find(STARTER);
  return main ? { main, starter } : { main: starter, starter: null };
}
function renderFirstRun() {
  const status = state.status;
  const catalog = state.catalog;
  const fresh = Boolean(catalog && status && !status.observe && !status.active && !state.firstRun &&
    !localFile.value.trim() && !catalog.profiles.some((item) => item.entries[0].detected) && !(catalog.local_models || []).length);
  const { main, starter } = fresh ? firstRunChoice() : {};
  $("first-run").hidden = !main;
  if (!main) return;
  $("first-run-title").textContent = `Try ${main.title}`;
  const ram = main.host_bytes ? ` · needs about ${Math.round(main.host_bytes / 1024 ** 3)} GiB of system RAM` : "";
  $("first-run-facts").textContent = main.profile === STARTER ?
    `${main.download_gib} GiB download, loads in seconds, text chat. Brilliance downloads it, loads it and opens the chat.` :
    `${main.download_gib} GiB download · one GPU${ram}. Brilliance downloads it, loads it and opens the chat.`;
  $("first-run-start").dataset.profile = main.profile;
  $("first-run-starter").hidden = !starter;
  if (starter) {
    $("first-run-starter").textContent = `Quick ${starter.download_gib} GiB test first: ${starter.title}`;
    $("first-run-starter").dataset.profile = starter.profile;
  }
}
function missingCompanions(item) {
  return (item?.missing_companions || []).filter((file) => $("drafting").value !== "off" || file.kind !== "draft");
}
// Prefer the saved selection, otherwise the starter or smallest recommended local model that fits.
function quickLoadChoice() {
  const status = state.status;
  const profiles = state.catalog?.profiles || [];
  if (!status || status.observe || status.active || !status.can_start || state.firstRun || !$("first-run").hidden) return null;
  const usable = (item) => item && item.entries[0].detected && !item.pipeline && item.source !== "Custom" &&
    item.fit?.state !== "short" && !item.entries[0].capability;
  const current = selected();
  if (state.discover || (state.localChoice && !current) || current?.pipeline || current?.entries[0].capability) return null;
  if (current && (localFile.value.trim() || current.entries[0].detected)) return current;
  return [...profiles].filter((item) => (item.recommended || item.profile === STARTER) && usable(item))
    .sort((a, b) => (a.download_gib ?? Infinity) - (b.download_gib ?? Infinity))[0] || null;
}
export function renderQuickLoad() {
  const item = $("chat-open-models").hidden ? null : quickLoadChoice();
  const unfinished = !item && state.localChoice && !selected();
  $("chat-open-file").hidden = $("chat-open-models").hidden || $("native-file").hidden;
  $("quick-load").hidden = !item;
  $("chat-open-models").className = item || !$("first-run").hidden ? "secondary button-link" : "primary button-link";
  $("chat-open-models").textContent = item ? "Choose another model" : unfinished ? "Finish setup" : "Go to Local Models";
  if (!item) return;
  const current = item === selected();
  const manual = current && localFile.value.trim();
  const path = manual || item.entries[0].detected;
  const blocked = current && (fileError || item.fit?.state === "short" || needsPatch() ||
    (manual && manual !== verifiedFile) || missingCompanions(item).length || invalidBusOrder() || $("launch").querySelector(":invalid") ||
    (pickedBuses().length && pickedBuses().length !== gpusOf(item)));
  $("quick-load-title").textContent = displayTitle(item);
  $("quick-load-start").textContent = blocked ? "Finish setup" : "Load and chat";
  $("quick-load-start").dataset.setup = blocked ? "true" : "";
  $("quick-load-facts").title = path;
  const tp = gpusOf(item);
  const bytes = manual ? verifiedBytes : item.entries[0].detected_bytes;
  $("quick-load-facts").textContent = [path?.split(/[\\/]/).at(-1), countOf(tp, "GPU"),
    bytes == null ? "" : fileSize(bytes), current && plugin.value && $("patch-summary").textContent].filter(Boolean).join(" · ");
  $("quick-load-start").dataset.profile = item.profile;
  $("quick-load-start").disabled = state.busy;
}
async function startFirstRun(name, stay = false, then = null) {
  if (state.busy) return;
  if (!stay) {
    location.hash = "models";
    showWorkspace();
  }
  const beforeRefresh = fileCheck;
  const signature = JSON.stringify(launchOptions());
  await loadCatalog();
  if (fileCheck !== beforeRefresh || signature !== JSON.stringify(launchOptions())) return;
  const item = profileByName(name);
  const preserve = stay && item && item === selected() && !state.discover;
  const manual = preserve && localFile.value.trim();
  if (!item || (!stay && (location.hash !== "#models" || $("models").hidden)) ||
      (stay && !manual && !item.entries[0].detected)) return;
  if (!preserve || !visibleSelection()) {
    $("model-search").value = "";
    setFilter(preserve && state.localChoice ? "local" : "all");
    if (!preserve) chooseCatalogProfile(name);
  }
  updateSelection();
  state.firstRun = { profile: name, armed: false, then };
  if (!stay) showDetail();
  if (manual || item.entries[0].detected) {
    // Already on this PC: load it once the memory estimate allows (up to 30 s), else leave Load to the user.
    const originalFile = fileCheck;
    const originalSettings = JSON.stringify(launchOptions());
    for (let tries = 0; tries < 150 && $("start").disabled && state.status?.can_start; tries++) {
      if (fileCheck !== originalFile || fileError || needsPatch()) break;
      await new Promise((resume) => setTimeout(resume, 200));
    }
    // Choosing a file while the quick load was waiting must never start that new file.
    if (fileCheck === originalFile && state.profile === name && originalSettings === JSON.stringify(launchOptions())) {
      if (fileError || needsPatch() || $("start").hidden || $("start").disabled) {
        if (stay) displayEngineMessage(fileError || "Choose a model patch in Local Models before loading.", true);
      } else await launch();
    }
  } else {
    await reviewDownload();
  }
  if (!$("download").open && !state.firstRun?.armed) state.firstRun = null;
}
// When the first-run model is ready, open its chat, as Chat with … would.
function finishFirstRun(status) {
  const run = state.firstRun;
  if (!run?.armed || !(status.generation > run.after)) return;
  if (status.stage === "failed" || status.stage === "idle") {
    state.firstRun = null;
  } else if (status.ready && status.active?.profile === run.profile && status.active.chat_model && !state.busy) {
    state.firstRun = null;
    if (run.then) void run.then();
    else $("open-chat").click();
  }
}

function displayEngineMessage(message, failed) {
  const output = $("chat-engine-status");
  if (output.textContent !== message) output.textContent = message;
  output.classList.toggle("error", failed);
  output.hidden = !message;
}

let pendingRefresh, pollTimer;
async function refresh(fresh = false) {
  if (fresh && pendingRefresh) await pendingRefresh;
  if (pendingRefresh) return pendingRefresh;
  pendingRefresh = (async () => {
    try {
      displayStatus(await json("/api/status"));
    } catch {
      state.status = null;
      displayConnection("Desktop offline");
      displayDownload(null);
      $("client-api").hidden = true;
      $("connected-version").hidden = true;
      $("log-section").hidden = true;
      $("connection-dot").classList.remove("ready", "working");
      $("observed-resources").hidden = true;
      displayRunningServer(null, "Desktop offline");
      $("running-model").hidden = false;
      const saved = await preferences;
      displayEngineMessage(saved?.desktop ? "Brilliance Desktop is reconnecting. If it stays offline, close and reopen the app." :
        "The local companion is offline. Restart it, then reopen this page.", true);
      document.dispatchEvent(new CustomEvent("brilliance:status", { detail: { ready: false, models: [] } }));
      updateButtons();
    } finally {
      pendingRefresh = null;
      schedulePoll();
    }
  })();
  return pendingRefresh;
}

const catalogFilters = [...document.querySelectorAll("[data-filter]")];
function setFilter(name) {
  state.filter = name;
  clearAttempt();
  const label = name === "local" ? "Search my models" : "Search profiles";
  $("model-search").placeholder = label;
  $("model-search").labels[0].textContent = label;
  for (const filter of catalogFilters) filter.setAttribute("aria-pressed", String(filter.dataset.filter === name));
  renderCatalog();
}
localFile.addEventListener("input", () => {
  // A local file replaces the profile's model, so it also replaces a Discover choice.
  state.discover = null;
  if (state.filter === "local") {
    // Keep the editor mounted as the path changes. A typed path is never a verified catalog match.
    const path = localFile.value.trim();
    state.localChoice = path || selected()?.entries[0].detected || "";
    $("model-search").value = "";
    state.browsed = path ? { path, name: path.split(/[\\/]/).at(-1) || path } : null;
    if (state.localChoice) renderCatalog();
    else setFilter("all");
  }
  validateLocalFile();
});
$("discover-clear").addEventListener("click", () => {
  state.discover = null;
  $("drafting").value = "default";
  validateLocalFile();
});
// A refused key reference stays on screen only until the user changes the API settings that fix it.
const KEY_REFUSAL = /API mode needs a user-managed key|API key file could not be read|The API key must be|Enter a key reference/;
function clearKeyRefusal() {
  if (startup.classList.contains("error") && KEY_REFUSAL.test(startup.textContent)) showError(startup, "");
}
$("api-mode").addEventListener("change", () => { $("api-auth-fields").hidden = !$("api-mode").checked; clearKeyRefusal(); });
$("api-auth").addEventListener("input", clearKeyRefusal);
$("buses").addEventListener("input", () => { updateBusChoices(); updateButtons(); });
$("context").addEventListener("input", updateContextHint);
// After a required choice, Tab reaches the enabled action. Shift+Tab from
// that action still visits the optional editors.
plugin.addEventListener("keydown", (event) => {
  if (event.key !== "Tab" || event.shiftKey || !plugin.required || needsPatch()) return;
  const action = $("start").hidden ? $("review-download") : $("start");
  if (!action.hidden && !action.disabled) {
    event.preventDefault();
    action.focus();
  }
});
plugin.addEventListener("change", () => {
  ++fileCheck; // Cancel any quick load that was waiting for this selection.
  updatePatchStatus();
});
$("launch").addEventListener("input", () => { clearAttempt(); updateButtons(); renderQuickLoad(); });
$("reset-preset").addEventListener("click", () => {
  plugin.value = "";
  updatePatchStatus();
  applySettings();
  if (needsPatch()) { $("patch-picker").open = true; plugin.focus(); }
});
$("discard-settings").addEventListener("click", () => {
  const settings = activeSettings(state.status);
  if (settings) applySettings(settings);
});
$("recover-previous").addEventListener("click", () => {
  const previous = previousSetup;
  if (!previous || !profileByName(previous.profile) || !state.status?.can_start) return;
  $("model-search").value = "";
  setFilter("all");
  setProfile(previous.profile);
  state.localChoice = "";
  state.discover = null;
  localFile.value = previous.model_path;
  applySettings(previous);
  validateLocalFile(previous.plugin);
  showDetail();
  if (previous.custom_key && !previous.api_auth) {
    $("load-settings").open = true;
    $("api-auth").focus();
    showError(startup, "Re-enter your custom key reference before loading, or use the reference in user\\settings.json.");
  }
});
$("launch").addEventListener("change", updateButtons);
$("estimate-memory").addEventListener("click", () => void estimateMemory());
$("estimate-refresh").addEventListener("click", () => void checkLiveMemory());
$("model-search").addEventListener("input", () => { clearAttempt(); renderCatalog(); });
$("show-unfit").addEventListener("change", renderCatalog);
$("first-run-start").addEventListener("click", (event) => void startFirstRun(event.currentTarget.dataset.profile));
$("first-run-starter").addEventListener("click", (event) => void startFirstRun(event.currentTarget.dataset.profile));
$("quick-load-start").addEventListener("click", async (event) => {
  if (event.currentTarget.dataset.setup) {
    location.hash = "models";
    $("model-search").value = "";
    if (!visibleSelection()) setFilter(state.localChoice ? "local" : "all");
    showDetail();
    if (needsPatch()) { $("patch-picker").open = true; plugin.focus(); }
    return;
  }
  await startFirstRun(event.currentTarget.dataset.profile, true);
  // A launch that was refused says why where the user is looking.
  if (!state.firstRun && startup.textContent && !$("chat").hidden) displayEngineMessage(startup.textContent, true);
  renderQuickLoad();
});
for (const filter of catalogFilters) filter.addEventListener("click", () => setFilter(filter.dataset.filter));
$("native-file").addEventListener("click", () => openPicker($("folder").value));
$("models-back").addEventListener("click", () => showLibrary());
$("chat-open-file").addEventListener("click", () => {
  location.hash = "models";
  requestAnimationFrame(() => $("native-file").click());
});
$("chat-open-models").addEventListener("click", () => {
  if (state.localChoice && !selected()) {
    $("model-search").value = "";
    setFilter("local");
    showDetail(false);
    requestAnimationFrame(() => $("local-preset")?.focus());
  } else $("models").classList.remove("show-detail");
});
$("discover-link").addEventListener("click", () => {
  showDetail(false);
  $("discover").querySelector("summary").focus();
  $("discover").scrollIntoView({ block: "start" });
});
$("automatic-buses").addEventListener("click", () => {
  $("buses").value = "";
  $("buses").dispatchEvent(new Event("input", { bubbles: true }));
  $("device-picker").querySelector("summary").focus();
});
copyButton($("copy-file"), "Copy path", () => resolvedFile || localFile.value.trim() || selected()?.entries[0].detected);
document.addEventListener("keydown", (event) => {
  if ($("models").hidden || document.querySelector("dialog[open]") || event.altKey || event.shiftKey) return;
  if (event.key === "Escape" && matchMedia("(max-width: 750px)").matches && $("models").classList.contains("show-detail")) {
    showLibrary();
  } else if (event.ctrlKey && event.key.toLowerCase() === "f") {
    event.preventDefault();
    showLibrary(true);
    $("model-search").select();
  } else if (event.ctrlKey && event.key.toLowerCase() === "o" && !$("native-file").hidden) {
    event.preventDefault();
    $("native-file").click();
  }
});
$("browse").addEventListener("click", () => openPicker($("folder").value));
$("folder").addEventListener("input", invalidateFolder);
$("use-picker-folder").addEventListener("click", () => {
  if (!currentFolder || !folderChoice) return;
  const pick = folderChoice;
  $("picker").close();
  pick(currentFolder);
});
$("close-picker").addEventListener("click", () => $("picker").close());
$("picker").addEventListener("close", () => {
  // A queued close from the previous dialog must not invalidate a new browse.
  if ($("picker").open) return;
  ++folderRequest;
  if (document.activeElement === document.body) pickerOpener?.focus();
});
$("folder-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const path = $("folder").value.trim().replace(/^"(.*)"$/, "$1");
  if (!folderChoice && /\.rad$/i.test(path)) {
    const entry = { path, name: path.split(/[\\/]/).at(-1) };
    if (!fileChoice) pickFile(entry);
    else {
      const choose = fileChoice;
      $("picker").close();
      choose(entry);
    }
  } else void openFolder(path);
});
$("launch").addEventListener("submit", (event) => {
  event.preventDefault();
  void launch();
});
$("launch").addEventListener("invalid", (event) => {
  for (let details = event.target.closest("details"); details; details = details.parentElement.closest("details")) {
    details.open = true;
  }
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
  if (state.firstRun && !state.firstRun.armed) state.firstRun = null;
  const target = $("review-download").hidden ? $("start") : $("review-download");
  if (!$("models").hidden && !target.hidden) target.focus();
});
$("confirm-download").addEventListener("click", () => { if (reviewedDownload) void launch(true); });
$("cancel-download").addEventListener("click", async () => {
  if (state.busy || !state.status?.download?.can_cancel) return;
  state.busy = true;
  updateButtons();
  try {
    await json("/api/download-cancel", {});
    await refresh(true);
  } catch (error) {
    showError(startup, errorText(error));
  } finally {
    state.busy = false;
    updateButtons();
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
    await refresh(true);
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
      throw new Error("An external-provider chat is open. Use the model picker in Sandbox to choose Brilliance (local) when you’re ready.");
    }
    if (chat.session && (chat.model !== model || chat.engine_unavailable || chat.model_blocked)) {
      await applyChatChange("/api/goose/chat-models", { session: chat.session, generation: chat.generation,
        provider, model, local_engine: status.generation });
    } else if (!chat.session) {
      const saved = await json("/api/preferences");
      await json("/api/chat/session", { provider, model, local_engine: status.generation,
        workspace: saved.workspaces.selected, mode: $("chat-mode")?.value || "chat" });
    }
    location.hash = "chat";
    displayEngineMessage("", false);
    $("chat").dispatchEvent(new Event("sandboxrefresh"));
  } catch (error) {
    runningNotice(errorText(error), true);
    if (!$("chat").hidden) displayEngineMessage(errorText(error), true);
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
    runningNotice("API key copied. Paste it into the Fleet prompt.");
  } catch (error) {
    runningNotice(errorText(error), true);
  }
});

void loadCatalog();
void refresh();
$("log-section").addEventListener("toggle", () => {
  if ($("log-section").open) {
    $("log").textContent = "Loading startup log…";
    void refresh(true);
  }
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) void refresh(true);
});
function schedulePoll() {
  clearTimeout(pollTimer);
  const stable = ["idle", "ready", "failed"].includes(state.status?.stage);
  pollTimer = setTimeout(() => {
    if (!document.hidden || queuedSwitch) void refresh();
    else schedulePoll();
  }, stable && !queuedSwitch && !state.firstRun && !$("log-section").open ? 5000 : 2000);
}


// Feature scripts own the contents of named Dashboard mounts.
export function dashboardMount(name) {
  return document.querySelector('[data-sandbox-mount="' + CSS.escape(name) + '"]');
}
