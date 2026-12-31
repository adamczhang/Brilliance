import { brandHeading, copyButton, renderMarkdown } from "./markdown.js";

const $ = (id) => document.getElementById(id);
const localFile = $("model-path");
const startup = $("launch-message");
copyButton($("copy-base-url"), "Copy URL", () => $("client-base-url").textContent);
copyButton($("copy-model-id"), "Copy model ID", () => $("client-model-id").textContent);
const state = { catalog: null, status: null, busy: false, profile: "", filter: "local", localChoice: "", verified: null };
export const serverStatus = () => state.status;
const engineRequired = "Connect a local Brilliance engine in Settings and reopen Brilliance Desktop.";
// Some companions omit engine metadata. Keep the last explicit connection state
// across those status ticks and across asynchronous file and catalog refreshes.
export const engineDisconnected = () => document.body.dataset.engineConnected === "false";
export function setEngineConnected(connected) {
  const wasDisconnected = engineDisconnected();
  document.body.dataset.engineConnected = String(connected);
  if (wasDisconnected !== engineDisconnected()) updateButtons();
}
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

function showWorkspace(event) {
  if (event) navigation++;
  const details = ["#monitor", "#running-model"].includes(location.hash);
  const active = details ? workspaces.find(view => !view.hidden) :
    workspaces.find(view => view.id === location.hash.slice(1)) || $("models");
  for (const view of workspaces) view.hidden = view !== active;
  for (const link of nav) {
    if (link.hash === "#" + active.id) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (details) {
    history.replaceState(null, "", "#" + active.id);
    $("running-model").showModal();
  } else if (event) {
    if ($("running-model").open) $("running-model").close();
    const heading = active.querySelector("h1");
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
  }
}
window.addEventListener("hashchange", showWorkspace);
// Repeating the current fragment blurs the link without firing hashchange,
// so the usual heading focus handoff would never run.
for (const link of document.querySelectorAll(".app-bar a[href^='#']")) {
  link.addEventListener("click", (event) => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    if (link.hash === "#models" && $("models-back").getClientRects().length) {
      event.preventDefault();
      showLibrary();
      return;
    }
    if (link.hash !== location.hash) return;
    event.preventDefault();
    link.focus({ preventScroll: true });
  });
}
showWorkspace();


let session;
let pairing;
const sessionRequired = response => response.status === 403 &&
  response.headers.get("X-Brilliance-Session") === "required";

// Keep the original startup reads (including preferences shared with Chat) waiting
// across mistakes and Escape. Only one harmless snapshot sees an unverified key.
function showPairing(resolve) {
  const dialog = append(document.body, "dialog");
  dialog.setAttribute("aria-label", "Connect to Brilliance Dashboard");
  const label = append(dialog, "label", "Session key from the Brilliance Dashboard window");
  const input = append(label, "input");
  input.type = "password";
  input.autocomplete = "off";
  const status = append(dialog, "p");
  status.setAttribute("role", "status");
  const connect = button(dialog, "Connect", async () => {
    const key = input.value;
    input.value = "";
    if (!/^[0-9a-f]{64}$/.test(key)) {
      showError(status, "Enter all 64 characters of the session key (0–9 and a–f).");
      input.focus();
      return;
    }
    input.disabled = connect.disabled = true;
    showError(status, "");
    status.textContent = "Checking session key…";
    let response;
    try {
      response = await fetch("/api/model-scan", {
        mode: "same-origin", redirect: "error", signal: AbortSignal.timeout(12_000),
        headers: { "X-Brilliance-Dashboard": "1", Authorization: "Bearer " + key },
      });
    } catch { /* Keep network errors separate from an explicit rejection. */ }
    if (!dialog.open) return;
    if (response?.ok) {
      session = { key };
      dialog.close();
      return;
    }
    showError(status, response && sessionRequired(response) ? "Session key rejected. Check the key and try again." :
      "Could not check the session key. Try again.");
    input.disabled = connect.disabled = false;
    input.focus();
  });
  input.onkeydown = event => { if (event.key === "Enter") connect.click(); };
  dialog.onclose = () => {
    input.value = "";
    dialog.remove();
    if (session) {
      pairing = undefined;
      resolve();
    } else {
      displayConnection("Session key required");
      const retry = button($("connection").parentElement, "Connect", () => {
        retry.remove();
        displayConnection("Connecting…");
        showPairing(resolve);
      });
      retry.focus();
    }
  };
  dialog.showModal();
}

export async function api(path, body, timeout = path.startsWith("/api/benchmarks") ? 30_000 : 12_000) {
  const headers = { "X-Brilliance-Dashboard": "1" };
  if (path === "/api/status" && !$("log-section").open) headers["X-Brilliance-Log"] = "omit";
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const url = new URL(path, location.href);
  if (url.origin !== location.origin || !url.pathname.startsWith("/api/")) throw new Error("Invalid dashboard path");
  const send = () => fetch(url.pathname + url.search, {
    redirect: "error", mode: "same-origin",
    headers, signal: timeout === null ? undefined : AbortSignal.timeout(timeout),
    method: body === undefined ? "GET" : "POST",
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  let response;
  for (;;) {
    if (pairing && body !== undefined) throw new Error("Connect to the dashboard first, then try again.");
    if (pairing) await pairing;
    const sent = session;
    if (sent) headers.Authorization = "Bearer " + sent.key;
    response = await send();
    if (!sessionRequired(response)) break;
    // A delayed denial cannot invalidate a newer session. Never queue or replay a write.
    if (sent === session) {
      session = undefined;
      pairing ??= new Promise(showPairing);
    }
    if (body !== undefined) throw new Error("The dashboard session expired. Reconnect and try again.");
  }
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
  if (!name || typeof name !== "string") return;
  name = name.replace(/\.ya?ml$/i, "");
  if (/^experimental[\\/][a-z0-9][a-z0-9._-]*$/i.test(name)) {
    name = name.slice(13);
    if (name === "hy4-2card-m300-batch2048") name += "-legacy";
  }
  const native = state.catalog?.native_profile;
  if (native && name === native.profile) return native;
  const profiles = state.catalog?.profiles || [];
  const key = name.toLowerCase();
  return profiles.find(x => x.profile === name) || profiles.find(x => x.profile.toLowerCase() === key) ||
    profiles.find(x => x.display?.canonical?.toLowerCase() === key);
}
const selected = () => profileByName(state.profile);
function swaKvEligible(item = visibleSelection()) {
  const plugin = item?.entries?.[0]?.swa_kv_plugin;
  return plugin === "museglimmer" || plugin === "museglimmer_ktq";
}
function syncSwaKv(item) {
  const eligible = swaKvEligible(item);
  $("swa-kv-option").hidden = !eligible;
  $("swa-kv-help").hidden = !eligible;
  if (!eligible) $("swa-kv").checked = false;
}

function visibleSelection() {
  if (state.filter === "verified" && !state.verified) return null;
  // Keep an empty override editable, but never act on a file absent from the list.
  if (state.filter === "local" && state.localChoice && !state.detailFile) return null;
  return selected();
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

const providerNames = new Map([["radiance", "Radiance Core"], ["ktq", "KTQ"]]);

export function showProvider(node, item, info) {
  const resolved = providerNames.get(info?.provider);
  const name = resolved || providerNames.get(item?.provider);
  const label = resolved ? "Provider" : "Preset provider";
  const detail = info?.fixed && info.selected !== info.provider ? info.choices[0]?.label : "";
  node.textContent = name ? [`${label} · ${name}`, detail].filter(Boolean).join(" · ") : "";
  node.hidden = !name;
}

// Only a local file check can constrain a launch. Catalog hints describe the
// preset and may predate a replacement file.
export function providerConstraint(info) {
  return providerNames.has(info?.provider) ? { provider: info.provider } : {};
}

const fitText = { fits: "Likely fits", short: "Needs more hardware", unknown: "Fit unknown" };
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
  name = profileByName(name)?.profile || name;
  if (state.profile === name) return;
  state.profile = name;
  state.localChoice = "";
  localFile.value = "";
  const needed = gpusOf(selected());
  const existing = pickedBuses();
  const active = state.status?.active;
  const assigned = active?.devices?.map((card) => String(pciBus(card.bdf))).filter((bus) => bus !== "null") || [];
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
  $("swa-kv").checked = saved?.swa_kv === true;
  collapseEditors();
  $("engine-port").value = "";
  $("api-mode").checked = false;
  $("api-auth").value = "";
  $("api-auth-fields").hidden = true;
}
function rememberLoadSettings(options) {
  if (!state.catalog || !options?.profile) return;
  const buses = options.buses.split(",").map((bus) => bus.trim()).filter(Boolean)
    .map((bus) => String(/^0x/i.test(bus) ? parseInt(bus, 16) : Number(bus))).join(",");
  state.catalog.load_settings = { ...state.catalog.load_settings, [options.profile]: {
    buses, context: options.context, parallel: options.parallel,
    drafting: options.drafting, swa_kv: Boolean(options.swa_kv) } };
}
// Several profiles can share a title (a family on two card counts); then the card count tells them apart.
// A profile's title, told apart from others with the same title by its variant (catalog.family_and_variant:
// "EAGLE drafter", "16 GB cards"), then by its GPU count.
function variantTitle(item) {
  if (item.display) return item.display.label;
  if (item.stream_base) {
    const labels = item.variant.split(" · ").filter(label => !item.title.includes(label));
    return [item.title, ...labels].join(" · ");
  }
  return item.variant && !item.title.includes(item.variant) ? `${item.title} · ${item.variant}` : item.title;
}
function displayTitle(item) {
  if (item.display) return item.display.label;
  const others = (state.catalog?.profiles || []).filter((other) => other !== item && other.title === item.title);
  if (!others.length) return item.stream_base ? variantTitle(item) : item.title;
  const label = variantTitle(item);
  return others.some((other) => variantTitle(other) === label) ? `${label} (${countOf(gpusOf(item), "GPU")})` : label;
}

function activeTitle(status) {
  const active = status?.active;
  const preset = !status?.observe && profileByName(active?.profile);
  return preset?.display?.label || active?.title || active?.model;
}

function profileIdentity(name, canonical) {
  return canonical && canonical !== name ? `Profile ${canonical} · Earlier name ${name}` : `Profile ${name}`;
}

const expertModes = {
  offload: { pinned: "Pinned RAM", stream: "Stream from RAM", disk: "Stream from model file", vram: "Off · VRAM only" },
  cache: { dynamic: "On · Dynamic", fixed: "Off · Fixed placement" },
};

// A setting changes exactly one axis. Never synthesize a profile, or silently
// change caching to reach a streaming variant. Unpaired presets remain in the full list.
function expertChoices(item, axis) {
  const display = item?.display;
  const choices = new Map();
  if (!display?.[axis] || item === state.catalog.native_profile) return choices;
  choices.set(display[axis], item);
  if (!display.family || state.filter !== "local" || !state.detailFile) return choices;
  const other = axis === "cache" ? "offload" : "cache";
  for (const candidate of state.catalog.profiles) {
    const d = candidate.display;
    if (!d?.[axis] || d.family !== display.family || d[other] !== display[other] ||
        candidate.pipeline || candidate.entries.length !== 1 || candidate.source !== item.source ||
        gpusOf(candidate) !== gpusOf(item)) continue;
    if (!choices.has(d[axis])) choices.set(d[axis], candidate);
  }
  return choices;
}

function showPreset(item) {
  const d = item === state.catalog?.native_profile ? null : item?.display;
  const defaults = item?.entries[0].defaults || {};
  const budget = item?.gpu_memory_mib ?? d?.budget_mib;
  const context = Number(defaults["max-model-len"] || d?.context);
  const slots = Number(defaults["max-num-seqs"] || d?.slots);
  $("preset-facts").textContent = d ? [
    "Preset defaults", d.hardware, budget ? `VRAM budget ${budget.toLocaleString()} MiB per GPU` : "Automatic VRAM budget",
    context ? `${context.toLocaleString()} context tokens` : "Automatic context",
    slots ? countOf(slots, "parallel request") : "Automatic parallelism",
    d.automatic_fallback && "Automatic file fallback allowed",
    ...d.features.filter(feature => !d.label.includes(feature))
  ].filter(Boolean).join(" · ") : "";
  $("profile-name").textContent = item ? [d?.model, d?.quant, profileIdentity(item.profile, d?.canonical), item.source].filter(Boolean).join(" · ") : "";
  $("preset-credit").textContent = d?.credit || "";
  $("expert-options").hidden = !(d?.offload || d?.cache);
  $("expert-locked").hidden = !state.verified;
  for (const [axis, modes] of Object.entries(expertModes)) {
    const select = $("expert-" + axis);
    const choices = expertChoices(item, axis);
    select.parentElement.hidden = !choices.size;
    select.disabled = choices.size < 2;
    select.replaceChildren();
    for (const [key, label] of Object.entries(modes)) {
      if (choices.has(key)) select.add(new Option(label, key));
    }
    select.value = d?.[axis] || "";
  }
}

// A second change may arrive while the first file check has cleared the patch picker.
let pendingVariantPatch = "";
for (const axis of Object.keys(expertModes)) {
  $("expert-" + axis).addEventListener("change", event => {
    const target = expertChoices(visibleSelection(), axis).get(event.target.value);
    const select = $("local-preset");
    if (!target || !select || target.profile === state.profile) return;
    select.value = target.profile;
    if (!select.value) return;
    // Keep the open file and the user's edits when changing one expert setting.
    // A full preset change still restores the target preset's own saved settings.
    chooseLocalFile(state.detailFile, target.profile, true);
    $("model-list").querySelector('[aria-pressed="true"]').dataset.profile = target.profile;
  });
}

function updateSelection() {
  const item = visibleSelection();
  const model = item?.entries[0];
  const manual = item ? localFile.value.trim() : "";
  const path = manual || model?.detected;
  const tested = state.verified;
  const name = path?.split(/[\\/]/).at(-1) || state.detailFile?.name;
  $("selection-kind").textContent = tested ? "Verified configuration" :
    name ? "Local file · Unverified" : "";
  const friendly = !tested && item?.display?.label && state.detailFile?.profile === item.profile
    ? item.display.label : "";
  $("profile-title").textContent = tested?.name || friendly || name || "Select a model";
  $("profile-filename").textContent = friendly && name ? name : "";
  $("profile-filename").hidden = !friendly || !name;
  $("profile-title").title = path || "";
  $("copy-file").hidden = !path;
  showPreset(item);
  showProvider($("model-provider"), item, item && plugins);
  const extensions = [
    item?.required_extensions?.length && `Required extensions · ${item.required_extensions.join(", ")}`,
    item?.optional_extensions?.length && `Optional extensions · ${item.optional_extensions.join(", ")}`,
    item?.experimental_modes?.length && `Experimental modes · ${item.experimental_modes.join(", ")}`,
  ].filter(Boolean);
  $("profile-extensions").textContent = extensions.join(" / ");
  $("profile-extensions").hidden = !extensions.length;
  $("selection-actions").hidden = $("launch").hidden = !item;
  const fit = item?.fit;
  const badge = $("selection-fit");
  badge.hidden = !fit;
  if (fit) {
    badge.textContent = fitText[fit.state] || fitText.unknown;
    badge.className = "fit-badge " + fit.state;
    badge.title = fit.reason || "Estimate based on reported hardware.";
  }
  localFile.placeholder = model?.detected ? "Use the detected file" : "Paste a local .rad path";
  $("context").placeholder = model?.defaults["max-model-len"] || "Profile default";
  $("parallel").placeholder = model?.defaults["max-num-seqs"] || "Profile default";
  $("engine-port").placeholder = state.status?.engine_port ? String(state.status.engine_port) : "Automatic";
  const bytes = manual ? verifiedBytes : model?.detected_bytes;
  $("model-info").textContent = fileError || path || "No local copy detected.";
  $("model-info").classList.toggle("error", Boolean(fileError));
  $("preset-summary").textContent = item ? item === state.catalog.native_profile ? "No preset · 1 GPU" :
    displayTitle(item) : "Choose a preset";
  const label = item && displayTitle(item);
  const count = item && countOf(gpusOf(item), "GPU");
  $("profile-summary").textContent = item ? [model.capability, !friendly && label,
    !label?.includes(count) && !/\b\d+\s*×\s*\d+(?:\.\d+)?\s*GiB/i.test(label) && count, bytes != null && fileSize(bytes), path ? "On this PC" : "Download required"]
    .filter(Boolean).join(" · ") : tested ? "Open the model link for files. You can select a local copy with Open .rad." :
    name ? "Choose a preset for this file." : "Choose a model from the list or open a local .rad file.";
  if (item?.profile_warning) append($("profile-summary"), "strong", " · " + item.profile_warning);
  showNote($("profile-note"), item?.note);
  $("file-picker").hidden = Boolean(tested && !path);
  $("file-summary").textContent = manual ? "Local path" : "Detected";
  updateBusChoices();
  updateButtons();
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
    drafting: saved?.drafting || "default", engine_port: active.port, api: Boolean(status.client_api),
    swa_kv: saved?.swa_kv === true
  };
  return { ...settings, swa_kv: settings.swa_kv === true,
    api_auth: settings.custom_key && acceptedReference?.generation === status.generation ?
      acceptedReference.value : "" };
}

function applySettings(settings = {}) {
  $("buses").value = settings.buses || "";
  $("context").value = settings.context ?? "";
  $("parallel").value = settings.parallel ?? "";
  $("engine-port").value = settings.engine_port ?? "";
  $("drafting").value = settings.drafting || "default";
  $("swa-kv").checked = settings.swa_kv === true;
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
  compare("BF16 sliding-window KV", before.swa_kv ? "on" : "off", next.swa_kv ? "on" : "off");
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
  const disconnected = engineDisconnected();
  const canStart = status?.can_start && !disconnected;
  const running = status?.active;
  const manual = item ? localFile.value.trim() : "";
  const target = manual || item?.entries[0].detected;
  // Older packages expose an explicit Auto override. Compare the resolved identity.
  const requestedPatch = plugin.value === "auto" ? plugins?.choices[0]?.id || "auto" :
    plugin.value || plugins?.selected;
  const isRunning = Boolean(item && running && running.profile === item.profile &&
    target && target === verifiedFile && running.model_path && pathKey(resolvedFile) === pathKey(running.model_path) &&
    (!running.provider || !plugins?.provider || running.provider === plugins.provider) &&
    !needsPatch() && requestedPatch && running.plugin === requestedPatch);
  // A filter can temporarily hide the draft without changing its SWA setting.
  if (item) syncSwaKv(item);
  const options = launchOptions();
  const stopping = status?.stage === "stopping";
  const before = isRunning && !stopping && activeSettings(status);
  const changes = before ? changedSettings(before, options, item.entries[0].defaults) : [];
  const reload = changes.length > 0;
  const switchable = !disconnected && item && running && status.ready && status.can_stop && (!isRunning || reload);
  $("changes").hidden = !reload;
  const difference = reload ? `Next load · ${changes.join(" · ")}` : "";
  if ($("changes").textContent !== difference) $("changes").textContent = difference;
  const needsKey = before?.custom_key && !before.api_auth;
  $("discard-settings").hidden = !reload || (needsKey && changes.length === 1 && changes[0] === "API key reference changed");
  $("discard-settings").textContent = needsKey ? "Discard other changes" : "Discard changes";
  $("reset-preset").hidden = stopping || reload || !item || !(options.buses || options.context ||
    options.parallel || options.engine_port || options.api || options.drafting === "off" || options.swa_kv || options.plugin);
  const context = options.context || Number(item?.entries[0].defaults["max-model-len"]);
  $("context-summary").textContent = context ? `${context.toLocaleString()} tokens${options.context ? " · custom" : ""}` : "Automatic";
  $("advanced-summary").textContent = [options.parallel && countOf(options.parallel, "parallel request"),
    options.drafting === "off" && "Drafting off", options.swa_kv && "SWA BF16",
    options.engine_port && `Port ${options.engine_port}`,
    options.api && "API on"].filter(Boolean).join(" · ") || "Defaults";
  const local = manual ? manual === verifiedFile : Boolean(item?.entries[0].detected);
  const patchBlock = target && target !== verifiedFile ? fileError || "Checking file…" :
    needsPatch() ? "Choose a model patch or Off." : "";
  // The review may cover only missing companions, such as a drafter or template.
  const missing = missingCompanions(item);
  // A filename match never authorizes a download. Only a catalog record can name a reviewed profile.
  const approved = item && state.filter === "verified" && state.verified?.download_profile === item.profile;
  const unavailable = !local && modelSource(item)?.unavailable;
  const review = Boolean(approved && item.downloads?.length && !manual && !unavailable && (!local || missing.length));
  const title = !item ? "" : switchable && displayTitle(item) === activeTitle(status) && target ?
    target.split(/[\\/]/).at(-1) : displayTitle(item);
  const needed = gpusOf(item);
  const picked = pickedBuses();
  const invalidOrder = invalidBusOrder();
  const orderHint = invalidOrder ? "Use distinct PCI buses from 0 to 255 under GPUs → Enter bus IDs." : "";
  $("buses").setCustomValidity(orderHint);
  const wrongCount = invalidOrder || picked.length > 0 && picked.length !== needed;
  $("start").hidden = !item || review;
  $("start").textContent = stopping && isRunning ? "Stopping…" : reload ? "Reload with changes" :
    isRunning ? "Running" : title ? (switchable ? "Switch" : "Load") : "Load model";
  $("start").className = isRunning && !reload ? "secondary" : "primary";
  $("start").title = disconnected ? engineRequired :
    stopping && isRunning ? `Stopping ${displayTitle(item)}` :
    reload ? `Reload ${title} with changes` : isRunning ? `${displayTitle(item)} is running` :
    title ? `${switchable ? "Switch to" : "Load"} ${title}` : "";
  $("start").disabled = state.busy || estimatePending || !item || !local || !(canStart || switchable) ||
    wrongCount || Boolean(patchBlock);
  $("review-download").hidden = !review;
  $("review-download").textContent = local ? "Review missing files…" : "Review download…";
  $("review-download").disabled = !review || state.busy || estimatePending || !canStart || wrongCount ||
    Boolean(patchBlock);
  $("confirm-download").disabled = state.busy || estimatePending || !canStart || !review || !reviewedDownload ||
    Boolean(patchBlock);
  $("cancel-download").disabled = state.busy || !status?.download?.can_cancel;
  $("stop").disabled = !status?.can_stop || state.busy;
  $("stop").hidden = !running || status.observe || (!status.can_stop && status.stage !== "stopping");
  $("stop").textContent = stopping ? "Stopping…" : "Stop";
  $("stop").title = "Stop " + (activeTitle(status) || "the server");
  $("open-chat").hidden = !status?.ready || !running?.chat_model;
  $("start").setAttribute("aria-describedby", needsPatch() ? "patch-status" : "load-blocked changes");
  $("load-blocked").textContent = status?.observe ? "Connected to an existing server. Manage it from its launcher." :
    !local && !review && !manual ? "No reviewed download is available. Open a local .rad file." :
    needsPatch() ? "" :
    patchBlock ? patchBlock :
    unavailable ? unavailable :
    invalidOrder ? orderHint :
    wrongCount ? `This profile runs on ${countOf(needed, "GPU")}. Choose ${countOf(needed, "GPU")} under GPUs, or use automatic selection.` :
    reload && !switchable ? "These settings take effect after you stop and reload the model." :
    reload && before.custom_key && !before.api_auth && options.api && !options.api_auth ?
      "Reload will use the key reference from user\\settings.json. Re-enter your custom reference to keep it." :
    reload ? "Brilliance checks the changes first, then stops and reloads this model." :
    switchable && local && !review ? `Switching checks ${title} first, then stops ${activeTitle(status)} before loading it.` :
    switchable && review ? `Stop ${activeTitle(status)} to download and load this profile.` : "";
  displayMemoryEstimate(item, status);
  $("recover-previous").hidden = !previousSetup || !canStart || Boolean(status?.active);
  $("recover-previous").disabled = disconnected;
  document.dispatchEvent(new CustomEvent("brilliance:selection"));
}

// A single library entry per path, even when several presets use the same weights.
export function libraryFiles() {
  const files = new Map();
  function add(file) {
    const key = pathKey(file.path);
    if (!files.has(key)) files.set(key, file);
  }
  for (const file of state.catalog?.local_models || []) add(file);
  const unmatched = [];
  for (const item of state.catalog?.profiles || []) {
    const entry = item.entries[0];
    if (!entry.detected || item.pipeline) continue;
    const choice = { path: entry.detected, name: entry.detected.split(/[\\/]/).at(-1),
      bytes: entry.detected_bytes, profile: item.profile, detected: true };
    // A companion can have its own saved download folder. Show the file even if no
    // ordinary preset found it, without turning the companion into a suggested match.
    if (item.stream_base || item.opt_in) {
      unmatched.push({ ...choice, profile: null });
      continue;
    }
    const current = files.get(pathKey(entry.detected));
    const preferred = state.catalog.preferred_profiles?.[filename(entry.detected)];
    if (current?.detected && (preferred ? item.profile === preferred :
        item.recommended && !profileByName(current.profile)?.recommended)) {
      files.set(pathKey(entry.detected), choice);
    } else add(choice);
  }
  unmatched.forEach(add);
  if (state.browsed) add(state.browsed);
  return [...files.values()];
}

function chooseLocalFile(file, profile, expertChange = false) {
  state.verified = null;
  state.detailFile = file;
  if (pathKey(state.localChoice) !== pathKey(file.path)) collapseEditors();
  if (expertChange) state.profile = profile;
  else setProfile(profile);
  state.localChoice = file.path;
  if (!expertChange || !localFile.value) {
    localFile.value = pathKey(selected()?.entries[0].detected || "") === pathKey(file.path) ? "" : file.path;
  }
  validateLocalFile(expertChange ? plugin.value || pendingVariantPatch : "");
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
  const presets = state.catalog.profiles.filter((item) => !item.pipeline && item.entries.length === 1);
  const names = new Set(presets.map(item => item.profile));
  const companions = new Map(presets.filter(item => names.has(item.stream_base))
    .map(item => [item.stream_base, item]));
  // Sort and group the original choices only. Keep each companion immediately after its base,
  // including the matched preset above the optgroups.
  function option(parent, item, matched = false) {
    const stream = companions.get(item.profile);
    const text = [matched && "Matched", item.recommended && "Recommended",
      matched ? displayTitle(item) : variantTitle(item),
      !item.display && stream && "Pinned experts", providerNames.get(item.provider),
      !item.display && !matched && countOf(gpusOf(item), "GPU"),
      item.display?.canonical || item.profile].filter(Boolean).join(" · ");
    const optionNode = append(parent, "option", text);
    optionNode.value = item.profile;
    optionNode.title = item.display?.canonical || item.profile;
    if (stream) option(parent, stream);
  }
  if (match) option(select, match, true);
  else append(select, "option", "Select a profile…").value = "";
  if (native) append(select, "option", "Automatic provider · 1 GPU · No preset").value = native.profile;
  const likely = (item) => !item.revision_sensitive && (filename(item.entries[0].configured || "") === filename(file.name) ||
    file.preset_family && item.preset_family === file.preset_family &&
    (!file.preset_scale || !item.preset_scale || item.preset_scale === file.preset_scale));
  const choices = presets.filter(item => item !== match && !companions.has(item.stream_base));
  const suggested = choices.filter(likely);
  const other = choices.filter((item) => !likely(item));
  for (const [title, items] of [["Similar names", suggested], ["Other presets", other]]) {
    if (!items.length) continue;
    const group = append(select, "optgroup");
    group.label = suggested.length ? title : "Available presets";
    for (const item of items.sort((a, b) => Number(b.recommended) - Number(a.recommended) ||
      a.profile.localeCompare(b.profile))) {
      option(group, item);
    }
  }
  if (select.options.length > 12) {
    const filter = document.createElement("input");
    filter.type = "search";
    filter.placeholder = "Filter presets";
    filter.setAttribute("aria-label", "Filter presets");
    filter.addEventListener("input", () => {
      const term = filter.value.trim().toLowerCase();
      for (const option of select.options) {
        option.hidden = !option.selected && ![option.value, option.label].join(" ").toLowerCase().includes(term);
      }
      for (const group of select.querySelectorAll("optgroup")) {
        group.hidden = !group.querySelector("option:not([hidden])");
      }
    });
    pane.insertBefore(filter, select);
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

let verifiedModels = [];
let verifiedError = "";
let verifiedLoaded = false;
const catalogFilters = [...document.querySelectorAll("[data-filter]")];

function matchingRuns(model) {
  const cards = $("verified-cards").value;
  const check = $("verified-check").value;
  // Both filters must pass on the same run, never across configurations.
  return model.runs.filter(run => run.result === "pass" && (!cards || +cards === run.cards) &&
    (!check || run.checks.includes(check)));
}

function displayEvidence(model) {
  const panel = $("verified-details");
  panel.replaceChildren();
  panel.hidden = !model;
  if (!model) return;
  const runs = matchingRuns(model);
  const source = append(panel, "p", "", "source");
  if (/^https:\/\/huggingface\.co\//i.test(model.url)) link(source, model.repo + " ↗", model.url);
  append(panel, "p", [model.file, model.source === "conversion" ? "Local conversion" : model.format,
    model.bytes && fileSize(model.bytes), model.revision?.slice(0, 12)].filter(Boolean).join(" · "), "hint");
  const profile = selected();
  if (profile) {
    const count = gpusOf(profile);
    const matches = runs.some(run => run.cards === count && run.profile === profile.profile);
    append(panel, "p", "Load profile · " + profile.profile + " · " + countOf(count, "GPU") +
      (matches ? "" : ". This profile differs from the tests shown below."), matches ? "hint" : "warning");
  }
  if (selected()?.entries[0].detected) {
    append(panel, "p", "Local copy detected. Its contents have not been verified against this revision.", "hint");
  }
  const facts = append(panel, "details");
  append(facts, "summary", countOf(runs.length, "matching test") + " · File identity");
  const identity = append(facts, "dl");
  for (const [label, value] of [["Revision", model.revision], ["SHA-256", model.sha256]]) {
    append(identity, "dt", label);
    const cell = append(identity, "dd");
    append(cell, "code", value || "Not recorded");
    if (value) copyButton(cell, "Copy " + label, () => value);
  }
  for (const run of runs) {
    const test = append(facts, "article");
    append(test, "h3", [run.date, run.case && "Case " + run.case, run.edition].filter(Boolean).join(" · "));
    append(test, "p", [run.mode, run.profile, run.provider, run.version, run.reader,
      run.ppc && "One process per card", ...run.extensions].filter(Boolean).join(" · "), "hint");
    append(test, "p", [countOf(run.cards, "GPU"), run.hardware,
      run.buses?.length && "PCI " + run.buses.join(", ")].filter(Boolean).join(" · "), "hint");
    append(test, "p", "Passed · " + run.checks.join(", "));
    for (const limit of run.limitations) append(test, "p", limit, "warning");
    append(test, "p", "Build " + run.build, "hint");
  }
  append(panel, "p", "Tested on " + [...new Set(runs.map(run => countOf(run.cards, "GPU")))].join(" / ") +
    " · " + [...new Set(runs.flatMap(run => run.checks))].join(", "), "hint");
  for (const limit of new Set([...model.limitations, ...runs.flatMap(run => run.limitations)])) {
    append(panel, "p", limit, "warning");
  }
}

function selectVerified(model) {
  state.verified = model;
  state.localChoice = "";
  state.detailFile = null;
  const item = model?.download_profile && profileByName(model.download_profile);
  setProfile(item && !item.pipeline && item.profile === model.download_profile ? item.profile : "");
  localFile.value = "";
  collapseEditors();
  validateLocalFile();
}

function localMatch(file) {
  const match = profileByName(file.profile);
  return match && !match.pipeline && !match.stream_base && !match.opt_in && match !== state.catalog.native_profile ? match : null;
}

function renderCatalog() {
  const list = $("model-list");
  const search = $("model-search").value.trim().toLowerCase();
  const local = state.filter === "local";
  list.replaceChildren();
  $("preset-options").replaceChildren();
  $("preset-picker").hidden = true;
  $("verified-filters").hidden = local;
  for (const filter of catalogFilters) filter.setAttribute("aria-pressed", String(filter.dataset.filter === state.filter));
  if (!state.catalog) return;
  if (local) {
    // Only the selected row can restore the detail pane. Keep the draft for search reset.
    state.detailFile = null;
    const files = libraryFiles();
    const names = new Map();
    for (const file of files) names.set(filename(file.name), (names.get(filename(file.name)) || 0) + 1);
    // libraryFiles keeps scan records first and de-duplicates other sources by path.
    // Add headings only after search so filtered groups leave no empty headings.
    let group;
    for (const file of files) {
      const match = localMatch(file);
      if (![file.path, file.profile, match?.title, match?.display?.canonical, match?.display?.label]
        .join(" ").toLowerCase().includes(search)) continue;
      const source = file === state.browsed ? "Opened or saved" : file.detected ? "Found automatically" : "Scan results";
      if (source !== group) {
        append(list, "h2", source, "catalog-source");
        group = source;
      }
      const current = pathKey(state.localChoice) === pathKey(file.path);
      const row = button(list, "", () => {
        if (!current || fileError) {
          chooseLocalFile(file, match?.profile || state.catalog.native_profile?.profile || "");
          renderCatalog();
        }
        showDetail();
      }, "catalog-row");
      row.dataset.file = file.path;
      row.title = file.path;
      row.setAttribute("aria-pressed", String(current));
      append(row, "strong", file.name);
      append(row, "small", [file.bytes && fileSize(file.bytes), match?.display?.label || match?.title || "No matched preset"]
        .filter(Boolean).join(" · "));
      if (names.get(filename(file.name)) > 1) append(row, "small", file.path);
      if (current) localPresetPicker($("preset-options"), row, file, match);
    }
    if (!list.childElementCount) append(list, "p", search ? "No matching files." :
      "Open a .rad file, scan a folder or choose a verified model.", "hint");
  } else {
    const models = verifiedModels.filter(model => matchingRuns(model).length &&
      [model.name, model.file, model.repo, model.format, model.provider, model.revision,
        ...matchingRuns(model).flatMap(run => [run.profile, run.build, run.date, run.hardware, run.provider, ...run.checks])]
        .join(" ").toLowerCase().includes(search));
    if (!models.includes(state.verified)) {
      const starter = !search && (models.find(m => m.download_profile === state.catalog.default_profile &&
        profileByName(m.download_profile)?.fit?.state === "fits") ||
        models.find(m => m.download_profile === "minicpm5-2b-1card") ||
        models.find(m => profileByName(m.download_profile)?.fit?.state === "fits"));
      selectVerified(starter || models[0] || null);
    }
    for (const model of models) {
      const row = button(list, "", () => {
        if (model !== state.verified) {
          selectVerified(model);
          renderCatalog();
        }
        showDetail();
      }, "catalog-row");
      row.dataset.verified = model.id;
      row.setAttribute("aria-pressed", String(model === state.verified));
      append(row, "strong", model.name);
      const runs = matchingRuns(model);
      const cards = [...new Set(runs.map(run => run.cards))].sort((a, b) => a - b);
      append(row, "small", [model.format, model.bytes && fileSize(model.bytes), cards.length === 1 ? countOf(cards[0], "GPU") : cards.join("/") + " GPUs",
        runs.map(run => run.date).sort().at(-1)].filter(Boolean).join(" · "));
      append(row, "small", [model.file || model.repo, model.revision?.slice(0, 12)].filter(Boolean).join(" · "));
    }
    if (!models.length) append(list, "p", !verifiedLoaded ? "Loading verified models…" : verifiedError ||
      (verifiedModels.length ? "No matching tests." : "No verified models available for this installation."), "hint");
  }
  const rows = list.querySelectorAll(".catalog-row");
  const active = list.querySelector('[aria-pressed="true"]') || rows[0];
  for (const row of rows) row.tabIndex = row === active ? 0 : -1;
  displayEvidence(state.verified);
  updateSelection();
}

$("model-list").addEventListener("keydown", event => {
  if (event.ctrlKey || event.altKey || event.metaKey) return;
  const rows = [...event.currentTarget.querySelectorAll(".catalog-row")];
  const i = rows.indexOf(event.target);
  if (i < 0) return;
  const index = { ArrowUp: i - 1, ArrowDown: i + 1, Home: 0, End: rows.length - 1 }[event.key];
  if (!Number.isInteger(index)) return;
  event.preventDefault();
  const target = rows[Math.max(0, Math.min(rows.length - 1, index))];
  rows[i].tabIndex = -1;
  target.tabIndex = 0;
  target.focus();
});

function setFilter(name) {
  $("model-search").value = "";
  $("models").classList.remove("show-detail");
  state.filter = name;
  if (name === "local" && !state.localChoice) {
    const file = libraryFiles()[0];
    if (file) chooseLocalFile(file, localMatch(file)?.profile || state.catalog?.native_profile?.profile || "");
    else selectVerified(null);
  }
  renderCatalog();
}

function populateFilter(id, label, values) {
  const select = $(id);
  const previous = select.value;
  select.replaceChildren(new Option(label, ""));
  for (const value of new Set(values)) select.add(new Option(typeof value === "number" ? countOf(value, "GPU") : value, value));
  if (values.some(value => String(value) === previous)) select.value = previous;
}

async function loadVerifiedModels() {
  try {
    const data = await json("/api/verified-models");
    if (data.schema !== 1 || !Array.isArray(data.models)) throw new Error("Unsupported verified catalog.");
    verifiedModels = data.models.filter(model => model.runs.some(run => run.result === "pass"));
    const runs = verifiedModels.flatMap(model => model.runs.filter(run => run.result === "pass"));
    populateFilter("verified-cards", "All GPU counts", runs.map(run => run.cards).sort((a, b) => a - b));
    populateFilter("verified-check", "All capabilities", runs.flatMap(run => run.checks).sort());
  } catch (error) {
    verifiedError = "Could not open the verified catalog. " + errorText(error);
  }
  verifiedLoaded = true;
  if (state.catalog && state.filter === "verified") renderCatalog();
}
let catalogRequest, catalogRetry, memoryRevision = 0;
async function loadCatalog() {
  if (catalogRequest) return catalogRequest;
  clearTimeout(catalogRetry);
  const revision = memoryRevision;
  if (!state.catalog) showCatalogStatus("Loading models…");
  catalogRequest = json("/api/catalog", undefined, 30_000).then(async catalog => {
    const first = !state.catalog;
    const saved = first ? (await preferences)?.models?.selected : null;
    const previous = selected()?.entries[0].detected;
    state.catalog = catalog;
    $("native-file").disabled = !catalog.native_profile && !catalog.profiles.length;
    $("roots").replaceChildren();
    for (const root of new Set([...catalog.roots, ...catalog.drives])) {
      button($("roots"), root, () => void openFolder(root));
    }
    if (first || (state.filter === "local" && !state.localChoice)) {
      const profile = profileByName(saved?.profile || catalog.default_profile);
      const path = saved?.path || profile?.entries[0].detected;
      if (path && saved?.path && profile) {
        state.browsed = { path, name: path.split(/[\\/]/).at(-1), profile: profile.profile };
      }
      const files = libraryFiles();
      const file = files.find(f => path && pathKey(f.path) === pathKey(path)) || files[0];
      if (file && state.filter === "local") {
        const preset = path && pathKey(file.path) === pathKey(path) && profile && !profile.pipeline ? profile : localMatch(file);
        chooseLocalFile(file, preset?.profile || catalog.native_profile?.profile || "");
      } else if (first && !file) state.filter = "verified";
    } else if (!selected() || (!localFile.value && previous !== selected().entries[0].detected)) {
      validateLocalFile();
    }
    showCatalogStatus("");
    renderCatalog();
    // The first machine report can finish while this request is still in flight.
    if (revision !== memoryRevision && state.status?.memory_reading !== catalog.memory_reading) {
      catalogRetry = setTimeout(loadCatalog, 0);
    }
    document.dispatchEvent(new CustomEvent("brilliance:catalog", { detail: catalog }));
  }).catch(error => {
    showCatalogStatus("Could not load models. Retrying… " + errorText(error), true);
    catalogRetry = setTimeout(loadCatalog, 5000);
  }).finally(() => { catalogRequest = null; });
  return catalogRequest;
}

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
  showError($("settings-status"), "");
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
$("open-help").addEventListener("click", () => {
  // Escape can restore focus before the dialog's queued close event arrives.
  resetHelp();
  $("help").showModal();
});
const guideButtons = document.querySelectorAll("[data-guide]");
const guides = {
  agent: ["/api/guide/agent", "AGENT-INSTRUCTIONS.md"],
  server: ["/api/guide/server", "SERVER.md"],
  dashboard: ["/api/guide/dashboard", "DASHBOARD.md"],
  readme: ["/api/readme", "README.txt"],
  support: ["/api/guide/support", "SUPPORT.md"],
  performance: ["/api/guide/performance", "PERFORMANCE.md"],
  troubleshooting: ["/api/guide/troubleshooting", "TROUBLESHOOTING.md"],
  nemochonk: ["/api/guide/nemochonk", "NEMOCHONK.md"],
  loop: ["/api/guide/loop", "LOOP.md"],
  "hc-cascade": ["/api/guide/hc-cascade", "HC-CASCADE.md"],
  preview: ["/api/guide/preview", "PREVIEW.md"],
  memory: ["/api/guide/memory", "MEMORY.md"],
  reference: ["/api/guide/reference", "REFERENCE.md"],
  service: ["/api/guide/service", "SERVICE.md"],
  "support-uploads": ["/api/guide/support-uploads", "SUPPORT-UPLOADS.md"],
  "terms-of-use": ["/api/guide/terms-of-use", "TERMS-OF-USE.md"],
};
let guideRequest = 0;
function resetHelp() {
  ++guideRequest;
  for (const button of guideButtons) button.setAttribute("aria-expanded", "false");
  for (const topic of $("help-tools").querySelectorAll("details")) topic.open = false;
  $("guide-document").hidden = true;
  $("guide-error").textContent = "";
  $("guide-text").replaceChildren();
  $("help").scrollTop = 0;
}
$("help").addEventListener("close", () => {
  if (!$("help").open) resetHelp();
});

function localGuideLink(parent, label, address, current) {
  if (/^https?:\/\/(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?(?:[/?#]|$)/i.test(address)) {
    append(parent, "code", label === address ? address : label + " (" + address + ")");
    return true;
  }
  const [path, fragment] = address.split("#", 2);
  const file = path.replace(/^https:\/\/github\.com\/adamczhang\/Brilliance\/blob\/main\//i, "")
    .replace(/^(?:\.\.?\/|docs\/|win\/)+/i, "");
  const key = !path && fragment ? current :
    Object.keys(guides).find((id) => guides[id][1].toLowerCase() === file.toLowerCase());
  if (!key) return false;
  const control = append(parent, "a", label);
  control.href = `#${fragment || "guide-document-title"}`;
  control.addEventListener("click", (event) => { event.preventDefault(); void openGuide(key, fragment); });
  return true;
}

async function openGuide(key, fragment, button) {
  const request = ++guideRequest;
  const doc = $("guide-document");
  const close = button?.getAttribute("aria-expanded") === "true";
  for (const other of guideButtons) other.setAttribute("aria-expanded", "false");
  doc.hidden = true;
  $("guide-error").textContent = "";
  if (close) return;
  const [route, title] = guides[key];
  try {
    const content = await (await api(route)).text();
    if (guideRequest !== request) return;
    const body = $("guide-text");
    renderMarkdown(body, content, (parent, label, address) => localGuideLink(parent, label, address, key));
    body.querySelectorAll("h1, h2, h3, h4, h5, h6").forEach(brandHeading);
    $("guide-document-title").textContent = title;
    doc.hidden = false;
    // A link inside a document can open another guide or jump within this one.
    // Only a direct button click toggles it closed, but both routes expand it.
    const active = button || [...guideButtons].find(control => control.dataset.guide === key);
    active?.setAttribute("aria-expanded", "true");
    $("guide-name").textContent = active?.textContent || "Guide";
    const anchor = fragment && [...body.querySelectorAll("[data-section]")].find((node) => node.dataset.section === fragment);
    const focus = anchor || $("guide-document-title");
    focus.tabIndex = -1;
    focus.focus();
  } catch (error) {
    if (guideRequest === request) $("guide-error").textContent = error.message;
  }
}
for (const button of guideButtons) {
  button.addEventListener("click", () => void openGuide(button.dataset.guide, "", button));
}
void preferences.then((saved) => {
  if (saved) {
    const value = saved.preferences?.theme;
    savedTheme = ["system", "dark", "light"].includes(value) ? value : "dark";
    applyTheme(savedTheme);
  }
});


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
    complete: `${scanScopes[scan.scope] || "Scan complete"} · Found ${models} in ${folders}.`,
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
// Explorer's Copy as path adds a matched pair of double quotes.
const cleanPath = raw => raw.trim().replace(/^"([^"]*)"$/, "$1");
const folderLines = id => $(id).value.split(/\r?\n/).map(cleanPath).filter(Boolean);
const scanFolders = () => folderLines("scan-folders");
let savedScanFolders = [];
// The opener's page must still be the one showing when the reads finish. Otherwise the dialog
const scanOpenerShown = (route) => route === navigation && !$("scan-settings-open").closest(".view").hidden;
async function openScanSettings(folder = "") {
  const opener = $("scan-settings-open");
  if (opener.disabled) return;
  const route = navigation;
  opener.disabled = true;
  showError($("scan-error"), "");
  try {
    const saved = (await json("/api/preferences")).preferences.model_scan;
    const roots = state.catalog?.roots ?? (await json("/api/scan-roots")).roots;
    if (!scanOpenerShown(route) || scanSettings.open) return;
    const known = roots.filter((path) => !/^[a-z]:[\\/]$/i.test(path));
    $("scan-known-folders").textContent = known.join(" · ") || "No known model folders were found. Choose a folder to scan.";
    savedScanFolders = saved.folders || [];
    const folders = new Set(savedScanFolders);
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
  // A dialog already open when the user leaves Models closes with it.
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
  const exclude = folderLines("scan-exclusions");
  try {
    await json("/api/model-scan/settings", { scope, folders: scope === "folders" ? scanFolders() : savedScanFolders, exclude });
    scanSettings.close();
    if (event.submitter?.value === "scan") {
      setFilter("local");
      await scanAction("start", { scope });
    }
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
  // Two pins can share a filename. Only trust a revision-sensitive match from the scan.
  const matches = state.catalog.profiles.filter((item) => !item.pipeline && !item.revision_sensitive && !item.stream_base && !item.opt_in &&
    filename(item.entries[0].configured || "") === filename(entry.name));
  const preferred = state.catalog.preferred_profiles?.[filename(entry.name)];
  const match = (file && localMatch(file)) || matches.find(item => item.profile === preferred) ||
    matches.find((item) => item.recommended) || matches[0];
  const profile = match?.profile || state.catalog.native_profile?.profile;
  state.browsed = { ...entry, profile: match?.profile };
  $("model-search").value = "";
  chooseLocalFile(file || state.browsed, profile || "");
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

export function chooseWorkingFolder(folder, onChoose, title) {
  openPicker(folder, onChoose, null, title);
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
  // A provider and its fixed extensions are already described above. Older
  // engines only know about patches, so keep their original controls intact.
  if (providerNames.has(info.provider) && !info.required &&
      (info.fixed || (!info.choices.length && !info.off_warning))) {
    picker.hidden = true;
    plugin.disabled = true;
    return;
  }
  // Provider-aware engines already resolve the profile automatically. Older
  // versions distinguish an explicit Auto from the empty, inherited value.
  if (info.fixed) {
    append(plugin, "option", info.choices[0].label).value = "";
    return;
  }
  const choices = [...(info.provider || info.choices.length > 1 ? [] : [{ id: "auto", label: "Auto" }]),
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

function validateLocalFile(restorePatch = "", onValid) {
  clearAttempt();
  clearTimeout(fileTimer);
  const request = ++fileCheck;
  const item = selected();
  const manual = localFile.value.trim();
  const path = item && !item.pipeline && (manual || item.entries[0].detected);
  pendingVariantPatch = path ? restorePatch : "";
  verifiedFile = resolvedFile = fileError = "";
  verifiedBytes = undefined;
  setPatchChoices(null);
  updateSelection();
  if (!path) return;
  const profile = encodeURIComponent(item.profile);
  const key = pathKey(path);
  const preset = pathKey(state.localChoice) === key && state.catalog.local_models?.some(f => pathKey(f.path) === key) ?
    `&preset=${profile}` : "";
  fileTimer = setTimeout(async () => {
    try {
      const file = await json(`/api/model-file?path=${encodeURIComponent(path)}&plugins_for=${profile}${preset}`);
      if (request !== fileCheck) return;
      const info = Array.isArray(file.plugins?.choices) ? file.plugins : null;
      if (!info && state.catalog.native_profile) throw new Error("Could not check the model provider.");
      setPatchChoices(info);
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
      onValid?.(path);
    } catch (error) {
      if (request !== fileCheck) return;
      setPatchChoices(null);
      fileError = errorText(error);
    }
    pendingVariantPatch = "";
    updateSelection();
  }, 180);
}

let reviewedDownload;
let queuedSwitch;

export function benchmarkSelection() {
  const item = visibleSelection();
  const path = localFile.value.trim() || item?.entries[0].detected;
  if (!item || item.pipeline || item.entries.length !== 1 || item.entries[0].capability ||
      !path || verifiedFile !== path || needsPatch() || !plugins) return null;
  const options = estimateInputs(launchOptions());
  return { ...options, model_path: path, gpus: gpusOf(item) };
}

function launchOptions() {
  return {
    profile: state.profile, model_path: localFile.value.trim(),
    ...(plugin.value ? { plugin: plugin.value } : {}),
    buses: $("buses").value, context: $("context").value === "" ? null : $("context").valueAsNumber,
    parallel: $("parallel").value === "" ? null : $("parallel").valueAsNumber,
    engine_port: $("engine-port").value === "" ? null : $("engine-port").valueAsNumber,
    drafting: $("drafting").value,
    ...(swaKvEligible() && $("swa-kv").checked ? { swa_kv: true } : {}),
    api: $("api-mode").checked,
    api_auth: $("api-mode").checked ? $("api-auth").value.trim() : "",
  };
}

// The launch options the memory estimate reads. Its cache key and its request both use this.
const estimateInputs = ({ profile, model_path, buses, context, parallel, drafting, plugin, swa_kv }) =>
  ({ profile, model_path, buses, context, parallel, drafting, ...providerConstraint(plugins), ...(plugin ? { plugin } : {}),
     ...(swa_kv ? { swa_kv: true } : {}) });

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
    const usesTier = (key) => reply?.facts?.ranks.some((rank) => rank.planned &&
      (rank.units?.[key] > 0 || rank.bytes?.[key] > 0));
    const hint = $("estimate-streaming");
    hint.textContent = usesTier("drive") ?
      "Reading experts from the model file can slow each token. Try a shorter context or fewer parallel requests, then estimate again." :
      usesTier("ram") ? "Experts in ordinary RAM pass through pinned memory. Check the startup log after use for actual transfers." :
      usesTier("pool") ? "The GPU can read pinned experts over PCIe. Speed depends on the link." : "";
    hint.hidden = !hint.textContent;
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
  if (engineDisconnected()) {
    blocked = engineRequired;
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
    blocked = "Use the detected file or choose a scanned model under Installed to estimate.";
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
  const verified_id = state.verified?.id;
  if (!verified_id || $("review-download").disabled || state.verified.download_profile !== item?.profile ||
      !$("launch").reportValidity()) return;
  const options = launchOptions();
  const current = () => route === navigation && !$("models").hidden && visibleSelection() &&
    verified_id === state.verified?.id &&
    JSON.stringify(options) === JSON.stringify(launchOptions()) &&
    (folder === null || ($("download").open && $("download-destination").value.trim() === folder));
  state.busy = true;
  updateButtons();
  try {
    if (folder !== null) {
      $("check-destination").disabled = $("browse-destination").disabled = true;
      $("download-space").textContent = "Checking folder and file sizes…";
    }
    const request = { ...options, verified_id };
    if (folder !== null) request.download_dir = folder;
    const review = await json("/api/download-review", request, 22_000);
    if (!current()) return;
    $("download-files").replaceChildren();
    for (const source of review.files) {
      const row = append($("download-files"), "li", "");
      link(row, source.file || `${source.kind} files`, source.url);
      append(row, "span", ` · ${source.repo} @ ${source.revision} · ${source.bytes == null ? "Size unavailable" : fileSize(source.bytes)}`);
    }
    showNote($("download-note"), item.note);
    $("download-title").textContent = "Review download for " + displayTitle(item);
    $("confirm-download").textContent = review.files.length ? "Download and load" : "Load without downloading";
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
    const fit = item.fit;
    $("download-fit").hidden = !fit;
    if (fit) {
      $("download-fit").textContent = `${fitText[fit.state] || fitText.unknown}${fit.reason ? `: ${fit.reason}` : "."} ` +
        "This is a hint from the GPUs and memory this PC reports, not a promise.";
      $("download-fit").classList.toggle("error", fit.state === "short");
    }
    reviewedDownload = { ...request, download_dir: review.destination, confirmation: review.confirmation };
    if (!$("download").open) $("download").showModal();
  } catch (error) {
    if (current()) showError($("download").open ? $("download-space") : startup, errorText(error));
  } finally {
    $("check-destination").disabled = $("browse-destination").disabled = false;
    state.busy = false;
    updateButtons();
  }
}

async function launch(download = false) {
  const status = state.status;
  const item = visibleSelection();
  if (!item || state.busy || (download ? $("confirm-download").disabled : $("start").disabled) ||
      !$("launch").reportValidity()) return;
  if (download && reviewedDownload?.verified_id !== state.verified?.id) return;
  const options = download ? reviewedDownload : { ...launchOptions(), ...providerConstraint(plugins) };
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
      if (download) $("download").close();
    } else {
      await json("/api/switch-check", { ...options, expected_generation: status.generation }, 30_000);
      // A late validation of a previous draft must never authorize stopping the live model.
      if (!unchanged() || engineDisconnected()) return;
      const previous = { ...activeSettings(status), profile: status.active.profile,
        model_path: status.active.model_path, plugin: status.active.plugin };
      const stopped = await json("/api/stop", { expected_generation: status.generation, switching: true });
      previousSetup = previous.model_path && previous.plugin ? previous : null;
      switching = true;
      queuedSwitch = { options, generation: stopped.generation, title: displayTitle(item) };
      runningNotice(`Switching to ${displayTitle(item)} after the current model stops.`);
    }
    await refresh(true);
  } catch (error) {
    if ($("download").open) $("download").close();
    const message = status.active && !status.can_start ?
      `Couldn’t switch to ${displayTitle(item)}. ${errorText(error)}${state.status?.ready && state.status.generation === status.generation ?
        ` ${activeTitle(status)} is still running.` : ""}` : errorText(error);
    recordAttempt(displayTitle(item), message, unchanged());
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
  const canSwitch = status.generation === pending.generation && status.stage === "idle" && status.can_start && !engineDisconnected();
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
  $("observed-resources").hidden = !(status.active || status.memory || status.adapters?.length);
  $("observed-resources-title").textContent = status.active ? "Server resources" : "This PC";
  $("resources").replaceChildren();
  if (status.memory) {
    const { total, available } = status.memory;
    resource("System RAM", `${gib(total - available)} used`, `${gib(available)} available of ${gib(total)}`, (total - available) / total);
  }
  for (const card of status.cards || []) {
    const detail = [card.power_w != null ? `${Math.round(card.power_w)} W` : "",
      card.temp_c != null ? `${Math.round(card.temp_c)} °C` : "",
      card.busy != null ? `${Math.round(card.busy * 100)}% busy` : ""].filter(Boolean);
    const used = card.vram_bytes == null || card.free_bytes == null ? null : card.vram_bytes - card.free_bytes;
    if (used !== null) detail.unshift(`of ${gib(card.vram_bytes)} VRAM`);
    const name = gpuLabel(card, pciBus(card.bdf));
    resource(name, used === null ? "VRAM unavailable" : `${gib(used)} used`,
      detail.join(" · "), used === null ? null : used / card.vram_bytes);
  }
  if (!status.cards?.length) {
    for (const adapter of status.adapters || []) {
      resource(gpuLabel(adapter, adapter.bus, adapter.bytes), "Windows inventory", "", null);
    }
  }
  $("gpu-note").textContent = status.cards?.length ? "" : status.ready ?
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

let noticeTimeout;
function runningNotice(message, error = false) {
  clearTimeout(noticeTimeout);
  const output = $("running-message");
  output.hidden = !message;
  output.textContent = message;
  output.classList.toggle("error", error);
}

function displayMetrics(status) {
  const cards = status?.active?.devices || [];
  const busy = cards.filter(card => Number.isFinite(card.busy));
  const memory = cards.filter(card => Number.isFinite(card.vram_bytes) && Number.isFinite(card.free_bytes));
  const used = memory.reduce((sum, card) => sum + card.vram_bytes - card.free_bytes, 0);
  const context = status?.active?.limits?.max_model_len;
  const rate = status?.generation_tps;
  const metrics = [
    busy.length ? "GPU " + Math.round(100 * busy.reduce((sum, card) => sum + card.busy, 0) / busy.length) + "%" : "",
    memory.length ? gib(used) + " VRAM used" : "",
    context ? context.toLocaleString() + " context" : "",
    Number.isFinite(rate) ? rate.toFixed(1) + " tok/s" : "",
  ];
  $("server-metrics").textContent = metrics.filter(Boolean).join(" · ");
  const name = activeTitle(status) || "Brilliance Server";
  if ($("server-name").textContent !== name) $("server-name").textContent = name;
  $("server-name").title = name;
}

function displayRunningServer(status, phase) {
  const active = status?.active;
  const title = activeTitle(status);
  displayMetrics(status);
  // The model's name and state; the served model ID and profile are the line's tooltip.
  const managed = status?.ready && !status.observe;
  const file = active?.model_path?.split(/[\\/]/).at(-1) || (managed ? "File unknown" : "");
  const provider = providerNames.get(active?.provider);
  const patch = provider && (providerNames.has(active.plugin) || ["auto", "off"].includes(active.plugin)) ? "" :
    active?.plugin ? `Patch ${active.plugin}` : managed && !provider ? "Patch unknown" : "";
  $("running-identity").textContent = active ? [title || "Model server", phase, file,
    status.client_api ? `Port ${active.port}` : "", provider, patch].filter(Boolean).join(" · ") : phase;
  $("running-identity").title = active ? [active.model && `Model ID ${active.model}`,
    active.profile && profileIdentity(active.profile, !status.observe && profileByName(active.profile)?.display?.canonical),
    active.model_path].filter(Boolean).join(" · ") : "";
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
    const held = active.model_vram?.[String(card.card)];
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
  $("offline-message").hidden = true;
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
  const selectedReady = status.selected_ready ?? status.ready;
  if (selectedReady && !queuedSwitch) previousSetup = null;
  displayRunningServer(status, phases[status.stage] || "Unavailable");
  $("engine-port").placeholder = status.engine_port || "Launcher default";
  $("connection-dot").classList.toggle("ready", selectedReady);
  $("connection-dot").classList.toggle("working", ["launching", "downloading", "starting", "loading", "stopping"].includes(status.stage));
  const shown = statusMessage(status);
  if (!previous || shown !== statusMessage(previous) || status.stage !== previous.stage) {
    const stopped = status.stage === "idle" && shown === "Model stopped.";
    if (status.stage === "failed" && shown) {
      const name = status.profile || status.active?.profile;
      // The engine can exit before the catalog arrives, or after the user has edited
      // another file. Keep process failures on the server, independent of the draft.
      const preset = !status.observe && profileByName(name);
      const title = preset ? displayTitle(preset) : name || "Model";
      recordAttempt(title, shown, false);
      runningNotice(name ? `${title} · ${shown}` : shown, true);
      showError(startup, "");
    } else {
      showError(startup, stopped ? "" : shown);
      if (stopped) {
        runningNotice(shown);
        noticeTimeout = setTimeout(() => runningNotice(""), 6000);
      }
      startup.classList.toggle("error", failed);
    }
    displayEngineMessage(stopped ? "" : shown, failed);
  }
  displayLoad(status);
  $("client-api").hidden = !status.client_api;
  $("client-base-url").textContent = status.client_api?.base_url || "";
  $("client-model-id").textContent = status.client_api?.model || "";
  const versions = [status.desktop_version && "Desktop " + status.desktop_version,
    status.engine_version && "Engine " + status.engine_version].filter(Boolean).join(" · ");
  $("app-versions").textContent = versions;
  $("app-versions").hidden = !versions;
  const installation = status.engine?.connected && status.engine.root;
  $("connected-version").hidden = !versions && !installation;
  $("connected-version").textContent = [versions, installation].filter(Boolean).join(" · ");
  displayObservedResources(status);
  updateBusChoices();
  $("log-section").hidden = !(status.has_log ?? status.log);
  const streaming = (status.expert_streaming || []).join("\n");
  $("expert-streaming").hidden = !streaming;
  if ($("expert-figures").textContent !== streaming) $("expert-figures").textContent = streaming;
  const logText = status.log || (status.has_log && $("log-section").open ? "Loading startup log…" : "");
  if ($("log").textContent !== logText) $("log").textContent = logText;
  $("log-source").textContent = [status.log_truncated && "Showing the last 10 KB", status.log_path].filter(Boolean).join(" · ");
  copyLog.disabled = !status.log;
  // Refresh provisional estimates only when the server reports a change.
  if (status.memory_reading && status.memory_reading !== previous?.memory_reading) {
    ++memoryRevision;
    if (state.catalog && !catalogRequest && status.memory_reading !== state.catalog.memory_reading) {
      void loadCatalog();
    }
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
  return cause ? `Loading failed. ${cause.summary} ${cause.next} Open Server details for the startup log.` :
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
function missingCompanions(item) {
  return (item?.missing_companions || []).filter((file) => $("drafting").value !== "off" || file.kind !== "draft");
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
      $("load-progress").hidden = true;
      const saved = await preferences;
      const warning = saved?.desktop ? "Brilliance Desktop is reconnecting. If it stays offline, close and reopen the app." :
        "The local companion is offline. Restart it, then reopen this page.";
      $("offline-message").textContent = warning;
      $("offline-message").hidden = false;
      displayEngineMessage("", false);
      document.dispatchEvent(new CustomEvent("brilliance:status", { detail: { ready: false, models: [] } }));
      updateButtons();
    } finally {
      pendingRefresh = null;
      schedulePoll();
    }
  })();
  return pendingRefresh;
}


localFile.addEventListener("input", () => {
  const manual = cleanPath(localFile.value);
  if (manual !== localFile.value.trim()) localFile.value = manual;
  const commit = path => {
    state.localChoice = path;
    state.verified = null;
    state.filter = "local";
    state.detailFile = state.browsed = path ? { path, name: path.split(/[\\/]/).at(-1), profile: state.profile } : null;
    $("model-search").value = "";
    renderCatalog();
  };
  // Disable the old launch immediately. Only add a path to Installed after the
  // debounced file check for this exact edit succeeds.
  if (!manual) commit(selected()?.entries[0].detected || "");
  validateLocalFile("", manual ? commit : null);
});
// A refused key reference stays on screen only until the user changes the API settings that fix it.
const KEY_REFUSAL = /API mode needs a user-managed key|API key file could not be read|The API key must be|Enter a key reference/;
function clearKeyRefusal() {
  if (startup.classList.contains("error") && KEY_REFUSAL.test(startup.textContent)) showError(startup, "");
}
$("api-mode").addEventListener("change", () => { $("api-auth-fields").hidden = !$("api-mode").checked; clearKeyRefusal(); });
$("api-auth").addEventListener("input", clearKeyRefusal);
$("buses").addEventListener("input", () => { updateBusChoices(); updateButtons(); });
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
  ++fileCheck;
  updatePatchStatus();
});
$("launch").addEventListener("input", () => { clearAttempt(); updateButtons(); });
$("reset-preset").addEventListener("click", () => {
  plugin.value = "";
  updatePatchStatus();
  applySettings();
  if (needsPatch()) { $("patch-picker").open = true; plugin.focus(); }
});
$("discard-settings").addEventListener("click", () => {
  const settings = activeSettings(state.status);
  if (settings) {
    // A page reload cannot recover the previous key reference. Keep the user's new input.
    if (settings.custom_key && !settings.api_auth) settings.api_auth = $("api-auth").value;
    applySettings(settings);
  }
});
$("recover-previous").addEventListener("click", () => {
  const previous = previousSetup;
  if (!previous || !profileByName(previous.profile) || !state.status?.can_start) return;
  $("model-search").value = "";
  state.browsed = { path: previous.model_path, name: previous.model_path.split(/[\\/]/).at(-1), profile: previous.profile };
  chooseLocalFile(state.browsed, previous.profile);
  setFilter("local");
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
for (const id of ["verified-cards", "verified-check"]) $(id).addEventListener("change", renderCatalog);
for (const filter of catalogFilters) filter.addEventListener("click", () => setFilter(filter.dataset.filter));
$("native-file").addEventListener("click", () => openPicker($("folder").value));
$("models-back").addEventListener("click", () => showLibrary());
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
$("check-destination").addEventListener("click", () => {
  const field = $("download-destination");
  field.value = cleanPath(field.value);
  void reviewDownload(field.value);
});
$("browse-destination").addEventListener("click", () => {
  const destination = $("download-destination");
  openPicker(cleanPath(destination.value), (folder) => {
    destination.value = folder;
    reviewedDownload = undefined;
    void reviewDownload(folder);
  }, null, "Choose a download folder");
});
$("close-download").addEventListener("click", () => $("download").close());
$("download").addEventListener("close", () => {
  reviewedDownload = undefined;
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

copyButton($("log-actions"), "Copy log", () => $("log").textContent);
const copyLog = $("log-actions").querySelector("button");
for (const code of document.querySelectorAll("#help-tools code")) {
  if (/^\.\\.*\s/.test(code.textContent)) copyButton(code.parentElement, "Copy command", () => code.textContent);
}
function monitorFeedback(message = "", error = false) {
  const output = $("monitor-feedback");
  output.classList.toggle("error", error);
  output.textContent = message;
}
$("running-model").addEventListener("close", () => {
  monitorFeedback();
  if (document.activeElement === document.body && $("server-details").getClientRects().length) {
    $("server-details").focus({ preventScroll: true });
  }
});
$("open-monitor").addEventListener("click", async () => {
  const status = state.status;
  if (!status?.active?.monitor) return;
  $("monitor-access").open = true;
  monitorFeedback();
  try {
    await json("/api/live-monitor", { action: "open", generation: status.generation });
  } catch (error) {
    monitorFeedback(errorText(error), true);
  }
});

$("copy-monitor-key").addEventListener("click", async () => {
  const generation = state.status?.generation;
  try {
    const { key } = await json("/api/live-monitor", { action: "copy-key", generation });
    await navigator.clipboard.writeText(key);
    monitorFeedback("API key copied. Paste it into the Fleet prompt.");
  } catch (error) {
    monitorFeedback(errorText(error), true);
  }
});

void loadVerifiedModels();
void loadCatalog();
void refresh();
$("log-section").addEventListener("toggle", () => {
  if ($("log-section").open) {
    $("expert-streaming").hidden = true;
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
  }, stable && !queuedSwitch && !$("log-section").open ? 5000 : 2000);
}
