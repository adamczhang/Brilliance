import { api, benchmarkSelection, chooseModelFile, fillPatchPicker, gpuLabel, gpusOf, json,
  libraryFiles, needsPatch, showPatchStatus } from "./dashboard.js";

const $ = (id) => document.getElementById(id);
const profile = $("bench-profile");
const local = $("bench-local");
const model = $("bench-model");
const customFile = new Option();
const buses = $("bench-buses");
const cards = $("bench-cards");
let gpuIssue = "";
let profiles = [];
let files = [];
const plugin = $("bench-plugin");
const picker = $("bench-patch-picker");
const patchStatus = $("bench-patch-status");
let patchInfo;
let patchTimer;
let patchRequest = 0;
let patchKey;
let importedPatch;
const states = {
  submitting: "Submitting", held: "Waiting for manager approval", queued: "Waiting for a solo window",
  starting: "Loading model", running: "Measuring", draining: "Stopping model", lingering: "Waiting for processes",
  cancelling: "Cancelling", cancelled: "Cancelled", failed: "Failed", done: "Complete",
};
const active = new Set(["submitting", "held", "queued", "starting", "running", "draining", "lingering", "cancelling"]);
let selected;
let rows = [];
let catalog;
let timer;
let refreshSerial = 0;
let actionInProgress = false;
let lastList = "";
let shownResult;
let resultRequest = 0;
let availability;
let engineOwned = false;

function node(parent, tag, label) {
  const element = document.createElement(tag);
  if (label !== undefined) element.textContent = label;
  parent.append(element);
  return element;
}

function error(message) {
  $("bench-error").textContent = message;
  $("bench-error").hidden = !message;
}

function selectedProfile() {
  return profiles.find((item) => item.profile === profile.value);
}

function modelPath() {
  return model.value.trim() || selectedProfile()?.entries[0]?.detected || "";
}

function updatePatch() {
  showPatchStatus(plugin, patchStatus, patchInfo, "running BetterBench");
  $("bench-patch-summary").textContent = plugin.selectedOptions[0]?.textContent || "";
  if (needsPatch(plugin, patchInfo) || ((plugin.value || patchInfo?.selected) === "off" && patchInfo?.off_warning)) {
    picker.open = true;
  }
  controls();
}

function checkPatches(override) {
  const path = modelPath();
  const key = JSON.stringify([profile.value, path]);
  if (key === patchKey && patchInfo && override === undefined) return;
  if (key !== patchKey || override !== undefined) importedPatch = override;
  patchKey = key;
  const request = ++patchRequest;
  clearTimeout(patchTimer);
  patchInfo = null;
  fillPatchPicker(plugin, picker, patchStatus, null);
  picker.open = false;
  controls();
  if (!profile.value || !path || location.hash !== "#benchmarks") return;
  picker.hidden = false;
  $("bench-patch-summary").textContent = "Checking…";
  const query = new URLSearchParams({ path, plugins_for: profile.value });
  if (model.value.trim() && catalog.local_models?.some(file => file.path === path)) query.set("preset", profile.value);
  patchTimer = setTimeout(async () => {
    try {
      const file = await json(`/api/model-file?${query}`);
      if (request !== patchRequest) return;
      if (!file.plugins) throw new Error("Could not check model patches.");
      patchInfo = file.plugins;
      fillPatchPicker(plugin, picker, patchStatus, patchInfo);
      if (importedPatch) {
        plugin.value = importedPatch;
        // Never silently fall back to the profile if the copied patch is no longer available.
        if (!plugin.value) {
          patchInfo = { ...patchInfo, required: true, reason: "The patch selected in Models is unavailable." };
          fillPatchPicker(plugin, picker, patchStatus, patchInfo);
        }
      }
      importedPatch = undefined;
      updatePatch();
    } catch (failure) {
      if (request !== patchRequest) return;
      patchInfo = null;
      $("bench-patch-summary").textContent = "Check failed";
      picker.open = true;
      patchStatus.textContent = failure.message;
      controls();
    }
  }, 180);
}

const basename = path => path.split(/[\\/]/).at(-1);

function showProfile(override) {
  const item = selectedProfile();
  const found = item?.entries[0]?.detected;
  const manual = model.value.trim();
  customFile.remove();
  local.options[0].textContent = found ? `${basename(found)} · Profile default` : "Choose a local file…";
  local.value = manual;
  if (manual && !local.value) {
    customFile.textContent = basename(manual) || manual;
    customFile.value = manual;
    local.add(customFile);
    local.value = manual;
  }
  local.title = modelPath();
  model.placeholder = found || "Paste a local .rad path";
  model.required = Boolean(profile.value && !found);
  $("bench-model-status").textContent = modelPath();
  $("bench-profile-hint").textContent = manual && item && manual !== found && item !== catalog.native_profile
    ? "Check that the profile fits this file. A filename alone cannot confirm compatibility." : "";
  updateGpus();
  checkPatches(override);
}

function loadProfiles(data) {
  const old = profile.value;
  catalog = data;
  profiles = catalog.profiles.filter((item) => !item.pipeline && item.entries.length === 1
    && !item.entries[0].capability).sort((a, b) =>
    Number(Boolean(b.entries[0].detected)) - Number(Boolean(a.entries[0].detected)) ||
    (a.download_gib ?? Infinity) - (b.download_gib ?? Infinity));
  if (catalog.native_profile) profiles.push(catalog.native_profile);
  profile.replaceChildren(new Option("Choose a profile", ""));
  for (const item of profiles) {
    if (item === catalog.native_profile) {
      profile.add(new Option("No preset · 1 GPU", item.profile));
      continue;
    }
    // A custom profile can share both its title and GPU count with a shipped preset.
    const tp = gpusOf(item);
    const shared = profiles.some((other) => other !== item && other.title === item.title);
    const label = shared ? `${item.title} (${tp} GPU${tp === 1 ? "" : "s"})` : item.title;
    const custom = item.profile.startsWith("custom/");
    profile.add(new Option(custom ? `Custom · ${item.profile.slice(7)} · ${label}` : label, item.profile));
  }
  const defaultName = profiles.find((item) => item.profile === catalog.default_profile && item.entries[0].detected);
  profile.value = profiles.some((item) => item.profile === old) ? old : model.value ? "" :
    defaultName?.profile || profiles.find((item) => item.entries[0].detected)?.profile || "";
  if (location.hash === "#benchmarks") loadFiles();
}

function loadFiles() {
  local.replaceChildren(new Option("", ""));
  // The standalone catalog request can finish before Models has initialized its library.
  files = libraryFiles();
  if (!files.length) files = catalog.local_models || [];
  const names = new Map();
  for (const file of files) {
    const name = file.name.toLowerCase();
    names.set(name, (names.get(name) || 0) + 1);
  }
  const choices = document.createDocumentFragment();
  for (const file of files) {
    const duplicate = names.get(file.name.toLowerCase()) > 1;
    choices.append(new Option(duplicate ? `${file.name} · ${file.path}` : file.name, file.path));
  }
  local.append(choices);
  showProfile();
}

// A pasted order and the buttons edit the same value. Keep the raw input untouched until a card is toggled.
function pickedBuses() {
  return buses.value.trim() ? buses.value.split(",").map(bus => bus.trim()).map(bus =>
    /^(?:[0-9]{1,3}|0x[0-9a-fA-F]{1,2})$/.test(bus) ? Number(bus) : NaN) : [];
}

function updateGpus() {
  const picked = pickedBuses();
  const needed = gpusOf(selectedProfile());
  const count = `${needed} GPU${needed === 1 ? "" : "s"}`;
  const invalid = picked.some(bus => !Number.isInteger(bus) || bus > 255) || new Set(picked).size !== picked.length;
  gpuIssue = invalid ? "Enter distinct PCI buses from 0 to 255 in Manual PCI order." :
    profile.value && (picked.length || buses.required) && picked.length !== needed ? `Choose ${count} in order.` : "";
  buses.setCustomValidity(gpuIssue);
  const summary = invalid ? "Check manual order" : picked.length ? `Bus ${picked.join(" → ")}` :
    !profile.value ? "Choose a profile first" : buses.required ? `Choose ${count}` : `Automatic · ${count}`;
  if ($("bench-gpu-summary").textContent !== summary) $("bench-gpu-summary").textContent = summary;
  const discrete = [...cards.children].filter(button => button.dataset.integrated !== "true");
  const unverified = picked.some(bus => discrete.filter(button => Number(button.dataset.bus) === bus).length !== 1);
  $("bench-gpu-hint").textContent = (gpuIssue && !invalid && !discrete.length ? `${gpuIssue} Use Manual PCI order.` : gpuIssue) ||
    (unverified ? "Windows cannot confirm a unique discrete GPU for each selected bus. Check the order." :
      !discrete.length ? "No discrete GPUs detected. You can enter PCI buses manually." :
      buses.required ? "Select cards in run order." : "Select cards in run order or leave all unselected for automatic placement.");
  $("bench-clear-gpus").disabled = !picked.length;
  for (const button of cards.children) {
    const index = picked.indexOf(Number(button.dataset.bus));
    button.setAttribute("aria-pressed", String(index >= 0));
    button.disabled = invalid || (button.dataset.integrated === "true" && index < 0);
    button.textContent = (index >= 0 ? `${index + 1}. ` : "") + button.title;
  }
}

function showCards(adapters) {
  const fingerprint = JSON.stringify(adapters);
  if (cards.dataset.devices === fingerprint) return;
  cards.dataset.devices = fingerprint;
  cards.replaceChildren();
  for (const card of adapters) {
    const button = node(cards, "button");
    button.type = "button";
    button.className = "secondary";
    button.title = gpuLabel(card, card.bus, card.bytes);
    button.dataset.bus = card.bus;
    button.dataset.integrated = Boolean(card.integrated);
    button.addEventListener("click", () => {
      const picked = pickedBuses();
      const bus = Number(card.bus);
      buses.value = (picked.includes(bus) ? picked.filter(id => id !== bus) : [...picked, bus]).join(",");
      updateGpus();
      controls();
    });
  }
  updateGpus();
}

function summarizeOptions() {
  const context = $("bench-context").value;
  const parallel = $("bench-parallel").value;
  const ram = $("bench-ram").value;
  const minutes = $("bench-minutes").value;
  $("bench-options-summary").textContent = [context && `${context} tokens`, parallel && `${parallel} parallel`,
    buses.required && ram && `${ram} GiB RAM`, buses.required && minutes && `${minutes} min`].filter(Boolean).join(" · ");
}

function number(value) {
  return Number.isFinite(value) ? new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 }).format(value) : "—";
}

function table(parent, title, headers, rows) {
  if (!rows.length) return;
  node(parent, "h4", title);
  const outside = node(parent, "div");
  outside.className = "scroll-table";
  const table = node(outside, "table");
  table.className = "bench-table";
  const heading = node(node(table, "thead"), "tr");
  for (const header of headers) node(heading, "th", header).scope = "col";
  const body = node(table, "tbody");
  for (const row of rows) {
    const line = node(body, "tr");
    for (const cell of row) node(line, "td", cell);
  }
}

async function showResult(run) {
  const output = $("bench-results");
  if (!run.has_result) {
    ++resultRequest;
    shownResult = undefined;
    output.replaceChildren();
    return;
  }
  if (shownResult === run.id) return;
  const request = ++resultRequest;
  shownResult = run.id;
  output.replaceChildren();
  try {
    const result = await json(`/api/benchmarks/result?id=${run.id}`);
    if (request !== resultRequest || shownResult !== run.id) return;
    if (result.betterbench_version) node(output, "p", `BetterBench ${result.betterbench_version}`).className = "hint";
    const host = Object.entries(result.hardware || {}).filter(([, value]) => value).map(([label, value]) => `${label}: ${value}`);
    if (host.length) node(output, "p", `Benchmark client: ${host.join(" · ")}`).className = "hint";
    if (result.combined?.decode != null) {
      node(output, "p", `Combined decode: ${number(result.combined.decode)} tok/s · median TTFT ${number(result.combined.ttft_p50)} ms`);
    }
    table(output, "Decode", ["Category", "Median tok/s", "Median TTFT (ms)"],
      result.decode.map(row => [row.category, number(row.decode_med), number(row.ttft_p50)]));
    table(output, "Stream updates for categories with bursts", ["Category", "Tokens/update", "Median gap (ms)", "P99 gap (ms)"],
      result.decode.filter(row => row.batched).map(row => [
        row.category, number(row.tok_per_update), number(row.update_p50), row.tail_ok ? number(row.update_p99) : "—",
      ]));
    table(output, "Prefill", ["Prompt tokens", "Median tok/s", "Median TTFT (ms)"],
      result.prefill.map(row => [number(row.target_depth), row.skipped ? "Skipped" : number(row.pp_med), number(row.ttft_p50)]));
    table(output, "Concurrency", ["Parallel requests", "Aggregate tok/s", "Median TTFT (ms)"],
      result.concurrency.map(row => [number(row.level), number(row.aggregate_tps), number(row.ttft_p50)]));
  } catch (failure) {
    if (request === resultRequest && shownResult === run.id) {
      shownResult = undefined;
      node(output, "p", failure.message).className = "error";
    }
  }
}

function showRun() {
  for (const row of $("bench-runs").querySelectorAll("button")) {
    row.setAttribute("aria-pressed", String(row.dataset.run === selected));
  }
  const detail = rows.find((run) => run.id === selected);
  $("bench-detail").hidden = !detail;
  if (!detail) return;
  $("bench-run-profile").textContent = detail.model || detail.profile;
  $("bench-run-state").textContent = detail.message || states[detail.phase] || detail.phase;
  $("bench-run-state").classList.toggle("error", detail.phase === "failed");
  $("bench-job").textContent = [detail.job, detail.created && (detail.quick ? "Quick" : "Standard"), detail.buses && `PCI ${detail.buses}`,
    detail.phases.join(", ")].filter(Boolean).join(" · ");
  $("bench-cancel").hidden = !detail.can_cancel;
  $("bench-save-report").hidden = $("bench-save-data").hidden = !detail.has_result;
  void showResult(detail);
}

function setupIssue() {
  if (!profile.value) return "Choose a model profile.";
  if (!modelPath()) return "Choose a local .rad file.";
  if (!patchInfo) return patchStatus.textContent || "Checking model patches…";
  if (needsPatch(plugin, patchInfo)) return patchStatus.textContent || "Choose a model patch.";
  if (gpuIssue) return gpuIssue;
  if (!$("bench-phases").querySelector(":checked")) return "Choose at least one phase.";
  if (rows.some(run => active.has(run.phase))) return "Finish or cancel the current benchmark first.";
  return "";
}

function controls() {
  if (location.hash !== "#benchmarks") return;
  const source = benchmarkSelection();
  $("bench-use-models").hidden = !source || !profiles.some(item => item.profile === source.profile);
  const issue = setupIssue();
  // Point to the inline explanation while it is visible. Repeat it by the action only when collapsed.
  const inline = issue && picker.open && issue === patchStatus.textContent ? patchStatus :
    issue && $("bench-gpus").open && issue === gpuIssue ? $("bench-gpu-hint") : null;
  const needed = inline ? "" : issue;
  if ($("bench-needed").textContent !== needed) $("bench-needed").textContent = needed;
  const launch = $("bench-launch");
  launch.setAttribute("aria-describedby", `bench-notice ${inline?.id || "bench-needed"}`);
  launch.disabled = Boolean(actionInProgress || !availability || availability.error || issue || availability.observe || engineOwned);
}

function notice() {
  const showEngineGuard = engineOwned && !availability?.observe && !availability?.error;
  const message = availability?.error || (availability?.observe ? "BetterBench runs only when Brilliance manages the model (not in observe mode)."
    : showEngineGuard ? "Stop the running model before running BetterBench."
    : availability?.scheduled ? "The local scheduler starts this benchmark after approval." : "");
  const status = $("bench-notice");
  if (status.textContent !== message) status.textContent = message;
  $("bench-running-model").hidden = !showEngineGuard;
}

async function refresh() {
  clearTimeout(timer);
  if (location.hash !== "#benchmarks" || document.hidden) return;
  const request = ++refreshSerial;
  try {
    if (!catalog) {
      const loaded = await json("/api/catalog");
      if (request !== refreshSerial || location.hash !== "#benchmarks") return;
      loadProfiles(loaded);
    }
    const data = await json("/api/benchmarks");
    if (request !== refreshSerial || location.hash !== "#benchmarks") return;
    availability = data;
    rows = availability.runs;
    if (buses.required !== Boolean(availability.scheduled)) {
      buses.required = availability.scheduled;
      buses.placeholder = buses.required ? "e.g. 3 or 3,9" : "Profile default";
      $("bench-red-settings").hidden = !buses.required;
      $("bench-red-settings").disabled = !buses.required;
      if (buses.required && !buses.value) $("bench-gpus").open = true;
      updateGpus();
      summarizeOptions();
    }
    // Direct runs start at once; with a local scheduler the run waits as a held job until it is approved there.
    $("bench-launch").textContent = availability.scheduled ? "Queue benchmark" : "Run benchmark";
    notice();
    const next = JSON.stringify(rows);
    if (next !== lastList) {
      lastList = next;
      const list = $("bench-runs");
      list.replaceChildren();
      if (!rows.length) node(list, "p", "No runs yet.").className = "hint";
      for (const run of rows) {
        const row = node(list, "button");
        row.className = "catalog-row";
        row.type = "button";
        row.dataset.run = run.id;
        node(row, "strong", run.model || run.profile);
        node(row, "small", run.created
          ? `${states[run.phase] || run.phase} · ${new Date(run.created * 1000).toLocaleDateString()}`
          : "Check run files");
        row.addEventListener("click", () => { selected = run.id; showRun(); });
      }
    }
    if (!rows.some(run => run.id === selected)) selected = rows[0]?.id;
    showRun();
    controls();
  } catch (failure) {
    if (request !== refreshSerial || location.hash !== "#benchmarks") return;
    error(failure.message);
  } finally {
    if (request === refreshSerial && location.hash === "#benchmarks" && !document.hidden) {
      clearTimeout(timer);
      timer = setTimeout(refresh, 3500);
    }
  }
}

async function act(path, body) {
  actionInProgress = true;
  error("");
  controls();
  try {
    const result = await json(path, body);
    if (result.id) selected = result.id;
    await refresh();
  } catch (failure) {
    error(failure.message);
  } finally {
    actionInProgress = false;
    controls();
  }
}

async function save(name) {
  try {
    const response = await api(`/api/benchmarks/file?id=${selected}&name=${name}`);
    const url = URL.createObjectURL(await response.blob());
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = name;
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 30_000);
  } catch (failure) {
    error(failure.message);
  }
}

function chooseFile(path) {
  model.value = path;
  if (path) {
    const file = files.find(item => item.path === path);
    const filename = basename(path).toLowerCase();
    const matches = profiles.filter(item => basename(item.entries[0].configured || "").toLowerCase() === filename);
    const preferred = file?.profile || catalog.preferred_profiles?.[filename];
    const match = profiles.find(item => item.profile === preferred) || matches.find(item => item.recommended) || matches[0];
    if (match || file) profile.value = match?.profile || "";
  }
  showProfile();
}

$("bench-use-models").addEventListener("click", () => {
  const source = benchmarkSelection();
  if (!source || !profiles.some(item => item.profile === source.profile)) return;
  profile.value = source.profile;
  model.value = source.model_path;
  buses.value = source.buses;
  showProfile(source.plugin);
  local.focus();
});
local.addEventListener("change", () => chooseFile(local.value));
profile.addEventListener("change", () => showProfile());
model.addEventListener("input", () => showProfile());
plugin.addEventListener("change", updatePatch);
picker.addEventListener("toggle", controls);
$("bench-browse").addEventListener("click", () => chooseModelFile((entry) => {
  chooseFile(entry.path);
  local.focus();
}));
for (const event of ["input", "change"]) buses.addEventListener(event, () => { updateGpus(); controls(); });
$("bench-gpus").addEventListener("toggle", controls);
$("bench-clear-gpus").addEventListener("click", () => {
  buses.value = "";
  updateGpus();
  controls();
  (cards.querySelector("button:enabled") || $("bench-manual").querySelector("summary")).focus();
});
$("bench-phases").addEventListener("change", controls);
$("bench-options").addEventListener("input", summarizeOptions);
document.addEventListener("brilliance:catalog", ({ detail }) => loadProfiles(detail));
document.addEventListener("brilliance:status", ({ detail }) => {
  engineOwned = detail.can_stop || ["launching", "downloading", "stopping"].includes(detail.stage);
  if (detail.adapters) showCards(detail.adapters);
  notice();
  controls();
});
$("bench-preset").addEventListener("change", () => {
  $("bench-minutes").value = $("bench-preset").value === "quick" ? 5 : 30;
  summarizeOptions();
});
$("bench-config").addEventListener("invalid", event => {
  for (let parent = event.target.closest("details"); parent; parent = parent.parentElement.closest("details")) {
    parent.open = true;
  }
}, true);
$("bench-config").addEventListener("submit", event => {
  event.preventDefault();
  if ($("bench-launch").disabled || !patchInfo) return;
  const phases = [...document.querySelectorAll("#bench-phases :checked")].map(input => input.value);
  void act("/api/benchmarks/start", {
    profile: profile.value, model_path: modelPath(), buses: buses.value,
    ...(plugin.value ? { plugin: plugin.value } : {}),
    context: $("bench-context").valueAsNumber || null, parallel: $("bench-parallel").valueAsNumber || null,
    quick: $("bench-preset").value === "quick", phases, ram: $("bench-ram").valueAsNumber || null,
    estimate: $("bench-minutes").valueAsNumber,
  });
});
$("bench-cancel").addEventListener("click", () => void act("/api/benchmarks/cancel", { id: selected }));
$("bench-save-report").addEventListener("click", () => void save("results.html"));
$("bench-save-data").addEventListener("click", () => void save("results.json"));
window.addEventListener("hashchange", () => {
  if (location.hash === "#benchmarks" && catalog) loadFiles();
  else checkPatches();
  controls();
  void refresh();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) clearTimeout(timer);
  else void refresh();
});
void refresh();
