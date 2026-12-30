import { api, benchmarkSelection, engineDisconnected, gpuLabel, json, serverStatus } from "./dashboard.js";

const $ = (id) => document.getElementById(id);
const buses = $("bench-buses");
const cards = $("bench-cards");
let gpuIssue = "";
const states = {
  submitting: "Submitting", held: "Waiting for manager approval", queued: "Waiting for a solo window",
  starting: "Loading model", running: "Measuring", draining: "Stopping model", lingering: "Waiting for processes",
  cancelling: "Cancelling", cancelled: "Cancelled", failed: "Failed", done: "Complete",
};
const active = new Set(["submitting", "held", "queued", "starting", "running", "draining", "lingering", "cancelling"]);
let selected;
let rows = [];
let timer;
let refreshSerial = 0;
let actionInProgress = false;
let lastList = "";
let shownResult;
let resultRequest = 0;
let availability;
let server = serverStatus();
let source;
let selectionKey;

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

// The Models workspace owns the profile, file and validated provider. A benchmark
// can override the PCI order, context and parallelism without editing that selection.
function syncSelection() {
  const next = benchmarkSelection();
  const key = JSON.stringify(next);
  if (key !== selectionKey) {
    source = next;
    selectionKey = key;
    buses.value = source?.buses || "";
    $("bench-context").value = source?.context ?? "";
    $("bench-parallel").value = source?.parallel ?? "";
    $("bench-model").textContent = source?.model_path.split(/[\\/]/).at(-1) || "No local chat model selected";
    $("bench-model").title = source?.model_path || "";
    $("bench-profile").textContent = source ? [source.profile, source.provider, source.plugin,
      source.drafting === "off" && "Drafting off", source.swa_kv && "BF16 sliding-window KV"].filter(Boolean).join(" · ") : "";
    $("bench-change").textContent = source ? "Change model" : "Choose a model";
    updateGpus();
    summarizeOptions();
  }
  controls();
}

// A pasted order and the buttons edit the same value. Keep the raw input untouched until a card is toggled.
function pickedBuses() {
  return buses.value.trim() ? buses.value.split(",").map(bus => bus.trim()).map(bus =>
    /^(?:[0-9]{1,3}|0x[0-9a-fA-F]{1,2})$/.test(bus) ? Number(bus) : NaN) : [];
}

function updateGpus() {
  const picked = pickedBuses();
  const needed = source?.gpus || 1;
  const count = `${needed} GPU${needed === 1 ? "" : "s"}`;
  const invalid = picked.some(bus => !Number.isInteger(bus) || bus > 255) || new Set(picked).size !== picked.length;
  gpuIssue = invalid ? "Enter distinct PCI buses from 0 to 255 in Manual PCI order." :
    source && (picked.length || buses.required) && picked.length !== needed ? `Choose ${count} in order.` : "";
  buses.setCustomValidity(gpuIssue);
  const summary = invalid ? "Check manual order" : picked.length ? `Bus ${picked.join(" → ")}` :
    !source ? "Choose a model first" : buses.required ? `Choose ${count}` : `Automatic · ${count}`;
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
    const unused = button.dataset.integrated === "true" && index < 0;
    button.disabled = invalid || unused;
    button.textContent = (index >= 0 ? `${index + 1}. ` : "") + button.title +
      (unused ? " · not used for models" : "");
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
  const phases = [...document.querySelectorAll("#bench-phases :checked")].map(input => input.value);
  const quick = $("bench-preset").value === "quick";
  $("bench-config-title").textContent = quick ? "Quick speed test" : "Standard speed test";
  $("bench-description").textContent = phases.join() === "decode" ?
    "Measure how many tokens your model generates per second." : "Measure the selected phases with BetterBench.";
  $("bench-options-summary").textContent = [phases.join(", "), context && context + " tokens", parallel && parallel + " parallel",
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
    const result = await json(`/api/benchmarks/result?id=${encodeURIComponent(run.id)}`);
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

// Different local files can share a profile and the same server model ID.
function runTitle(run) {
  return [run.model || run.profile, run.model_file].filter(Boolean).join(" · ");
}

function showRun() {
  for (const row of $("bench-runs").querySelectorAll("button")) {
    row.setAttribute("aria-pressed", String(row.dataset.run === selected));
  }
  const detail = rows.find((run) => run.id === selected);
  $("bench-detail").hidden = !detail;
  if (!detail) return;
  $("bench-run-profile").textContent = runTitle(detail);
  $("bench-run-state").textContent = detail.message || states[detail.phase] || detail.phase;
  $("bench-run-state").classList.toggle("error", detail.phase === "failed");
  $("bench-job").textContent = [detail.job, detail.created && (detail.quick ? "Quick" : "Standard"), detail.buses && `PCI ${detail.buses}`,
    detail.phases.join(", ")].filter(Boolean).join(" · ");
  $("bench-cancel").hidden = !detail.can_cancel;
  $("bench-save-report").hidden = $("bench-save-data").hidden = !detail.has_result;
  void showResult(detail);
}

function setupIssue() {
  if (!source) return "Choose an installed chat model and resolve any file or patch warnings in Models.";
  if (gpuIssue) return "Advanced options → GPUs · " + gpuIssue;
  if (!$("bench-phases").querySelector(":checked")) return "Choose at least one phase.";
  if (rows.some(run => active.has(run.phase))) return "Finish or cancel the current benchmark first.";
  return "";
}

function controls() {
  if (location.hash !== "#benchmarks") {
    $("bench-launch").disabled = true;
    return;
  }
  const issue = setupIssue();
  if ($("bench-needed").textContent !== issue) $("bench-needed").textContent = issue;
  const launch = $("bench-launch");
  launch.textContent = availability?.scheduled ? "Queue speed test" : "Run speed test";
  launch.disabled = Boolean(actionInProgress || !availability || availability.error || issue || availability.observe ||
    !server?.can_start || engineDisconnected());
}

function notice() {
  // The listing checks Desktop's own runtime (including an explicit Python override).
  // A Full engine selected in standalone Desktop doesn't supply that runtime.
  const unavailable = availability?.error || (availability?.observe
    ? "BetterBench runs only when Brilliance manages the model (not in observe mode)." : "");
  $("bench-setup").hidden = !availability || Boolean(unavailable);
  const history = $("bench-unavailable");
  if (history.textContent !== unavailable) history.textContent = unavailable;
  const message = server?.active ? "Stop the running model before running BetterBench."
    : server?.estimating ? "Wait for the memory estimate to finish."
    : availability?.scheduled ? "The local scheduler starts this benchmark after approval." : "";
  const status = $("bench-notice");
  if (status.textContent !== message) status.textContent = message;
}

async function refresh() {
  clearTimeout(timer);
  if (location.hash !== "#benchmarks" || document.hidden) return;
  const request = ++refreshSerial;
  try {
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
        node(row, "strong", runTitle(run));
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
    availability = null;
    notice();
    controls();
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
    const response = await api(`/api/benchmarks/file?id=${encodeURIComponent(selected)}&name=${name}`);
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
document.addEventListener("brilliance:selection", syncSelection);
document.addEventListener("brilliance:status", ({ detail }) => {
  server = detail;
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
  if ($("bench-launch").disabled || !source || JSON.stringify(benchmarkSelection()) !== selectionKey) return;
  const { gpus, ...options } = source;
  const phases = [...document.querySelectorAll("#bench-phases :checked")].map(input => input.value);
  void act("/api/benchmarks/start", {
    ...options, buses: buses.value,
    context: $("bench-context").valueAsNumber || null, parallel: $("bench-parallel").valueAsNumber || null,
    quick: $("bench-preset").value === "quick", phases, ram: $("bench-ram").valueAsNumber || null,
    estimate: $("bench-minutes").valueAsNumber || ($("bench-preset").value === "quick" ? 5 : 30),
  });
});
$("bench-cancel").addEventListener("click", () => void act("/api/benchmarks/cancel", { id: selected }));
$("bench-save-report").addEventListener("click", () => void save("results.html"));
$("bench-save-data").addEventListener("click", () => void save("results.json"));
window.addEventListener("hashchange", () => {
  syncSelection();
  void refresh();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) clearTimeout(timer);
  else void refresh();
});
if (server?.adapters) showCards(server.adapters);
syncSelection();
void refresh();
