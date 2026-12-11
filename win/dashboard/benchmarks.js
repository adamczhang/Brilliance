import { api, chooseModelFile, json } from "./dashboard.js";

const $ = (id) => document.getElementById(id);
const profile = $("bench-profile");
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
let actionInProgress = false;
let lastList = "";
let shownResult;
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
  return catalog?.profiles.find((item) => item.profile === profile.value);
}

function showProfile() {
  const found = selectedProfile()?.entries[0]?.detected;
  $("bench-model-status").textContent = found || (profile.value ? "Choose an existing local .rad file." : "");
  $("bench-model").required = Boolean(profile.value && !found);
}

function loadProfiles(data) {
  const old = profile.value;
  catalog = data;
  const candidates = catalog.profiles.filter((item) => !item.entries[0].capability).sort((a, b) =>
    Number(Boolean(b.entries[0].detected)) - Number(Boolean(a.entries[0].detected)) ||
    (a.download_gib ?? Infinity) - (b.download_gib ?? Infinity));
  profile.replaceChildren(new Option("Choose a profile", ""));
  for (const item of candidates) {
    const label = item.title === item.profile ? item.title : `${item.title} · ${item.profile}`;
    profile.add(new Option(label, item.profile));
  }
  const defaultName = candidates.find((item) => item.profile === catalog.default_profile && item.entries[0].detected);
  profile.value = candidates.some((item) => item.profile === old) ? old :
    defaultName?.profile || candidates.find((item) => item.entries[0].detected)?.profile || "";
  if (profile.value !== old) $("bench-model").value = "";
  showProfile();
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
    shownResult = undefined;
    output.replaceChildren();
    return;
  }
  if (shownResult === run.id) return;
  shownResult = run.id;
  output.replaceChildren();
  try {
    const result = await json(`/api/benchmarks/result?id=${run.id}`);
    if (shownResult !== run.id) return;
    if (result.combined?.decode != null) {
      node(output, "p", `Combined decode: ${number(result.combined.decode)} tok/s · median TTFT ${number(result.combined.ttft_p50)} ms`);
    }
    table(output, "Decode", ["Category", "Median tok/s", "Median TTFT (ms)"],
      result.decode.map(row => [row.category, number(row.decode_med), number(row.ttft_p50)]));
    table(output, "Prefill", ["Prompt tokens", "Median tok/s", "Median TTFT (ms)"],
      result.prefill.map(row => [number(row.target_depth), row.skipped ? "Skipped" : number(row.pp_med), number(row.ttft_p50)]));
    table(output, "Concurrency", ["Parallel requests", "Aggregate tok/s", "Median TTFT (ms)"],
      result.concurrency.map(row => [number(row.level), number(row.aggregate_tps), number(row.ttft_p50)]));
  } catch (failure) {
    if (shownResult === run.id) {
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
  $("bench-job").textContent = [detail.job, detail.quick ? "Quick" : "Standard", detail.buses && `PCI ${detail.buses}`,
    detail.phases.join(", ")].filter(Boolean).join(" · ");
  $("bench-cancel").hidden = !detail.can_cancel;
  $("bench-save-report").hidden = $("bench-save-data").hidden = !detail.has_result;
  void showResult(detail);
}

function controls() {
  $("bench-launch").disabled = actionInProgress || !availability || Boolean(availability.error)
    || availability.observe || engineOwned || rows.some((run) => active.has(run.phase));
}

function notice() {
  const showEngineGuard = engineOwned && !availability?.observe && !availability?.error;
  const message = availability?.error || (availability?.observe ? "Open managed Desktop to launch BetterBench."
    : showEngineGuard ? "Stop the managed model before launching BetterBench."
    : availability?.scheduled ? "The local scheduler starts this benchmark after approval." : "");
  const status = $("bench-notice");
  if (status.textContent !== message) status.textContent = message;
  $("bench-running-model").hidden = !showEngineGuard;
}

async function refresh() {
  clearTimeout(timer);
  if (location.hash !== "#benchmarks") return;
  try {
    if (!catalog) loadProfiles(await json("/api/catalog"));
    availability = await json("/api/benchmarks");
    rows = availability.runs;
    $("bench-red-settings").hidden = !availability.scheduled;
    $("bench-buses").required = availability.scheduled;
    $("bench-buses").placeholder = availability.scheduled ? "e.g. 3 or 3,9" : "Profile default";
    $("bench-launch").textContent = availability.scheduled ? "Submit for approval" : "Launch benchmark";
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
        node(row, "small", `${states[run.phase] || run.phase} · ${new Date(run.created * 1000).toLocaleDateString()}`);
        row.addEventListener("click", () => { selected = run.id; showRun(); });
      }
    }
    if (!rows.some(run => run.id === selected)) selected = rows[0]?.id;
    showRun();
    controls();
  } catch (failure) {
    error(failure.message);
  } finally {
    timer = setTimeout(refresh, 3500);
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

profile.addEventListener("change", () => { $("bench-model").value = ""; showProfile(); });
$("bench-browse").addEventListener("click", () => chooseModelFile((entry) => {
  $("bench-model").value = entry.path;
  $("bench-model").focus();
}));
document.addEventListener("brilliance:catalog", ({ detail }) => loadProfiles(detail));
document.addEventListener("brilliance:status", ({ detail }) => {
  engineOwned = detail.can_stop || ["launching", "downloading", "stopping"].includes(detail.stage);
  notice();
  controls();
});
$("bench-preset").addEventListener("change", () => {
  $("bench-minutes").value = $("bench-preset").value === "quick" ? 5 : 30;
});
$("bench-config").addEventListener("submit", event => {
  event.preventDefault();
  if (actionInProgress) return;
  const phases = [...document.querySelectorAll("#bench-phases :checked")].map(input => input.value);
  void act("/api/benchmarks/start", {
    profile: profile.value, model_path: $("bench-model").value.trim(), buses: $("bench-buses").value,
    context: $("bench-context").valueAsNumber || null, parallel: $("bench-parallel").valueAsNumber || null,
    quick: $("bench-preset").value === "quick", phases, ram: $("bench-ram").valueAsNumber || null,
    estimate: $("bench-minutes").valueAsNumber,
  });
});
$("bench-cancel").addEventListener("click", () => void act("/api/benchmarks/cancel", { id: selected }));
$("bench-save-report").addEventListener("click", () => void save("results.html"));
$("bench-save-data").addEventListener("click", () => void save("results.json"));
window.addEventListener("hashchange", () => void refresh());
void refresh();
