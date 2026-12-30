// Desktop help, verified-model filters, review, scan, launch status and responsive layout.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const [chrome, url, profile] = process.argv.slice(2);
const browser = spawn(chrome, [
  "--headless", "--disable-gpu", "--disable-gpu-compositing", "--disable-software-rasterizer",
  "--disable-crash-reporter", "--disable-background-networking", "--disable-component-update",
  "--disable-sync", "--no-first-run", "--no-default-browser-check", "--remote-debugging-port=0",
  "--window-size=1280,900", "--user-data-dir=" + profile, url,
], { windowsHide: true, stdio: "ignore" });
const exited = once(browser, "exit");
const GIB = 1024 ** 3;

async function wait(check, label, timeout = 12_000) {
  const deadline = Date.now() + timeout;
  let last;
  while (Date.now() < deadline) {
    last = await check();
    if (last) return last;
    await delay(40);
  }
  throw new Error("Timed out waiting for " + label);
}

async function connect(address) {
  const socket = new WebSocket(address);
  await once(socket, "open");
  let serial = 0;
  return {
    close: () => socket.close(),
    send(method, params = {}) {
      const id = ++serial;
      return new Promise((resolve, reject) => {
        const receive = ({ data }) => {
          const reply = JSON.parse(data);
          if (reply.id !== id) return;
          socket.removeEventListener("message", receive);
          if (reply.error) reject(new Error(reply.error.message));
          else resolve(reply.result);
        };
        socket.addEventListener("message", receive);
        socket.send(JSON.stringify({ id, method, params }));
      });
    },
  };
}

// Runs in the page before its own scripts: logs every request and, for a path named in patches,
// passes the real JSON reply through the given function.
const wrapper = (patches) => `(() => {
  const real = window.fetch.bind(window);
  const patches = ${JSON.stringify(patches)};
  window.__log = [];
  window.fetch = async (input, init = {}) => {
    const address = typeof input === "string" ? input : input.url;
    window.__log.push({ address, method: init.method || "GET", body: init.body || null });
    const change = patches[address.split("?")[0]];
    if (change?.startsWith("fake:")) return Response.json(await (0, eval)(change.slice(5))(init));
    const response = await real(input, init);
    if (!change || !response.ok) return response;
    return Response.json(await (0, eval)(change)(await response.json()));
  };
})()`;

let control;
let page;
const report = { results: [] };
try {
  const active = await wait(() => readFile(join(profile, "DevToolsActivePort"), "utf8").catch(() => ""), "headless browser");
  const [port, browserPath] = active.trim().split(/\r?\n/);
  control = await connect("ws://127.0.0.1:" + port + browserPath);
  const endpoint = "http://127.0.0.1:" + port + "/json/list";
  const target = await wait(async () => (await (await fetch(endpoint)).json()).find((item) => item.url.startsWith(url)), url);
  page = await connect(target.webSocketDebuggerUrl);
  await page.send("Page.enable");
  await page.send("Page.setBypassCSP", { enabled: true });
  await page.send("Emulation.setFocusEmulationEnabled", { enabled: true });

  async function evalPage(expression) {
    const { result, exceptionDetails } = await page.send("Runtime.evaluate", {
      expression, returnByValue: true, awaitPromise: true,
    });
    assert.equal(exceptionDetails, undefined, exceptionDetails?.exception?.description || exceptionDetails?.text);
    return result.value;
  }
  const $ = (selector) => "document.querySelector(" + JSON.stringify(selector) + ")";
  const visible = (selector) => evalPage(`(() => { const n = ${$(selector)}; return Boolean(n && n.getClientRects().length && !n.closest("[hidden]")); })()`);
  const text = (selector) => evalPage(`(${$(selector)}?.textContent || "").trim()`);
  const calls = (pattern) => evalPage(`window.__log.filter(({ address }) => new RegExp(${JSON.stringify(pattern)}).test(address)).length`);
  const pass = (arm, detail) => { report.results.push(arm); console.error(`RESULT ${arm} pass ${detail}`); };

  // Loads the page with these reply rewrites ({ "/api/status": "(s) => ...", ... }) and waits for it.
  let injected;
  const run = { date: "2026-12-01", build: "a".repeat(40), result: "pass", edition: "server", provider: "radiance",
    reader: "test", extensions: [], hardware: "R9700", checks: ["chat"], cards: 1, buses: [3], limitations: [] };
  const tiny = "minicpm5-2b-1card";
  const verifiedId = "openbmb/MiniCPM5-2B-rad/minicpm5-2b-iq8r.rad@" + "a".repeat(40);
  const registry = { schema: 1, models: [
    { id: verifiedId, name: "MiniCPM5-2B", repo: "openbmb/MiniCPM5-2B-rad", file: "minicpm5-2b-iq8r.rad",
      url: "https://huggingface.co/openbmb/MiniCPM5-2B-rad", download_profile: tiny, format: "rad", limitations: [],
      runs: [{ ...run, profile: tiny }, { ...run, cards: 2, buses: [3, 9], checks: ["picture"], profile: "vision" }] },
    { id: "flash", name: "Flash-Next", repo: "fixture/flash", file: "flash.rad", format: "rad",
      download_profile: null, limitations: ["Local only"], runs: [{ ...run, profile: "flashnext-4card", cards: 4 }] },
    { id: "failed", name: "Failed", runs: [{ ...run, result: "fail" }] },
  ] };
  async function open(patches = {}, hash = "#models") {
    patches = { "/api/verified-models": `fake:() => (${JSON.stringify(registry)})`, ...patches };
    if (injected) await page.send("Page.removeScriptToEvaluateOnNewDocument", { identifier: injected });
    ({ identifier: injected } = await page.send("Page.addScriptToEvaluateOnNewDocument", { source: wrapper(patches) }));
    // A fresh document each time (a hash-only navigation would keep the old one and its replies).
    await page.send("Page.navigate", { url: "about:blank" });
    await wait(() => evalPage("location.href === 'about:blank' && document.readyState === 'complete'").catch(() => false), "blank page");
    await page.send("Page.navigate", { url: url + hash });
    await wait(() => evalPage("document.readyState === 'complete' && Array.isArray(window.__log)").catch(() => false), "page load");
    await wait(async () => await calls("^/api/status$") > 0 && await calls("^/api/catalog$") > 0, "status and catalog");
    await delay(300);
  }
  await open({}, "");
  assert.equal(await evalPage('document.querySelector(".nav-item[aria-current=page]").hash'), "#models");
  await wait(() => visible("#model-list [data-verified]"), "verified catalog when nothing installed");
  assert.deepEqual(await evalPage('[...document.querySelectorAll("[data-verified]")].map(r => r.dataset.verified)'), [verifiedId, "flash"]);
  const filter = (id, value) => evalPage(`(() => {
    const field = ${$(id)}; field.value = ${JSON.stringify(value)}; field.dispatchEvent(new Event("change"));
  })()`);
  await filter("#verified-cards", "1");
  await filter("#verified-check", "picture");
  assert.equal(await text("#model-list"), "No matching tests.", "filters cannot be combined across runs");
  assert(!(await visible("#launch")));
  await filter("#verified-cards", "2");
  assert.equal(await text("#model-list strong"), "MiniCPM5-2B");
  assert.match(await text("#model-list small"), /\b2 GPUs\b/);
  assert.equal(await evalPage('[...document.querySelectorAll("#model-list button")].filter(b => b.tabIndex === 0).length'), 1);
  assert.match(await text("#verified-details article"), /PCI 3, 9.*picture/);
  assert.equal(await evalPage('document.querySelectorAll("#verified-details article").length'), 1);
  await filter("#verified-check", "");
  await filter("#verified-cards", "");
  await evalPage('document.querySelector("[data-verified=flash]").click()');
  assert.match(await text("#verified-details"), /Local only/);
  assert(!(await visible("#review-download")));
  assert.equal(await calls("^/api/download-review"), 0);
  pass("verified-models", "only passing configurations, per-run filters and local-only results");

  // Exercise the same review controls without touching the system clipboard,
  // scanning real drives or starting a transfer.
  const press = async selector => {
    await wait(async () => await visible(selector) && await evalPage("!" + $(selector) + ".disabled"), selector);
    await evalPage($(selector) + ".click()");
  };
  const browse = `fake:() => {
    // Deliver a queued close from the first opening while the new request is pending.
    if (window.__latePickerClose) document.querySelector("#picker").dispatchEvent(new Event("close"));
    return { folder: "C:/fixture", parent: "C:/fixture", entries: [] };
  }`;
  await open({ "/api/browse": browse, "/api/download-review": "fake:init => ({files: [], " +
    "destination: JSON.parse(init.body).download_dir || 'C:/fixture', free_bytes: 2000, confirmation: 'test'})" });
  await evalPage('document.querySelector("#open-help").focus()');
  await press("#open-help");
  assert.equal(await evalPage('document.querySelectorAll("#help-tools summary").length'), 6);
  const keyStroke = async (key, windowsVirtualKeyCode, text = "") => {
    const fields = { key, code: key, windowsVirtualKeyCode };
    await page.send("Input.dispatchKeyEvent", { type: "keyDown", ...fields, text });
    await page.send("Input.dispatchKeyEvent", { type: "keyUp", ...fields });
  };
  await keyStroke("Tab", 9);
  assert(await evalPage('document.activeElement === document.querySelector("#help-tools summary")'),
    "Tab from the Help close button reaches the GPU check");
  // Chromium activates a native summary on Enter's keypress, which needs text in CDP.
  await keyStroke("Enter", 13, "\r");
  await wait(() => visible("#help-tools details[open] code"), "keyboard access to GPU checks");
  assert.match(await text("#help-tools details[open]"), /validate-rdna4\.ps1/);
  const checkGuide = async (title, focus = "guide-document-title") => {
    await wait(async () => await text("#guide-document-title") === title && await visible("#guide-text"), title);
    assert.equal(await evalPage("document.activeElement.dataset.section || document.activeElement.id"), focus);
    assert((await text("#guide-text")).length > 0);
  };
  for (const [guide, title] of [
    ["dashboard", "DASHBOARD.md"], ["server", "SERVER.md"], ["support", "SUPPORT.md"],
    ["performance", "PERFORMANCE.md"], ["reference", "REFERENCE.md"], ["troubleshooting", "TROUBLESHOOTING.md"],
    ["agent", "AGENT-INSTRUCTIONS.md"], ["terms-of-use", "TERMS-OF-USE.md"], ["readme", "README.txt"],
  ]) {
    await press(`[data-guide="${guide}"]`);
    await checkGuide(title);
  }
  // Follow a compatibility pointer, a repository link with a fragment and a specialist guide offline.
  await press('#guide-text a[href="#guide-document-title"]');
  await checkGuide("PREVIEW.md");
  await press('#guide-text a[href="#memory"]');
  await checkGuide("SUPPORT.md", "memory");
  assert.equal(await evalPage('document.querySelector(\'[data-guide="support"]\').ariaExpanded'), "true");
  await press('#guide-text a[href="#guide-document-title"]');
  await checkGuide("LOOP.md");
  assert.equal(await evalPage('document.querySelector(\'[data-guide="support"]\').ariaExpanded'), "false");
  await press('[data-guide="dashboard"]');
  await checkGuide("DASHBOARD.md");
  await keyStroke("Escape", 27);
  await wait(() => evalPage('!document.querySelector("#help").open && document.activeElement.id === "open-help"'),
    "Escape from the guide restores Help focus");
  await press("#open-help");
  assert.equal(await evalPage('document.querySelector("#guide-document").hidden'), true);
  assert.equal(await evalPage('document.querySelector("[data-guide=dashboard]").ariaExpanded'), "false");
  assert.equal(await evalPage('document.querySelectorAll("#help-tools details[open]").length'), 0);
  await press('[data-guide="dashboard"]');
  await checkGuide("DASHBOARD.md");
  await press('#help form[method="dialog"] button');
  await press("#open-settings");
  await press('#settings form[method="dialog"] button');
  await wait(() => evalPage("!document.querySelector('#settings').open"), "close settings");
  await press("#review-download");
  await press("#browse-destination");
  await press("#close-picker");
  await evalPage("window.__latePickerClose = true");
  await press("#browse-destination");
  await press("#folder-form button");
  await press("#use-picker-folder");
  await wait(async () => await calls("^/api/download-review$") >= 2, "review after browsing");
  await evalPage("const field = document.querySelector('#download-destination'); field.value='C:/other'; field.dispatchEvent(new Event('input'))");
  await press("#check-destination");
  await wait(async () => await calls("^/api/download-review$") >= 3, "check edited folder");
  assert(await evalPage(`window.__log.filter(r => r.address === "/api/download-review")
    .every(r => JSON.parse(r.body).verified_id === ${JSON.stringify(verifiedId)})`), "review carries the exact verified entry");
  await press("#close-download");
  assert.equal(await calls("^/api/launch$"), 0);
  await open({ "/api/launch": "fake:() => ({})" });
  await press("#review-download");
  await press("#confirm-download");
  await wait(async () => await calls("^/api/launch$") === 1, "confirmed launch");
  const sent = await evalPage('JSON.parse(window.__log.find(r => r.address === "/api/launch").body)');
  assert.equal(sent.verified_id, verifiedId);
  assert.equal(sent.profile, tiny);
  assert.match(sent.confirmation, /^[0-9a-f]{64}$/);
  await open({ "/api/browse": browse, "/api/model-scan/settings": "fake:()=>({})",
    "/api/model-scan/start": "fake:()=>({phase:'scanning',scope:'folders',folders:0,found:0})",
    "/api/model-scan/cancel": "fake:()=>({phase:'cancelled',scope:'folders',folders:0,found:0})" }, "#models");
  await press("#scan-settings-open");
  await press('#scan-settings form[method="dialog"] button');
  await press("#scan-settings-open");
  await wait(() => visible("#scan-scope-choice"), "scan preferences loaded");
  await evalPage("const scope = document.querySelector('#scan-scope-choice'); scope.value='folders'; scope.dispatchEvent(new Event('change'))");
  await evalPage("document.querySelector('#scan-folders').value='C:/fixture'");
  await press("#choose-scan-folder");
  await press("#use-picker-folder");
  await press('#scan-settings-form button[value="save"]');
  await wait(async () => await calls("^/api/model-scan/settings$") === 1, "saved scope");
  await press("#scan-settings-open");
  await press("#rescan");
  await press("#scan-cancel");
  await wait(async () => await calls("^/api/model-scan/cancel$") === 1, "cancel scan");
  await open({ "/api/status": "s=>({...s,stage:'downloading',can_start:false,download:{phase:'transferring',can_cancel:true,bytes:1048576,total:2147483648}})",
    "/api/download-cancel": "fake:()=>({})" }, "#models");
  assert.match(await text("#download-rate"), /1 MiB \/ 2 GiB/);
  await press("#cancel-download");
  await wait(async () => await calls("^/api/download-cancel$") === 1, "cancel download");
  pass("help-and-folders", "guides, settings, folder review, scan and download cancellation");

  // Exercise the real missing-runtime response, then isolate observe mode with a usable runtime.
  for (const [patches, reason] of [
    [{}, /Brilliance Full.*BRILLIANCE_BETTERBENCH_PYTHON/],
    [{ "/api/benchmarks": "data => ({...data, error:'', observe:true})" }, /observe mode/],
  ]) {
    await open(patches, "#benchmarks");
    await wait(async () => await visible("#bench-results") && (await text("#bench-results")).includes("42 tok/s"),
      "saved speed result");
    assert(await visible("#bench-unavailable"));
    assert.match(await text("#bench-unavailable"), reason);
    for (const control of ["#bench-setup", "#bench-config", "#bench-change", "#bench-needed", "#bench-launch"]) {
      assert(!(await visible(control)), control + " hidden when runs are unavailable");
    }
    assert(await visible("#bench-save-report") && await visible("#bench-save-data"));
    assert.equal(await calls("^/api/benchmarks/start$"), 0);
  }
  pass("bench-history", "saved results and download controls without a runtime or in observe mode");

  await open();
  await press("#review-download");
  await wait(() => visible("#download-files li"), "reviewed pinned file");
  assert.match(await text("#download-files"), /minicpm5-2b-iq8r\.rad/);
  assert.match(await text("#download-files"), /openbmb\/MiniCPM5-2B-rad/);
  await press("#close-download");
  assert.equal(await calls("^/api/launch$"), 0);
  pass("verified-review", "pinned download cancelled without a launch");

  await evalPage($("#device-picker") + ".open = true");
  const picker = await wait(async () => {
    const list = await evalPage(`[...document.querySelectorAll("#bus-options button")].map((b) => ({ bus: b.dataset.bus, disabled: b.disabled, text: b.textContent }))`);
    return list.length === 2 && list;
  }, "GPU picker");
  assert.deepEqual(picker.map((item) => [item.bus, item.disabled]), [["3", false], ["33", true]], JSON.stringify(picker));
  assert.match(picker[1].text, /not used for models$/);
  pass("gpu-picker-igpu", "bus 33 disabled, not used for models");

  // 6. Glossary terms open and close by click, keyboard-reachable, each with a name.
  const term = `document.querySelector('#models .term[data-term="profile"]')`;
  assert(await evalPage(`Boolean(${term})`), "no profile term in Local Models");
  await evalPage(`${term}.click()`);
  const opened = await evalPage(`(() => { const t = ${term}; const note = document.getElementById(t.getAttribute("aria-controls"));
    return { expanded: t.getAttribute("aria-expanded"), shown: !note.hidden, text: note.textContent, label: t.getAttribute("aria-label") }; })()`);
  assert.equal(opened.expanded, "true");
  assert(opened.shown && /ready-made set of settings/.test(opened.text), JSON.stringify(opened));
  assert.equal(opened.label, "What is Profile?");
  await evalPage(`${term}.click()`);
  assert.equal(await evalPage(`${term}.getAttribute("aria-expanded")`), "false");
  const terms = await evalPage(`[...new Set([...document.querySelectorAll(".term")].map((t) => t.dataset.term))].sort()`);
  for (const key of ["context", "drafting", "gpu", "kv", "parallel", "profile", "quant"]) assert(terms.includes(key), `${key} missing: ${terms}`);
  const unnamed = await evalPage(`[...document.querySelectorAll(".term")].filter((t) => !t.getAttribute("aria-label") || t.tabIndex < 0).length`);
  assert.equal(unnamed, 0);
  pass("glossary-terms", terms.join(","));

  // 8. A load in progress shows the engine's phase and bytes, and no red error.
  const loading = `(s) => ({ ...s, stage: "loading", ready: false, message: "Starting the model. Chat opens when it is ready.",
    load_elapsed: 75, load_progress: { phase: "reading", read_bytes: ${GIB}, total_bytes: ${3 * GIB} } })`;
  await open({ "/api/status": loading }, "#models");
  await wait(() => visible("#load-progress"), "load progress");
  const load = await evalPage(`({ stage: ${$("#load-stage")}.textContent, value: ${$("#load-meter")}.value, max: ${$("#load-meter")}.max,
    detail: ${$("#load-detail")}.textContent, error: ${$("#launch-message")}.classList.contains("error"),
    engine: ${$("#chat-engine-status")}.classList.contains("error"), message: ${$("#launch-message")}.textContent })`);
  assert.equal(load.stage, "Reading the model file");
  assert.equal(load.value, GIB);
  assert.equal(load.max, 3 * GIB);
  assert.match(load.detail, /^1 min 15 s so far · 1(\.0+)? GiB of 3(\.0+)? GiB read/, load.detail);
  assert(!load.error && !load.engine, JSON.stringify(load));
  assert.doesNotMatch(load.message, /Could not connect/);
  pass("load-progress", load.detail);

  // 9. A failed load names its cause and a next step.
  const failed = `(s) => ({ ...s, stage: "failed", profile: "previous-model", ready: false, message: "The server exited. See the server log.",
    cause: { cause: "vram", summary: "The model didn't fit in GPU memory.", next: "Choose a smaller model or a shorter context.", line: "hipErrorOutOfMemory" } })`;
  await open({ "/api/status": failed }, "#models");
  const cause = await wait(async () => { const t = await text("#running-message"); return /^previous-model · Loading failed/.test(t) && t; }, "failure cause");
  assert.equal(cause, "previous-model · Loading failed. The model didn't fit in GPU memory. Choose a smaller model or a shorter context. Open Server details for the startup log.");
  assert(await evalPage($("#running-message") + ".classList.contains('error')"));
  await wait(() => visible("#model-list .catalog-row"), "library available after failed load");
  await evalPage($("#model-list .catalog-row") + ".click()");
  assert.equal(await text("#launch-message"), "", "the next selection does not inherit an engine error");
  assert.equal(await text("#running-message"), cause);
  assert.match(await text("#last-attempt-info"), /previous-model.*GPU memory/);
  assert(!(await visible("#load-progress")));
  pass("load-failure-cause", "vram cause and next step");

  // 9c. The first start of an unpacked copy shows the launcher's note (dashboard.py first_start_note: the
  // launcher's decision and its 20 s of engine-log silence) beside the time, in "Starting the model".
  const NOTE = "Windows Security is checking the new files. This happens once after unpacking and can take a few minutes.";
  const firstStart = (seconds, note) => `(s) => ({ ...s, stage: "loading", ready: false, message: "Starting the model. Chat opens when it is ready.",
    load_elapsed: ${seconds}, load_progress: null, first_start_note: ${JSON.stringify(note)} })`;
  await open({ "/api/status": firstStart(12, null) }, "#models");
  await wait(() => visible("#load-progress"), "load progress (first start)");
  assert.equal(await text("#load-detail"), "12 s so far");
  assert.equal(await text("#load-stage"), "Starting the model");
  await open({ "/api/status": firstStart(45, NOTE) }, "#models");
  const note = await wait(async () => { const t = await text("#load-detail"); return /Windows Security/.test(t) && t; }, "first-start note");
  assert.equal(note, `45 s so far · ${NOTE}`);
  assert.equal(await text("#load-stage"), "Starting the model");
  await open({ "/api/status": firstStart(300, null) }, "#models");
  await wait(async () => await text("#load-detail") === "5 min 0 s so far", "no note on a later start, however long");
  pass("first-start-note", note);

  // 9d. A stop that outlasted stop-server.ps1's wait stays "Stopping", with the time and no Stop to press again.
  const stopping = `(s) => ({ ...s, stage: "stopping", ready: false, can_stop: false, can_start: false,
    message: "The engine is finishing its work and freeing the cards.", stop_elapsed: 185, stop_waiting: true,
    active: { profile: "minicpm5-2b-1card", model: "minicpm5-2b", title: "MiniCPM5-2B", requested_buses: [], port: 8000,
      devices: [], model_vram: {}, chat_model: "", monitor: "", monitor_key: "" } })`;
  await open({ "/api/status": stopping }, "#models");
  const still = await wait(async () => { const t = await text("#launch-message"); return /^Still stopping/.test(t) && t; }, "still stopping");
  assert.equal(still, "Still stopping · 3 min 5 s so far. The engine is finishing its work and freeing the cards.");
  assert(!(await visible("#load-progress")), "a stop is not shown as a load");
  assert(await evalPage($("#stop") + ".disabled"), "Stop is not offered again");
  assert.equal(await text("#connection"), "Stopping");
  pass("still-stopping", still);

  // 9e. A refused API-key reference clears as soon as the user edits the key field.
  await open({}, "#models");
  await evalPage(`(() => { const m = ${$("#launch-message")}; m.textContent = "API mode needs a user-managed key. Enter env:VARIABLE or file:PATH, or set api_key in Brilliance settings."; m.classList.add("error"); })()`);
  await evalPage(`(() => { const f = ${$("#api-auth")}; f.value = "env:MY_KEY"; f.dispatchEvent(new Event("input", { bubbles: true })); })()`);
  const cleared = await evalPage(`({ text: ${$("#launch-message")}.textContent, error: ${$("#launch-message")}.classList.contains("error") })`);
  assert.deepEqual(cleared, { text: "", error: false });
  await evalPage(`(() => { const m = ${$("#launch-message")}; m.textContent = "Another error the key field does not fix."; m.classList.add("error"); })()`);
  await evalPage(`${$("#api-auth")}.dispatchEvent(new Event("input", { bubbles: true }))`);
  assert.equal(await text("#launch-message"), "Another error the key field does not fix.");

  // 9e2. Opt-in BF16 sliding-window KV shows only for eligible INT8 Glimmer profiles, defaults off,
  // and is cleared on reset and on switching away, so a stale choice can never be sent.
  const glimmerCatalog = `(c) => {
    const eligible = c.profiles.find(p => p.profile === "minicpm5-2b-1card");
    for (const p of c.profiles) p.entries[0].detected = "C:/fixture/" + p.profile + ".rad";
    eligible.entries[0].swa_kv_plugin = "museglimmer_ktq";
    window.__swaProfile = eligible.profile;
    return c;
  }`;
  await open({ "/api/catalog": glimmerCatalog, "/api/model-file": "fake:() => ({plugins:{choices:[], required:false}})" });
  await evalPage(`document.querySelector('[data-filter="local"]').click()`);
  const glimmer = await evalPage("window.__swaProfile");
  assert(glimmer, "a mocked eligible Glimmer profile");
  const selectProfile = (name) => evalPage(`(() => {
    const row = [...document.querySelectorAll("#model-list [data-file]")]
      .find((r) => r.dataset.file.endsWith("/" + ${JSON.stringify(name)} + ".rad"));
    if (row) row.click();
    document.querySelector("#load-settings").open = true;
    return Boolean(row);
  })()`);
  assert(await selectProfile(glimmer), "the eligible profile row is shown");
  assert.equal(await text("#swa-kv-option"), "BF16 sliding-window KV");
  assert(await visible("#swa-kv-option"), "the checkbox shows for eligible INT8 Glimmer");
  assert(await visible("#swa-kv"), "the checkbox itself is visible");
  assert(await visible("#swa-kv-help"), "the help shows with the checkbox");
  const widths = await evalPage(`({ swa: ${$("#swa-kv")}.getBoundingClientRect().width,
    api: ${$("#api-mode")}.getBoundingClientRect().width })`);
  assert(widths.swa > 0 && widths.swa <= widths.api + 1, "compact checkbox width comparable to the API checkbox");
  assert(!(await evalPage($("#swa-kv") + ".checked")), "default off");
  assert.equal(await text("#advanced-summary"), "Defaults");
  await evalPage($("#swa-kv") + ".click()");
  assert(await evalPage($("#swa-kv") + ".checked"), "checkbox opt-in sticks");
  assert.equal(await text("#advanced-summary"), "SWA BF16");
  assert(await visible("#reset-preset"), "reset is offered for the opt-in");
  await evalPage($("#reset-preset") + ".click()");
  assert(!(await evalPage($("#swa-kv") + ".checked")), "reset clears the opt-in");
  assert(!(await visible("#reset-preset")), "reset hides once defaults are restored");
  await evalPage($("#swa-kv") + ".click()");
  const other = "qwen4-35b-1card-mtp";
  assert(await selectProfile(other), "the noneligible profile row is shown");
  assert(!(await visible("#swa-kv-option")), "the checkbox is hidden for noneligible profiles");
  assert(!(await visible("#swa-kv-help")), "the help is hidden for noneligible profiles");
  assert(!(await evalPage($("#swa-kv") + ".checked")), "switching clears the stale opt-in");
  pass("key-refusal-clears", "cleared on key input; other errors kept; Glimmer BF16 sliding-window KV opt-in, reset and noneligible hide");

  await open({}, "#chat");
  assert.equal(await evalPage($("#chat-mode") + ".value"), "chat");
  assert(!(await visible("#workspace-path")));
  await filter("#chat-mode", "agent");
  assert(await visible("#workspace-path"));
  assert(await evalPage($("#workspace-path") + ".required"));
  pass("chat-mode-choice", "agent workspace only");
  await press(".brand");
  await wait(() => evalPage('location.hash === "#models" && document.activeElement.id === "models-title"'),
    "brand link navigates from Chat to the Models heading");
  await press(".brand");
  assert(await evalPage('document.activeElement === document.querySelector(".brand")'),
    "repeating the Models fragment keeps focus on the brand link");

  for (const [width, height, mobile] of [[1280, 900, false], [390, 844, true]]) {
    await page.send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile });
    await open({}, "#chat");
    await wait(() => visible("#prompt"), `composer at ${width}px`);
    const shot = async (where) => {
      const box = await evalPage(`(() => {
        const inner = document.documentElement.clientWidth;
        const nodes = [...document.querySelectorAll("#chat-form, #chat-form button, #model-list .catalog-row, #verified-filters, .term")]
          .filter((n) => n.getClientRects().length);
        return { inner, scroll: document.documentElement.scrollWidth,
          right: Math.max(0, ...nodes.map((n) => n.getBoundingClientRect().right)),
          background: getComputedStyle(document.body).backgroundColor };
      })()`);
      assert(box.scroll <= box.inner, `horizontal scroll at ${width}px in ${where}: ${JSON.stringify(box)}`);
      assert(box.right <= box.inner + 0.5, `outside the viewport at ${width}px in ${where}: ${JSON.stringify(box)}`);
      assert.notEqual(box.background, "rgb(255, 255, 255)", "dark theme expected");
      const { data } = await page.send("Page.captureScreenshot", { format: "png" });
      report[`screenshot_${where}_${width}`] = data.length > 0;
    };
    await shot("chat");
    await evalPage("location.hash = '#models'");
    await wait(async () => (await evalPage(`document.querySelectorAll("#model-list .catalog-row").length`)) > 0, "list");
    await wait(() => visible("#model-list"), "Models visible");
    await shot("models");
    await press("#open-help");
    await evalPage('document.querySelectorAll("#help-tools details").forEach(item => item.open = true)');
    assert(await evalPage('document.querySelector("#help").scrollWidth <= document.querySelector("#help").clientWidth'),
      `expanded tool commands wrap at ${width}px`);
    await press('#help form[method="dialog"] button');
  }
  await page.send("Emulation.clearDeviceMetricsOverride");
  pass("qol-layout", "1280px and 390px, no horizontal scroll, dark");

  report.launch_calls = await calls("^/api/launch$");
  console.log(JSON.stringify(report));
} finally {
  page?.close();
  if (control) await Promise.race([control.send("Browser.close").catch(() => {}), exited]);
  control?.close();
  if (control) await exited;
}
