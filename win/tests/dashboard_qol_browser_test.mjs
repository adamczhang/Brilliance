// New-user help in Desktop, driven in headless Chromium (dashboard_qol_test.py): fit badges and the
// "fits my PC" filter, the first-run card for each card size, glossary terms, Help, load progress and
// a plain-language load failure, at desktop width and 390 px. Nothing is downloaded or loaded: the
// page's /api/status and /api/catalog replies are rewritten per scenario where the test needs a state
// the fixture can't reach (a 16 GB card, a load in progress, a failed load).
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
  async function open(patches = {}, hash = "#chat") {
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
  const adapters = (cards) => `(s) => ({ ...s, adapters: ${JSON.stringify(cards)} })`;
  const r9700 = { bus: 3, name: "AMD Radeon AI PRO R9700", bytes: 32 * GIB, integrated: false };
  const rx16 = { bus: 3, name: "AMD Radeon RX 9070 XT", bytes: 16 * GIB, integrated: false };
  const rx8 = { bus: 3, name: "AMD Radeon RX 7600", bytes: 8 * GIB, integrated: false };
  const igpu = { bus: 33, name: "AMD Radeon(TM) Graphics", bytes: 2 * GIB, integrated: true };
  const firstRun = async () => ({
    shown: await visible("#first-run"), title: await text("#first-run-title"), facts: await text("#first-run-facts"),
    main: await evalPage($("#first-run-start") + ".dataset.profile"),
    starter: await visible("#first-run-starter") ? await text("#first-run-starter") : null,
  });

  // 1. First run on a 32 GB card: the one-card Qwen4-35B, with MiniCPM5-2B as the quick test.
  await open();
  const big = await wait(async () => { const card = await firstRun(); return card.shown && card; }, "first-run card");
  assert.equal(big.main, "qwen4-35b-1card-df2", JSON.stringify(big));
  assert.match(big.title, /^Try Qwen4-35B/);
  assert.match(big.facts, /^39\.85 GiB download · one GPU/);
  assert.doesNotMatch(big.facts, /null|undefined/);
  assert.match(big.starter, /^Quick 3\.04 GiB test first: MiniCPM5-2B/);
  pass("first-run-32gb", `${big.main} + ${big.starter}`);

  // 2. A 16 GB card without the 16 GB profile in this build: MiniCPM5-2B only.
  await open({ "/api/status": adapters([rx16, igpu]) });
  const mid = await wait(async () => { const card = await firstRun(); return card.shown && card; }, "16 GB first-run card");
  assert.equal(mid.main, "minicpm5-2b-1card", JSON.stringify(mid));
  assert.equal(mid.starter, null);
  assert.match(mid.facts, /3\.04 GiB download, loads in seconds/);
  // ... and with it: the 16 GB profile, its host-RAM need, and the quick test.
  await open({
    "/api/status": adapters([rx16, igpu]),
    "/api/catalog": `(c) => { const base = c.profiles.find((p) => p.profile === "qwen4-35b-1card-df2");
      c.profiles.push({ ...base, profile: "qwen4-35b-1card-16g", title: "Qwen4-35B-A3B (16 GB card)", host_bytes: 40 * ${GIB} });
      return c; }`,
  });
  const card16 = await wait(async () => { const card = await firstRun(); return card.shown && card; }, "16 GB profile card");
  assert.equal(card16.main, "qwen4-35b-1card-16g", JSON.stringify(card16));
  assert.match(card16.facts, /needs about 40 GiB of system RAM/);
  assert.match(card16.starter, /^Quick 3\.04 GiB test first/);
  // A matching GPU cannot compensate for insufficient host RAM.
  await open({
    "/api/status": adapters([rx16, igpu]),
    "/api/catalog": `(c) => { const base = c.profiles.find((p) => p.profile === "qwen4-35b-1card-df2");
      c.profiles.push({ ...base, profile: "qwen4-35b-1card-16g", fit: { state: "short" } });
      return c; }`,
  });
  assert.equal((await firstRun()).main, "minicpm5-2b-1card");
  // ... and a small card: MiniCPM5-2B.
  await open({ "/api/status": adapters([rx8, igpu]) });
  const small = await wait(async () => { const card = await firstRun(); return card.shown && card; }, "small-card first-run card");
  assert.equal(small.main, "minicpm5-2b-1card");
  pass("first-run-by-card", "16 GB: MiniCPM without the 16g profile, 16g + quick test with it; 8 GB: MiniCPM");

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
    "destination: JSON.parse(init.body).destination || 'C:/fixture', free_bytes: 2000, confirmation: 'test'})" });
  await evalPage("Object.defineProperty(navigator,'clipboard',{value:{writeText:async text=>{window.__copied=text}}})");
  await press("#open-welcome");
  assert.equal(await evalPage($("#welcome-developer") + ".open"), false);
  await press("#welcome-developer > summary");
  assert(await evalPage($("#welcome-copy-command button") + ".classList.contains('secondary')"));
  await evalPage(`(() => { const box = ${$("#welcome-hide")}; box.focus(); box.click(); })()`);
  await wait(() => evalPage(`!${$("#welcome-hide")}.disabled && document.activeElement === ${$("#welcome-hide")}`),
    "restore focus after saving Welcome");
  assert(await visible("#welcome-copy"));
  await press("#welcome-copy");
  await wait(() => evalPage("Boolean(window.__copied)"), "copy prompt");
  for (const [selector, title] of [['[data-welcome-doc="server"]', "SERVER.md"], ["#welcome-readme", "README.txt"]]) {
    await press(selector);
    await wait(async () => await text("#welcome-document-title") === title && await visible("#welcome-text"), title);
  }
  await press("#welcome-close");
  await press("#open-settings");
  await press('#settings form[method="dialog"] button');
  await wait(() => evalPage("!document.querySelector('#settings').open"), "close settings");
  await press("#first-run-start");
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
  await press("#close-download");
  assert.equal(await calls("^/api/launch$"), 0);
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
    "/api/download-cancel": "fake:()=>({})" }, "#running-model");
  assert.match(await text("#download-rate"), /1 MiB \/ 2 GiB/);
  await press("#cancel-download");
  await wait(async () => await calls("^/api/download-cancel$") === 1, "cancel download");
  pass("welcome-and-folders", "guides, copy, settings, folder review, scan and download cancellation");

  // 3. The quick test opens the usual download review; cancelling downloads nothing and the card returns.
  await open();
  await wait(() => visible("#first-run-starter"), "quick test button");
  const priorStatus = await calls("^/api/status$");
  await evalPage("document.dispatchEvent(new Event('visibilitychange'))");
  await wait(async () => await calls("^/api/status$") > priorStatus, "status on return", 1500);
  assert(await evalPage(`(() => {
    ${$("#first-run-starter")}.click();
    return !${$("#models")}.hidden;
  })()`), "Local Models must be visible before the queued hashchange");
  await wait(() => evalPage($("#download") + ".open"), "download review");
  assert.equal(await evalPage("location.hash"), "#models");
  const review = await evalPage(`({ title: ${$("#download-title")}.textContent, confirm: ${$("#confirm-download")}.textContent,
    fit: ${$("#download-fit")}.textContent })`);
  assert.match(review.title, /MiniCPM5-2B/, JSON.stringify(review));
  assert.match(review.fit, /Likely fits/, JSON.stringify(review));
  await evalPage($("#close-download") + ".click()");
  await wait(() => evalPage("!" + $("#download") + ".open"), "review cancelled");
  assert.equal(await calls("^/api/launch$"), 0);
  await evalPage("location.hash = '#chat'");
  await wait(() => visible("#first-run"), "first-run card back after cancel");
  pass("first-run-review", `${review.title}; cancelled, no launch`);

  // 3b. The first run opens the chat when the model is ready, even when a status poll sent before the
  // launch answers "idle" after it (the race the live walk hit). Launch and readiness are faked.
  const launchFake = `fake:async () => { window.__launchPending = true; await new Promise((r) => setTimeout(r, 2300));
    window.__launchPending = false; window.__launched = true; return { ok: true }; }`;
  const statusRace = `async (s) => {
    if (window.__launchPending) { await new Promise((r) => setTimeout(r, 1500)); return s; }
    if (!window.__launched) return s;
    return { ...s, stage: "ready", ready: true, message: "", generation: s.generation + 1, can_start: false, can_stop: true,
      models: ["minicpm5-2b"], active: { profile: "minicpm5-2b-1card", model: "minicpm5-2b", title: "MiniCPM5-2B",
        requested_buses: [3], port: 8000, devices: [], model_vram: null, chat_model: "minicpm5-2b", monitor: "", monitor_key: "" } };
  }`;
  await open({ "/api/launch": launchFake, "/api/status": statusRace, "/api/chat": "fake:() => ({ session: null })",
    "/api/chat/session": "fake:init => ({ ok: true })" });
  await wait(() => visible("#first-run-starter"), "quick test button (race)");
  await evalPage($("#first-run-starter") + ".click()");
  await wait(() => evalPage($("#download") + ".open && !" + $("#confirm-download") + ".disabled"), "download review (race)");
  await evalPage($("#confirm-download") + ".click()");
  await wait(() => calls("^/api/chat/session$"), "chat created after ready", 20_000);
  await wait(() => visible("#chat"), "first-run opens Sandbox");
  assert.equal(await calls("^/api/launch$"), 1);
  await evalPage("location.hash = '#models'");
  await press("#open-chat");
  await wait(() => visible("#chat"), "explicit chat button opens Sandbox");
  assert.equal(await calls("^/api/chat/session$"), 2);
  pass("first-run-opens-chat", "a stale idle poll during the launch doesn't disarm it; ready opens the chat");

  // 4. Recommended: fit badges, a starter tag, and the 4-card profile hidden until asked for.
  await evalPage("location.hash = '#models'");
  await evalPage(`${$('[data-filter="recommended"]')}.click()`);
  const rows = () => evalPage(`[...document.querySelectorAll("#model-list .catalog-row")].map((row) => ({
    profile: row.dataset.profile, badge: row.querySelector(".fit-badge")?.textContent || "",
    start: Boolean(row.querySelector(".start-here")), reason: row.querySelector(".fit-reason")?.textContent || "" }))`);
  const fitting = await wait(async () => { const list = await rows(); return list.length && list; }, "recommended rows");
  assert(fitting.every((row) => row.badge === "Likely fits"), JSON.stringify(fitting));
  assert(!fitting.some((row) => row.profile === "flashnext-4card"), "a 4-card profile shown on a one-card PC");
  assert(fitting.find((row) => row.profile === "minicpm5-2b-1card")?.start, "starter not marked");
  assert.equal(await text("#model-list > p.hint"), "Host memory estimated: machine report unavailable. Pin caps are unknown.");
  assert.match(await evalPage(`[...document.querySelectorAll("#model-list p.hint")].map((n) => n.textContent).join(" ")`),
    /1 model that needs more hardware is hidden\./);
  await evalPage($("#show-unfit") + ".click()");
  const all = await wait(async () => { const list = await rows(); return list.some((row) => row.profile === "flashnext-4card") && list; }, "unfit shown");
  const four = all.find((row) => row.profile === "flashnext-4card");
  assert.equal(four.badge, "Needs more hardware");
  assert.equal(four.reason, "Needs 4 GPUs (this PC has 1).");
  await evalPage($("#show-unfit") + ".click()");
  await evalPage(`${$('[data-filter="local"]')}.click()`);
  assert.match(await text("#model-list"), /^No model files on this PC yet\./);
  assert.doesNotMatch(await text("#model-list"), /Host memory estimated|Pin caps/);
  assert(!(await visible("#fit-toggle")), "the filter shows outside Recommended");
  await evalPage(`${$('[data-filter="recommended"]')}.click()`);
  pass("fit-badges", `${fitting.length} fit, 4-card hidden then "${four.reason}"`);

  // 5. The GPU picker doesn't offer the integrated GPU.
  await evalPage(`document.querySelector('#model-list .catalog-row[data-profile="minicpm5-2b-1card"]').click()`);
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

  // 7. Help opens the desktop guide at its Glossary section.
  await evalPage($("#open-help") + ".click()");
  await wait(() => evalPage($("#welcome") + ".open && !" + $("#welcome-document") + ".hidden"), "Help guide");
  const help = await evalPage(`({ title: ${$("#welcome-document-title")}.textContent, focus: document.activeElement?.dataset?.section || "",
    focusText: document.activeElement?.textContent || "", welcome: ${$("#welcome-start")}.textContent })`);
  assert.equal(help.title, "DASHBOARD.md");
  assert.equal(help.focus, "glossary", JSON.stringify(help));
  assert.equal(help.welcome, "Get started");
  assert(await evalPage(`/Coming from LM Studio or llama\\.cpp/.test(${$("#welcome-text")}.textContent)`));
  await evalPage($("#welcome-close") + ".click()");
  assert(await evalPage(`document.activeElement === ${$("#open-help")}`), "Help regained focus");
  pass("help-glossary", "Help opens DASHBOARD.md at Glossary");

  // 8. A load in progress shows the engine's phase and bytes, and no red error.
  const loading = `(s) => ({ ...s, stage: "loading", ready: false, message: "Starting the model. Chat opens when it is ready.",
    load_elapsed: 75, load_progress: { phase: "reading", read_bytes: ${GIB}, total_bytes: ${3 * GIB} } })`;
  await open({ "/api/status": loading }, "#running-model");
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
  await open({ "/api/status": failed }, "#running-model");
  const cause = await wait(async () => { const t = await text("#running-message"); return /^previous-model · Loading failed/.test(t) && t; }, "failure cause");
  assert.equal(cause, "previous-model · Loading failed. The model didn't fit in GPU memory. Choose a smaller model or a shorter context. The startup log below has the details.");
  assert(await evalPage($("#running-message") + ".classList.contains('error')"));
  await wait(() => visible("#model-list .catalog-row"), "library available after failed load");
  await evalPage($("#model-list .catalog-row") + ".click()");
  assert.equal(await text("#launch-message"), "", "the next selection does not inherit an engine error");
  assert.equal(await text("#running-message"), cause);
  assert.match(await text("#last-attempt-info"), /previous-model.*GPU memory/);
  assert(!(await visible("#load-progress")));
  pass("load-failure-cause", "vram cause and next step");

  // 9b. Small contexts: the hint under Context tokens below 16,384 (typed or the profile's default), and
  // the Sandbox notice for a loaded context below 12,288 (can't chat) or 20,480 (short chats only).
  await open({ "/api/catalog": `(c) => { const p = c.profiles.find((x) => x.profile === "minicpm5-2b-1card");
    p.entries[0].defaults["max-model-len"] = 8192; return c; }` }, "#models");
  await wait(async () => (await evalPage(`document.querySelectorAll("#model-list .catalog-row").length`)) > 0, "list (context hint)");
  await evalPage(`${$('[data-filter="all"]')}.click()`);
  await evalPage(`document.querySelector('#model-list .catalog-row[data-profile="minicpm5-2b-1card"]').click()`);
  await evalPage($("#context-picker") + ".open = true");
  const hint = async (value) => {
    await evalPage(`(() => { const f = ${$("#context")}; f.value = ${JSON.stringify(value)}; f.dispatchEvent(new Event("input")); })()`);
    return visible("#context-hint");
  };
  assert.equal(await evalPage($("#context") + ".placeholder"), "8192");
  assert(await hint(""), "the profile's 8,192 default shows the hint");
  assert(!(await hint("32768")), "32,768 typed hides the hint");
  assert(await hint("16383"), "16,383 typed shows the hint");
  assert(!(await hint("16384")), "16,384 typed hides the hint");
  assert.match(await text("#context-hint"), /about 6K tokens in Chat or 9K in Agent mode before your first message/);
  const withContext = (tokens) => `(c) => c && ({ ...c, local: true, model_context: ${tokens} })`;
  const notices = {};
  for (const tokens of [8192, 16384, 32768]) {
    await open({ "/api/chat": withContext(tokens) }, "#chat");
    await delay(400);
    notices[tokens] = await visible("#context-size-note") ? await text("#context-size-note") : "";
  }
  assert.match(notices[8192], /^This model is loaded with 8,192 tokens of context\. .*Replies may fail/, notices[8192]);
  assert.match(notices[16384], /^This model is loaded with 16,384 tokens of context, enough for short chats only/, notices[16384]);
  assert.equal(notices[32768], "");
  await open({ "/api/chat": withContext(8192) }, "#chat");
  await wait(() => visible("#context-size-note"), "small-context notice");
  await evalPage($("#context-size-note button") + ".click()");
  await wait(async () => await evalPage("location.hash") === "#models" && await evalPage($("#context-picker") + ".open"), "Local Models with Context open");
  pass("small-context-warnings", "hint at <16,384; notice at 8,192 and 16,384, none at 32,768; button opens Context");

  // 9c. The first start of an unpacked copy shows the launcher's note (dashboard.py first_start_note: the
  // launcher's decision and its 20 s of engine-log silence) beside the time, in "Starting the model".
  const NOTE = "Windows Security is checking the new files. This happens once after unpacking and can take a few minutes.";
  const firstStart = (seconds, note) => `(s) => ({ ...s, stage: "loading", ready: false, message: "Starting the model. Chat opens when it is ready.",
    load_elapsed: ${seconds}, load_progress: null, first_start_note: ${JSON.stringify(note)} })`;
  await open({ "/api/status": firstStart(12, null) }, "#running-model");
  await wait(() => visible("#load-progress"), "load progress (first start)");
  assert.equal(await text("#load-detail"), "12 s so far");
  assert.equal(await text("#load-stage"), "Starting the model");
  await open({ "/api/status": firstStart(45, NOTE) }, "#running-model");
  const note = await wait(async () => { const t = await text("#load-detail"); return /Windows Security/.test(t) && t; }, "first-start note");
  assert.equal(note, `45 s so far · ${NOTE}`);
  assert.equal(await text("#load-stage"), "Starting the model");
  await open({ "/api/status": firstStart(300, null) }, "#running-model");
  await wait(async () => await text("#load-detail") === "5 min 0 s so far", "no note on a later start, however long");
  pass("first-start-note", note);

  // 9d. A stop that outlasted stop-server.ps1's wait stays "Stopping", with the time and no Stop to press again.
  const stopping = `(s) => ({ ...s, stage: "stopping", ready: false, can_stop: false, can_start: false,
    message: "The engine is finishing its work and freeing the cards.", stop_elapsed: 185, stop_waiting: true,
    active: { profile: "minicpm5-2b-1card", model: "minicpm5-2b", title: "MiniCPM5-2B", requested_buses: [], port: 8000,
      devices: [], model_vram: {}, chat_model: "", monitor: "", monitor_key: "" } })`;
  await open({ "/api/status": stopping }, "#running-model");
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
  pass("key-refusal-clears", "cleared on key input; other errors kept");

  // 9f. New chats default to Chat: no / and @ hints in the composer; Agent brings them back.
  await open({}, "#chat");
  assert.equal(await evalPage($("#chat-mode") + ".value"), "chat");
  const chatHint = await evalPage($("#prompt") + ".placeholder");
  assert.match(chatHint, /^Message /);
  assert.doesNotMatch(chatHint, /commands|@ files/);
  await evalPage(`(() => { const s = ${$("#chat-mode")}; s.value = "agent"; s.dispatchEvent(new Event("change")); })()`);
  assert.equal(await evalPage($("#prompt") + ".placeholder"), "Message Goose · / commands · @ files");
  assert.match(await evalPage(`document.getElementById(${$("#chat-mode")}.getAttribute("aria-describedby")).textContent`), /plain chat\. Switch to Agent for tools, subagents and extensions.*Switching an open chat applies from your next message, and the model re-reads the conversation once\. New chats start in Chat\./);
  pass("chat-mode-choice", `Chat default ("${chatHint}"), Agent shows the / and @ hints`);

  // 10. Layout: 1280 px and 390 px, no horizontal scroll, dark, the first-run card and the list inside.
  for (const [width, height, mobile] of [[1280, 900, false], [390, 844, true]]) {
    await page.send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile });
    await open();
    await wait(() => visible("#first-run"), `first-run card at ${width}px`);
    const shot = async (where) => {
      const box = await evalPage(`(() => {
        const inner = document.documentElement.clientWidth;
        const nodes = [...document.querySelectorAll("#first-run, #first-run button, #model-list .catalog-row, #model-list .fit-badge, .term")]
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
    await evalPage(`document.querySelector('#models .term[data-term="profile"]').click()`);
    await shot("models");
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
