// Desktop density, driven in headless Chromium (dashboard_density_test.py) over the checkout's own catalog on a
// four-card PC: family groups in All, the pipeline command, the short Load button and GPU summary, the one
// scan line, glossary marks beside their fields, and History's model titles and one-click load. Launches,
// chats and saved chats are faked in the page; nothing is downloaded or started.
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

  let injected;
  async function open(patches = {}, hash = "#models") {
    if (injected) await page.send("Page.removeScriptToEvaluateOnNewDocument", { identifier: injected });
    ({ identifier: injected } = await page.send("Page.addScriptToEvaluateOnNewDocument", { source: wrapper(patches) }));
    await page.send("Page.navigate", { url: "about:blank" });
    await wait(() => evalPage("location.href === 'about:blank' && document.readyState === 'complete'").catch(() => false), "blank page");
    await page.send("Page.navigate", { url: url + hash });
    await wait(() => evalPage("document.readyState === 'complete' && Array.isArray(window.__log)").catch(() => false), "page load");
    await wait(async () => await calls("^/api/status$") > 0 && await calls("^/api/catalog$") > 0, "status and catalog", 30_000);
    await wait(() => evalPage(`document.querySelectorAll("#model-list .catalog-row").length > 0`), "catalog rows", 30_000);
    await delay(300);
  }
  const clickRow = (profile) => evalPage(`(() => { const row = ${$(`#model-list .catalog-row[data-profile="${profile}"]`)};
    if (!row) return false; row.click(); return true; })()`);

  // 1. All groups a family under one header; its rows say what sets them apart, and no row shows a file name.
  await open();
  await evalPage(`${$('[data-filter="all"]')}.click()`);
  await wait(() => evalPage(`[...document.querySelectorAll("#model-list h3.catalog-family")].some((h) => h.textContent === "Mistral Medium 3.5 128B")`),
    "Mistral family header");
  const mistral = await evalPage(`(() => {
    const head = [...document.querySelectorAll("#model-list h3.catalog-family")].find((h) => h.textContent === "Mistral Medium 3.5 128B");
    const rows = [];
    for (let n = head.nextElementSibling; n && n.matches(".catalog-row.in-family"); n = n.nextElementSibling)
      rows.push({ profile: n.dataset.profile, label: n.querySelector("strong").textContent, tip: n.title });
    return rows; })()`);
  const labels = Object.fromEntries(mistral.map((row) => [row.profile, row.label]));
  assert.equal(labels["mistral-medium-35-4card"], "Mistral Medium 3.5 128B", JSON.stringify(mistral));
  assert(!mistral.some(row => row.label === "Recommended"), "Mistral is Preview");
  assert.equal(labels["mistral-medium-35-4card-eagle"], "EAGLE drafter");
  assert.equal(labels["mistral-medium-35-4card-vision"], "pictures");
  assert.equal(mistral[0].profile, "mistral-medium-35-4card", "the base profile leads this Preview family");
  assert.equal(mistral.find((row) => row.profile === "mistral-medium-35-4card-eagle").tip, "Mistral Medium 3.5 128B · EAGLE drafter");
  const raw = await evalPage(`[...document.querySelectorAll("#model-list .catalog-row")].filter((row) =>
    row.querySelector("strong").textContent === (row.dataset.profile || "").split("/").pop()).map((row) => row.dataset.profile)`);
  assert.deepEqual(raw.filter((name) => name !== "sandbox"), []);
  for (const variant of ["pool36", "heat36"]) {
    assert(await clickRow("deepseek41-4card-" + variant));
    assert(await visible("#profile-summary strong"));
    assert.match(await text("#profile-summary"), /42 GiB.*80 GiB/);
  }
  assert(await clickRow("deepseek41-4card-wave4"));
  assert.match(await text("#profile-summary"), /52 GiB.*90 GiB/);
  pass("family-groups", `${mistral.length} Mistral rows: ${mistral.map((row) => row.label).join(", ")}`);

  // 2. A pipeline profile shows its serve-pipe command with Copy, not load controls it can't use. Its model is
  // marked on this PC at a path with a quote in it.
  await open({ "/api/catalog": `(c) => { for (const p of c.profiles) if (p.profile === "qwen4-35b-pp2tp2")
    p.entries[0].detected = "C:\\\\Bob's models\\\\q.rad"; return c; }` });
  await evalPage(`${$('[data-filter="all"]')}.click()`);
  assert(await clickRow("qwen4-35b-pp2tp2"), "the pipeline profile lists in All");
  await wait(() => visible("#pipeline-command"), "pipeline command");
  const command = await text("#pipeline-command-text");
  assert.match(command, /^\.\\tools\\serve-pipe\.ps1 -Profile qwen4-35b-pp2tp2 -First 3,6 -Last 9,32 -Model /, command);
  assert(command.endsWith(" -Model 'C:\\Bob''s models\\q.rad'"), "the detected file, quoted for PowerShell");
  assert(!(await visible("#start")) && !(await visible("#review-download")) && !(await visible("#launch .load-options")));
  assert.match(await text("#load-blocked"), /^This pipeline profile runs on two GPU pairs/);
  assert(await evalPage(`${$("#load-blocked")}.getBoundingClientRect().bottom <=
    ${$("#pipeline-command")}.getBoundingClientRect().top`), "pipeline instructions precede the command");
  assert.equal(await evalPage(`[...${$("#pipeline-command")}.querySelectorAll("button")].map((b) => b.textContent).join()`), "Copy command");
  pass("pipeline-command", command);

  // 3. Short buttons and GPU summary, the full text in their tooltips. MiniCPM is marked on this PC.
  const detected = `(c) => { for (const p of c.profiles) if (p.profile === "minicpm5-2b-1card") {
    p.entries[0].detected = "C:\\\\fake\\\\minicpm5-2b-iq8r.rad"; p.entries[0].detected_bytes = ${3.04 * 1024 ** 3}; }
    return c; }`;
  const patches = { selected: "fast", required: false, reason: "From profile",
    choices: [{ id: "fast", label: "Fast patch" }, { id: "other", label: "Other patch" }] };
  const detectedFile = `fake:() => ({ bytes: 3200000000, plugins: ${JSON.stringify({ ...patches, choices: patches.choices.slice(0, 1) })} })`;
  const choosePatch = (value, selector = "#plugin") => evalPage(`(() => {
    const select = ${$(selector)};
    select.value = ${JSON.stringify(value)};
    select.dispatchEvent(new Event("change", { bubbles: true }));
    return select.value;
  })()`).then((actual) => assert.equal(actual, value));
  const lastFileQuery = () => evalPage(`Object.fromEntries(new URL(window.__log.findLast(
    r => r.address.startsWith("/api/model-file?") && r.method === "GET").address, location.href).searchParams)`);
  await open({
    "/api/catalog": detected, "/api/model-file": detectedFile,
    "/api/model-memory-estimate": "fake:async () => { await new Promise(r => window.__finishPlan = r); throw new Error('Old plan'); }",
    "/api/launch": "fake:() => ({})",
  });
  await evalPage(`${$('[data-filter="all"]')}.click()`);
  assert(await clickRow("minicpm5-2b-1card"), "MiniCPM lists");
  await wait(() => visible("#start"), "Load button");
  const start = await evalPage(`({ text: ${$("#start")}.textContent, title: ${$("#start")}.title })`);
  assert.equal(start.text, "Load", JSON.stringify(start));
  assert.equal(start.title, "Load MiniCPM5-2B");
  await wait(async () => await text("#memory-summary") === "Select a GPU to estimate", "automatic GPU hint");
  await evalPage(`${$("#device-picker")}.open = true`);
  await evalPage(`(() => { const input = ${$("#buses")}; input.value = "9"; input.dispatchEvent(new Event("input")); })()`);
  await delay(200);
  const gpu = await evalPage(`({ text: ${$("#selected-devices")}.textContent, title: ${$("#selected-devices")}.title })`);
  assert.match(gpu.text, /R9700 · bus 9 · 31\.9 GiB/, JSON.stringify(gpu));
  assert.doesNotMatch(gpu.text, /AMD Radeon AI PRO|PCI bus/);
  assert.match(gpu.title, /AMD Radeon AI PRO R9700 · PCI bus 9/);
  await wait(() => visible("#patch-picker"), "detected file patch choices");
  assert.equal(await evalPage($("#patch-picker") + ".open"), false);
  await evalPage($("#patch-picker") + ".open = true");
  assert.deepEqual(await lastFileQuery(), { path: "C:\\fake\\minicpm5-2b-iq8r.rad", plugins_for: "minicpm5-2b-1card" });
  assert.match(await text("#plugin option:checked"), /Profile default.*Fast patch/);
  assert.match(await text("#patch-status"), /From profile/);
  await choosePatch("auto");
  await evalPage(`${$("#estimate-memory")}.click()`);
  await wait(() => evalPage("Boolean(window.__finishPlan)"), "held Auto estimate");
  await choosePatch("off");
  await evalPage("window.__finishPlan()");
  await wait(() => evalPage(`!${$("#estimate-memory")}.disabled`), "old estimate dropped");
  assert.doesNotMatch(await text("#estimate-status"), /Old plan/);
  await evalPage(`${$("#start")}.click()`);
  await wait(() => calls("^/api/launch$"), "explicit Off launch");
  assert.deepEqual(await evalPage(`window.__log.filter(r => ["/api/model-memory-estimate", "/api/launch"].includes(r.address))
    .map(r => [JSON.parse(r.body).model_path, JSON.parse(r.body).plugin])`), [["", "auto"], ["", "off"]]);
  pass("short-buttons", `${start.text} (${start.title}); ${gpu.text}`);

  // An architecture supplied by the profile cannot be turned off like a kernel patch.
  const fixed = { selected: "looper", fixed: true, required: false, reason: "Choose a stock profile",
    choices: [{ id: "looper", label: "Radiance Looper" }] };
  const looperProfiles = ["flashnext-2card-looper", "flashnext-4card-looper", "qwen4-35b-1card-df2-hc-cascade"];
  await open({ "/api/catalog": `(c) => {
    for (const p of c.profiles) if (${JSON.stringify(looperProfiles)}.includes(p.profile))
      p.entries[0].detected = "C:/fake/" + p.profile + ".rad";
    return c;
  }`, "/api/model-file": `fake:() => ({ bytes: 3200000000, plugins: ${JSON.stringify(fixed)} })` });
  await evalPage(`${$('[data-filter="all"]')}.click()`);
  for (const name of looperProfiles) {
    assert(await clickRow(name), name);
    await wait(async () => await calls("^/api/model-file") > 0 && (await lastFileQuery()).plugins_for === name &&
      await evalPage(`${$("#patch-summary")}.textContent === "Radiance Looper"`), "fixed patch for " + name);
    assert(await evalPage(`${$("#plugin")}.disabled && ${$("#plugin")}.options.length === 1 && !${$("#plugin")}.value`));
    assert.match(await text("#patch-status"), /Choose a stock profile/);
  }

  // BetterBench uses the same picker independently. Never send an unresolved choice to admission.
  await open({
    "/api/catalog": `(c) => { c.default_profile = "minicpm5-2b-1card";
      const data = (${detected})(c);
      data.profiles.push({ ...data.profiles.find(p => p.profile === c.default_profile), profile: "custom/my-local" });
      return data; }`,
    "/api/model-file": `fake:() => ({ plugins: ${JSON.stringify({ ...patches, selected: "auto", required: true })} })`,
    "/api/benchmarks": "fake:() => ({ runs: [], scheduled: false })",
    "/api/benchmarks/start": "fake:() => ({})",
  }, "#benchmarks");
  await wait(() => evalPage(`${$("#bench-plugin")}.required`), "benchmark ambiguity");
  assert.equal(await evalPage(`${$("#bench-profile")}.value`), "minicpm5-2b-1card");
  assert.equal(await evalPage(`Boolean(${$('#bench-profile option[value="qwen4-35b-pp2tp2"]')})`), false);
  assert(await evalPage(`${$("#bench-launch")}.disabled`));
  assert.match(await text('#bench-profile option[value="custom/my-local"]'), /Custom.*my-local/);
  assert(!(await evalPage(`[...${$("#bench-plugin")}.options].some(o => o.value === "auto")`)));
  assert(await evalPage(`${$("#bench-launch")}.disabled && !${$("#bench-plugin")}.validity.valid`));
  await evalPage(`${$("#bench-launch")}.click()`);
  assert.equal(await calls("^/api/benchmarks/start$"), 0);
  for (const choice of ["off", "other"]) {
    await choosePatch(choice, "#bench-plugin");
    await wait(() => evalPage(`!${$("#bench-launch")}.disabled`), "benchmark choice ready");
    await evalPage(`${$("#bench-launch")}.click()`);
  }
  assert.deepEqual(await evalPage(`window.__log.filter(r => r.address === "/api/benchmarks/start")
    .map(r => JSON.parse(r.body).plugin)`), ["off", "other"]);
  pass("benchmark-patches", "pipeline omitted, ambiguous Auto blocked, Off and alternative submitted");

  // 4. One scan line: the scope is in its tooltip, not a line of its own; a cancelled scan says what's shown.
  const scan = (phase) => `fake:() => ({ phase: "${phase}", scope: "known", roots: ["D:\\\\models\\\\hf"], folders: 12, found: 3,
    folder: "D:\\\\models\\\\hf\\\\a", cancelling: false })`;
  await open({ "/api/model-scan": scan("scanning") });
  await wait(() => visible("#scan-progress"), "scan line");
  assert(!(await visible("#scan-scope")));
  assert.match(await text("#scan-progress"), /^Scanning D:\\models\\hf\\a · 12 folders · 3 local models$/);
  assert.match(await evalPage(`${$("#scan-progress")}.title`), /^Scan scope: .*D:\\models\\hf$/);
  await open({ "/api/model-scan": scan("cancelled") });
  await wait(async () => (await text("#scan-progress")) === "Scan cancelled · last catalog shown", "cancelled line");
  pass("scan-line", "scope in the tooltip; cancelled line");

  // 5. Glossary marks sit beside their fields; no separate terms row.
  assert(!(await evalPage(`Boolean(${$("#load-settings .terms")})`)));
  for (const [field, term] of [["context", "context"], ["parallel", "parallel"], ["drafting", "drafting"]]) {
    assert(await evalPage(`Boolean(${$(`#${field}`)}.closest("label").querySelector('[data-glossary="${term}"]'))`), field);
  }
  pass("glossary-inline", "context, parallel, drafting");

  // An unmatched scan row chooses a preset explicitly. All file and engine requests stay in this page.
  const swift = "D:\\Bob's models\\Swift Qwen4 35B & full.rad";
  const second = "E:\\other\\Swift Qwen4 35B & full.rad";
  const preset = "qwen4-35b-1card-df2";
  const variant = "qwen4-35b-1card-mtp";
  const files = [swift, second].map((path) => ({ path, name: path.split("\\").at(-1),
    bytes: 20 * 1024 ** 3, profile: null, preset_family: "qwen4-35b", preset_scale: "35b" }));
  files.push({ name: "exact.rad", path: "D:\\exact.rad", bytes: 1024, profile: preset });
  const localPatches = {
    "/api/catalog": `(c) => {
      c.local_models = ${JSON.stringify(files)};
      const base = c.profiles.find(p => p.profile === ${JSON.stringify(preset)});
      c.native_profile = { ...base, profile: "native-local", title: "Native", downloads: [], missing_companions: [],
        entries: [{ ...base.entries[0], configured: "", detected: "" }] };
      for (const p of c.profiles) if ([${JSON.stringify(preset)}, ${JSON.stringify(variant)}].includes(p.profile)) {
        p.preset_family = "qwen4-35b"; p.preset_scale = "35b";
        p.entries[0].detected = p.profile === ${JSON.stringify(preset)} ? "D:\\\\exact.rad" : null;
      }
      return c;
    }`,
    "/api/model-file": `fake:async () => {
      if (window.__refuse) throw new Error("Different architectures");
      const plugins = ${JSON.stringify(patches)};
      if (window.__hold) {
        window.__hold = false;
        await new Promise(resolve => window.__releaseFile = resolve);
        plugins.reason = "Stale file";
      } else if (window.__ambiguous) {
        Object.assign(plugins, { selected: "auto", required: true, reason: "Multiple matches" });
      }
      return { bytes: 21474836480, plugins };
    }`,
    "/api/model-memory-estimate": "fake:() => ({ generation: -1 })",
    "/api/launch": "fake:(init) => { window.__running = JSON.parse(init.body); return {}; }",
    "/api/status": `(s) => !window.__running ? { ...s, generation: window.__stopped ? 12 : 10 } :
      { ...s, stage: "ready", ready: true, can_start: false, can_stop: true, generation: 11,
        active: { plugin: "fast", ...window.__running, devices: [], requested_buses: [9], title: "Qwen4", model: "qwen4" } }`,
    "/api/switch-check": "fake:() => ({})",
    "/api/stop": "fake:() => { window.__running = null; window.__stopped = true; return { generation: 12 }; }",
  };
  await open({ ...localPatches, "/api/benchmarks": "fake:() => ({ runs: [], scheduled: true })" }, "#benchmarks");
  await wait(() => visible('#bench-cards [data-bus="9"]'), "scheduled card choices");
  const benchFileLabels = await evalPage("[...document.querySelector('#bench-local').options].map(o => o.textContent)");
  for (const path of [swift, second]) assert(benchFileLabels.some(label => label.includes(path)), "same-name paths shown");
  assert(await evalPage("document.querySelector('#bench-launch').disabled"), "scheduled run needs buses");
  for (const bus of [9, 3]) await evalPage(`document.querySelector('#bench-cards [data-bus="${bus}"]').click()`);
  assert.equal(await evalPage("document.querySelector('#bench-buses').value"), "9,3", "button order preserved");
  assert.equal(await calls("^/api/benchmarks/start$"), 0);
  await open(localPatches);
  const chooseRow = (index) => evalPage(`document.querySelectorAll("#model-list [data-file]")[${index}].click()`);
  const choosePreset = (name) => evalPage(`(() => {
    const select = ${$("#local-preset")}; select.value = ${JSON.stringify(name)};
    select.dispatchEvent(new Event("change", { bubbles: true }));
  })()`);
  const canLoad = () => evalPage(`!${$("#launch")}.hidden && !${$("#start")}.hidden && !${$("#start")}.disabled`);
  await evalPage(`${$('[data-filter="local"]')}.click()`);
  await chooseRow(2);
  assert.equal(await evalPage(`${$("#model-path")}.value`), files[2].path);
  assert.equal(await evalPage(`${$("#local-preset")}.value`), preset);
  await wait(canLoad, "matched default");
  assert.deepEqual(await lastFileQuery(), { path: files[2].path, preset, plugins_for: preset });
  await evalPage("window.__hold = true");
  await choosePreset("native-local");
  await wait(() => evalPage("Boolean(window.__releaseFile)"), "held native lookup on matched file");
  assert(!(await canLoad()));
  assert.deepEqual(await lastFileQuery(), { path: files[2].path, preset: "native-local", plugins_for: "native-local" });
  await chooseRow(0);
  assert(await evalPage(`document.activeElement === ${$("#local-preset")} && !${$("#local-preset")}.value`));
  assert(!(await visible("#launch")));
  assert.match(await text("#local-preset-hint"), /unverified/);
  const similar = await evalPage(`[...document.querySelectorAll("#local-preset optgroup:first-of-type option")].map(o => o.value)`);
  assert(similar.includes(preset) && similar.includes(variant));
  assert(!(await evalPage(`[...${$("#local-preset")}.options].some(o => o.value.includes("pp2tp2"))`)));
  await evalPage("window.__ambiguous = true");
  await choosePreset("native-local");
  await wait(async () => (await text("#patch-status")).includes("Multiple matches"), "native ambiguity");
  await evalPage("window.__releaseFile(); new Promise(resolve => setTimeout(resolve, 0))");
  assert.match(await text("#patch-status"), /Multiple matches/);
  assert.deepEqual(await lastFileQuery(), { path: swift, preset: "native-local", plugins_for: "native-local" });
  assert(await evalPage(`${$("#plugin")}.required && ${$("#plugin")}.labels[0].textContent === "Model patch"`));
  await evalPage(`(() => { const b = ${$("#buses")}; b.value = "9"; b.dispatchEvent(new Event("input")); })()`);
  assert(!(await canLoad()));
  assert(await evalPage(`${$("#estimate-memory")}.disabled`));
  assert(!(await evalPage("document.querySelector('#plugin option[value=auto]') !== null")));
  assert(!(await canLoad()));
  await choosePatch("off");
  assert(await canLoad());
  await choosePatch("other");
  assert(await canLoad());
  await evalPage("document.querySelector('#plugin').focus()");
  for (const type of ["keyDown", "keyUp"]) {
    await page.send("Input.dispatchKeyEvent", { type, key: "Tab", code: "Tab", windowsVirtualKeyCode: 9 });
  }
  assert.equal(await evalPage("document.activeElement.id"), "start", "required patch then primary action");
  assert(await evalPage(`!${$("#estimate-memory")}.disabled`));
  await evalPage("window.__ambiguous = false; window.__refuse = true");
  await choosePreset("minicpm5-2b-1card");
  await wait(async () => (await text("#load-blocked")).includes("Different architectures"), "architecture refusal");
  assert(!(await canLoad()));
  await evalPage("window.__refuse = false");
  await choosePreset(variant);
  await wait(canLoad, "preset without a detected model");
  assert.equal(await evalPage(`${$("#plugin")}.value`), "");
  await choosePreset(preset);
  await wait(canLoad, "selected override");
  assert(await evalPage("document.querySelector('#plugin option[value=auto]') === null"), "Auto cannot resolve competing patches");
  await choosePatch("");
  await wait(canLoad, "profile selection restored");
  await evalPage(`(() => { const b = ${$("#buses")}; b.value = "9"; b.dispatchEvent(new Event("input")); })()`);
  assert.equal(await evalPage(`${$("#model-path")}.value`), swift);
  assert.equal(await calls("^/api/(launch|switch-check|stop|model-memory-estimate)$"), 0);
  await evalPage(`${$("#estimate-memory")}.click()`);
  await wait(() => calls("^/api/model-memory-estimate$"), "override estimate");
  await wait(canLoad, "estimate finished");
  await evalPage(`${$("#start")}.click()`);
  await wait(async () => (await text("#start")) === "Running", "first variant running");
  await chooseRow(1);
  await choosePreset(preset);
  await wait(canLoad, "switch to another file on the same preset");
  assert.equal(await text("#start"), "Switch");
  await choosePatch("other");
  await evalPage(`${$("#start")}.click()`);
  await wait(async () => (await calls("^/api/launch$")) === 2, "queued switch launch");
  const operations = await evalPage(`window.__log.filter(r => ["/api/model-memory-estimate", "/api/launch",
    "/api/switch-check", "/api/stop"].includes(r.address)).map(r => [r.address, JSON.parse(r.body)])`);
  assert.deepEqual(operations.map(([path]) => path), ["/api/model-memory-estimate", "/api/launch",
    "/api/switch-check", "/api/stop", "/api/launch"]);
  for (const i of [0, 1, 2, 4]) {
    assert.equal(operations[i][1].profile, preset);
    assert.equal(operations[i][1].model_path, i < 2 ? swift : second);
  }
  assert.equal(operations[2][1].expected_generation, 11);
  assert.equal(operations[4][1].expected_generation, 12);
  for (const i of [0, 1]) assert(!("plugin" in operations[i][1]));
  for (const i of [2, 4]) assert.equal(operations[i][1].plugin, "other");

  await open(localPatches);
  await evalPage(`${$('[data-filter="all"]')}.click()`);
  assert(!(await clickRow("native-local")), "native stays outside the profile catalog");
  await evalPage(`${$('[data-filter="local"]')}.click()`);
  await chooseRow(2);
  await choosePreset("native-local");
  await wait(canLoad, "native on matched file");
  await choosePatch("other");
  await evalPage(`(() => { const b = ${$("#buses")}; b.value = "9"; b.dispatchEvent(new Event("input")); })()`);
  await evalPage(`${$("#estimate-memory")}.click()`);
  await wait(() => calls("^/api/model-memory-estimate$"), "native estimate");
  await wait(canLoad, "native estimate finished");
  await evalPage(`${$("#start")}.click()`);
  await wait(async () => (await text("#start")) === "Running", "native running");
  assert.match(await text("#running-identity"), /Patch other/);
  await choosePatch("");
  assert.equal(await text("#start"), "Switch");
  await choosePatch("other");
  assert.equal(await text("#start"), "Running");
  const nativeRequests = await evalPage(`window.__log.filter(r => ["/api/model-memory-estimate", "/api/launch"].includes(r.address))
    .map(r => JSON.parse(r.body))`);
  assert.equal(nativeRequests.length, 2);
  for (const body of nativeRequests) {
    assert.equal(body.profile, "native-local");
    assert.equal(body.model_path, files[2].path);
    assert.equal(body.plugin, "other");
  }
  // Restore a manual native choice outside the scan. Hold each startup response in turn.
  const manual = "D:\\new folder\\unmatched.rad";
  const savedNative = {
    ...localPatches,
    "/api/catalog": `c => {
      c = (${localPatches["/api/catalog"]})(c);
      c.load_settings = { "native-local": { buses: "9", context: 4096, parallel: 1, drafting: "default" } };
      return c;
    }`,
    "/api/preferences": `p => ({ ...p, models: { ...p.models, selected: {
      profile: "native-local", path: ${JSON.stringify(manual)} } } })`,
  };
  const getValue = (selector) => evalPage(`${$(selector)}.value`);
  const setBus = (bus) => evalPage(`(() => { const input = ${$("#buses")}; input.value = ${JSON.stringify(bus)};
    input.dispatchEvent(new Event("input", { bubbles: true })); })()`);
  await open({ ...savedNative, "/api/status": `async s => {
    if (!window.__releaseCards) await new Promise(r => window.__releaseCards = r);
    return { ...s, adapters: s.adapters.filter(a => [3,9].includes(a.bus)) };
  }` });
  await wait(() => evalPage("Boolean(window.__releaseCards)"), "status held behind catalog");
  assert.equal(await getValue("#buses"), "9");
  assert.equal(await getValue("#model-path"), manual);
  await setBus("3");
  await evalPage("window.__releaseCards()");
  await wait(canLoad, "native manual load after status");
  assert.equal(await getValue("#buses"), "3", "late inventory kept the edit");
  assert.deepEqual(await lastFileQuery(), { path: manual, plugins_for: "native-local" });
  assert(await evalPage(`${$("#estimate-memory")}.disabled`));
  await evalPage($("#memory-estimate") + ".open = true");
  assert(await visible("#scan-model-folder"));
  await evalPage(`${$("#scan-model-folder")}.click()`);
  await wait(() => visible("#scan-settings"), "scan offer for unindexed file");
  assert.equal(await getValue("#scan-scope-choice"), "folders");
  assert((await getValue("#scan-folders")).split("\n").includes("D:\\new folder"));
  assert.equal(await calls("^/api/model-scan/(settings|start)$"), 0);

  await open({ ...savedNative,
    "/api/status": `s => {
      document.addEventListener("brilliance:status", () => { window.__cardsShown = true; }, { once: true });
      return { ...s, adapters: s.adapters.filter(a => [3,9].includes(a.bus)) };
    }`,
    "/api/catalog": `async c => {
      if (!window.__cardsShown) await new Promise(r => document.addEventListener("brilliance:status", r, { once: true }));
      return (${savedNative["/api/catalog"]})(c);
    }`,
    "/api/model-file": 'fake:() => { throw new Error("Select an existing local .rad file."); }',
  });
  await wait(async () => (await text("#load-blocked")).includes("existing local"), "moved native file refused");
  assert.equal(await getValue("#buses"), "9");
  assert.equal(await getValue("#model-path"), manual);
  assert(!(await canLoad()));

  // Browse an unmatched file first from a preset and then explicitly without a preset.
  await open({ ...localPatches,
    "/api/browse": `fake:() => ({ folder: "D:/new folder", parent: "D:/new folder",
      entries: [{ path: ${JSON.stringify(manual)}, name: "unmatched.rad", bytes: 2048 }] })`,
  });
  await evalPage(`${$('[data-filter="all"]')}.click()`);
  assert(await clickRow(preset));
  for (const explicit of [false, true]) {
    if (explicit) {
      assert(await clickRow(preset));
      await evalPage(`${$("#native-file")}.click()`);
      assert(await visible("#picker"));
    }
    await evalPage(`${$("#file-picker")}.open = true; ${$("#folder")}.value = "D:/new folder"`);
    if (!explicit) await evalPage($("#browse") + ".click()");
    await wait(() => visible("#folder-list button"), "unmatched Browse file");
    await evalPage(`${$("#folder-list button")}.click()`);
    await wait(canLoad, "unmatched file uses native profile");
    assert.deepEqual(await lastFileQuery(), { path: manual, plugins_for: "native-local" });
    assert(!(await visible("#review-download")));
  }

  // The process-per-card leader has telemetry only for its own bus.
  await open({ ...localPatches, "/api/status": `s => ({
    ...s, generation: 12, stage: "ready", ready: true, can_start: false, can_stop: true,
    active: { profile: "isolated", title: "Multi-card", model: "multi", model_vram: {"0": 1073741824},
      devices: [{card: 0, bdf: "0000:03:00.0", name: "Leader"}], requested_buses: [3,9,6,32] }
  })` });
  await wait(async () => (await text("#running-placement")).includes("Requested PCI buses 3, 9, 6, 32"),
    "complete launch selection alongside leader telemetry");
  assert.match(await text("#running-placement"), /Leader.*PCI bus 3/);

  // The downloaded B uses A's profile. Only B with its actual patch can be Running.
  await open({ ...localPatches,
    "/api/status": `s => {
      const stage = window.__stage || "downloading";
      const ready = stage === "ready";
      return { ...s, generation: 17, stage, ready, can_stop: ready, can_start: false,
        completed_download: ["starting", "ready"].includes(stage) ? 17 : null,
        active: { profile: ${JSON.stringify(preset)}, model_path: window.__unknown ? "" : ${JSON.stringify(swift)},
          plugin: window.__unknown ? "" : "fast", title: "Shared preset", devices: [], requested_buses: [9] } };
    }`,
    "/api/switch-check": 'fake:() => { throw new Error("Unavailable PCI bus"); }',
  });
  await wait(async () => (await text("#running-identity")).includes("Downloading"), "download in progress");
  const initialCatalogs = await calls("^/api/catalog$");
  for (const [stage, label] of [["launching", "Launching"], ["starting", "Loading model"], ["ready", "Ready"]]) {
    await evalPage(`window.__stage = ${JSON.stringify(stage)}`);
    await wait(async () => (await text("#running-identity")).includes(label), stage);
  }
  assert.equal(await calls("^/api/catalog$"), initialCatalogs + 1);
  assert((await evalPage(`${$("#running-identity")}.title`)).includes(swift));
  await evalPage(`${$('[data-filter="all"]')}.click()`);
  assert(await clickRow(preset));
  await wait(canLoad, "detected A offered over B");
  assert.equal(await text("#start"), "Switch");
  await setBus("255");
  await evalPage(`${$("#start")}.click()`);
  await wait(async () => (await text("#launch-message")).includes("Unavailable PCI bus"), "preflight refused");
  assert.equal(await calls("^/api/switch-check$"), 1);
  assert.equal(await calls("^/api/(stop|launch)$"), 0);
  await evalPage(`${$('[data-filter="local"]')}.click()`);
  await chooseRow(0);
  await choosePreset(preset);
  await wait(async () => (await text("#start")) === "Running", "matching B with default patch");
  assert.equal(await text("#launch-message"), "", "a refused switch cannot label the healthy selection");
  assert.match(await text("#last-attempt-info"), /Unavailable PCI bus/);
  await choosePatch("off");
  assert.equal(await text("#start"), "Switch");
  await choosePatch("");
  await evalPage("window.__unknown = true");
  await wait(async () => (await text("#start")) === "Switch", "missing launch identity is unknown");
  assert.equal(await calls("^/api/catalog$"), initialCatalogs + 1);
  pass("local-preset", "native restore and Browse, scan eligibility, saved cards, download identity and switch refusal");

  // Served context is smaller than requested. Only editing a launch input should offer reload.
  const runningPreset = { ...localPatches,
    "/api/status": `s => window.__stopped ? { ...s, generation: 18 } :
      { ...s, generation: 17, stage: "ready", ready: true, can_start: false, can_stop: true,
        active: { profile: ${JSON.stringify(preset)}, model_path: ${JSON.stringify(files[2].path)}, plugin: "fast",
          title: "Test model", devices: [], requested_buses: [9], port: 8001,
          launch_settings: { buses: "9", context: 65536, parallel: 2, drafting: "off", engine_port: 8001, api: false },
          limits: { max_model_len: 32768, requested: { max_model_len: 65536 } } } }`,
    "/api/catalog": `c => { c = (${localPatches["/api/catalog"]})(c);
      c.default_profile = ${JSON.stringify(preset)};
      c.load_settings = { [c.default_profile]: { buses: "9", context: 65536, parallel: 2, drafting: "off" } }; return c; }`,
    "/api/switch-check": "fake:async () => { if (window.__holdCheck) await new Promise(r => window.__releaseCheck = r); return {}; }",
    "/api/stop": "fake:() => { window.__stopped = true; return { generation: 18 }; }",
    "/api/launch": 'fake:() => { throw new Error("Fixture replacement refused"); }'
  };
  await open(runningPreset);
  await wait(async () => (await text("#start")) === "Running", "unchanged reduced capacity");
  assert.equal(await evalPage($("#load-settings") + ".open"), false);
  assert.match(await text("#context-summary"), /65,536/);
  for (const bad of ["3,", "999", "3,3", "word"]) {
    await setBus(bad);
    assert(!(await canLoad()), "invalid PCI order blocked");
    assert.match(await text("#load-blocked"), /distinct PCI buses/);
  }
  await setBus("3");
  assert.equal(await text("#start"), "Reload with changes");
  assert.match(await text("#changes"), /GPUs 9 → 3/);
  await evalPage($("#discard-settings") + ".click()");
  assert.equal(await getValue("#buses"), "9");
  assert.equal(await text("#start"), "Running");
  await evalPage("window.__holdCheck = true");
  await setBus("3");
  await evalPage($("#start") + ".click()");
  await wait(() => evalPage("Boolean(window.__releaseCheck)"), "pending reload preflight");
  await setBus("6");
  await evalPage("window.__holdCheck = false; window.__releaseCheck()");
  await wait(canLoad, "stale preflight dropped");
  assert.equal(await calls("^/api/stop$"), 0);
  await evalPage($("#start") + ".click()");
  await wait(() => visible("#recover-previous"), "previous setup offered");
  assert.deepEqual(await evalPage(`window.__log.filter(r => ["/api/switch-check","/api/stop","/api/launch"].includes(r.address))
    .map(r => [r.address,JSON.parse(r.body).expected_generation])`),
    [["/api/switch-check",17],["/api/switch-check",17],["/api/stop",17],["/api/launch",18]]);
  await evalPage($("#recover-previous") + ".click()");
  await wait(canLoad, "previous setup ready for review");
  assert.equal(await getValue("#buses"), "9");
  assert.equal(await getValue("#context"), "65536");
  assert.equal(await calls("^/api/launch$"), 1, "recovery requires an explicit launch");
  pass("reload", "capacity reductions, discard, changed preflight, guarded reload and recovery");

  // 6. History and Recent chats show model titles; a chat whose model is on this PC loads it and continues.
  const now = Date.now();
  const sessions = [
    { id: "s1", title: "Summarize the meeting notes from Thursday", model: "minicpm5-2b", updated: now - 60e3 },
    { id: "s2", title: "Summarize the meeting notes from Monday", model: "minicpm5-2b", updated: now - 3 * 86400e3 },
  ];
  const savedChat = { id: "s2", title: sessions[1].title, model: "minicpm5-2b", local: true, resumable: true, provider: "brilliance",
    messages: [{ id: "m1", role: "user", text: "Summarize the notes.", time: now }], events: [] };
  const launchFake = `fake:async () => { window.__launched = true; return { ok: true }; }`;
  const ready = `(s) => !window.__launched || window.__delayReady ? s : { ...s, stage: "ready", ready: true, message: "", generation: s.generation + 1,
    can_start: false, can_stop: true, models: ["generator", "minicpm5-2b"], chat_models: ["minicpm5-2b"],
    active: { profile: "minicpm5-2b-1card", model: "minicpm5-2b",
      title: "MiniCPM5-2B", requested_buses: [3], port: 8000, devices: [], model_vram: null, chat_model: "minicpm5-2b", monitor: "",
      monitor_key: "" } }`;
  const historyPatches = {
    "/api/chat": "fake:() => window.__chat || { revision: 7, state: 'idle', messages: [], tools: [], busy: false }",
    "/api/goose/defaults": "fake:() => ({ provider: 'brilliance-radiance', local: true })",
    "/api/catalog": detected, "/api/model-file": detectedFile, "/api/status": ready, "/api/launch": launchFake,
    "/api/model-memory-estimate": "fake:() => ({ ok: true })",
    "/api/goose/history": `fake:() => (${JSON.stringify({ sessions, days: 30, limit: 200 })})`,
    "/api/goose/history/detail": `fake:() => (${JSON.stringify(savedChat)})`,
    "/api/chat/resume": "fake:() => ({ ok: true })",
  };
  await open({ ...historyPatches, "/api/launch": "fake:() => ({ ok: true })" }, "#chat");
  await wait(() => visible("#quick-load-start"), "detected model quick load");
  await evalPage($("#quick-load-start") + ".click()");
  await wait(() => calls("^/api/launch$"), "quick launch", 35000);
  assert.equal(await evalPage("JSON.parse(window.__log.find(r=>r.address==='/api/launch').body).profile"),
    "minicpm5-2b-1card");
  await open({ ...historyPatches, "/api/launch": "fake:() => ({ ok: true })",
    "/api/benchmarks": "fake:() => ({ runs: [], scheduled: false })" });
  const alternate = "E:/alternate/Other.rad";
  await evalPage(`(() => {
    const field = ${$("#model-path")}; field.value = ${JSON.stringify(alternate)};
    field.dispatchEvent(new Event("input", { bubbles: true }));
  })()`);
  await wait(canLoad, "manual file verified");
  await choosePatch("off");
  await setBus("9");
  await evalPage("location.hash = '#benchmarks'");
  await wait(() => visible("#bench-use-models"), "copy Models selection");
  await evalPage($("#bench-use-models") + ".click()");
  await wait(async () => await getValue("#bench-plugin") === "off", "copied patch rechecked");
  assert.equal(await getValue("#bench-model"), alternate);
  await evalPage(`${$("#bench-file-path")}.open = true`);
  assert.equal(await evalPage(`${$("#bench-model-status")}.textContent`), alternate);
  assert.equal(await evalPage(`${$("#bench-model-status")}.getBoundingClientRect().height <= 1`), true,
    "the full path remains available to the file selector without a duplicate visible line");
  assert.equal(await getValue("#bench-buses"), "9");
  await evalPage("location.hash = '#chat'");
  await wait(async () => (await text("#quick-load-facts")).includes("Other.rad"), "chat names manual file");
  await evalPage($("#quick-load-start") + ".click()");
  await wait(() => calls("^/api/launch$"), "manual quick launch");
  const chosen = await evalPage("JSON.parse(window.__log.find(r => r.address === '/api/launch').body)");
  assert.deepEqual([chosen.model_path, chosen.plugin, chosen.buses], [alternate, "off", "9"]);
  pass("shared-selection", "explicit file, GPU and patch across Models, BetterBench and Sandbox");
  // A detected variant listed first must not supply the label for another variant's load.
  await open({ ...historyPatches, "/api/catalog": `c => {
    c = (${detected})(c);
    const mini = c.profiles.find(p => p.profile === "minicpm5-2b-1card");
    mini.recommended = true;
    c.profiles.unshift({ ...mini, title: "MiniCPM alternate", profile: "mini-alt", recommended: false });
    return c;
  }` }, "#chat");
  await wait(() => evalPage(`document.querySelectorAll('[data-sandbox-mount="recent"] button').length === 2`), "recent chats");
  const chip = await evalPage(`(() => { const b = document.querySelector('[data-sandbox-mount="recent"] button');
    return { first: b.firstElementChild?.className, text: b.textContent, title: b.title }; })()`);
  assert.equal(chip.first, "recent-time", JSON.stringify(chip));
  assert.match(chip.title, /^Summarize the meeting notes from Thursday · MiniCPM5-2B · /);
  await evalPage(`${$("#open-history")}.click()`);
  await wait(() => evalPage(`document.querySelectorAll("#history-list button").length === 2`), "history rows");
  const row = await evalPage(`${$('#history-list button[data-chat="s2"] small')}.textContent`);
  assert.match(row, /^MiniCPM5-2B · /, row);
  assert.doesNotMatch(row, /minicpm5-2b/);
  pass("history-titles", `${chip.text} | ${row}`);

  await evalPage(`${$('#history-list button[data-chat="s2"]')}.click()`);
  await wait(() => visible("#history-load-model"), "load and continue");
  const action = await evalPage(`({ text: ${$("#history-load-model")}.textContent, cls: ${$("#history-load-model")}.className,
    resume: ${$("#resume-chat")}.className, model: ${$("#saved-model")}.textContent })`);
  assert.equal(action.text, "Load MiniCPM5-2B and continue", JSON.stringify(action));
  assert.equal(action.cls, "primary");
  assert.equal(action.resume, "secondary");
  assert.equal(action.model, "Load MiniCPM5-2B to continue this chat.");
  await evalPage(`${$("#history-load-model")}.click()`);
  await wait(() => calls("^/api/launch$"), "launch", 45_000);
  const launched = await evalPage(`JSON.parse(window.__log.find(({ address }) => address === "/api/launch").body)`);
  assert.equal(launched.profile, "minicpm5-2b-1card");
  await wait(() => calls("^/api/chat/resume$"), "resume after ready", 20_000);
  const resumed = await evalPage(`JSON.parse(window.__log.find(({ address }) => address === "/api/chat/resume").body)`);
  assert.equal(resumed.id, "s2");
  assert.deepEqual(resumed.source, { session: null, revision: 7 });
  assert.deepEqual(await evalPage("Array.from(document.querySelector('#chat-model').options, o => o.value)"), ["minicpm5-2b"]);
  assert.equal(await evalPage("location.hash"), "#chat");
  pass("history-load-continue", `launch ${launched.profile}, then resume ${resumed.id}`);

  await open({
    "/api/goose/schedules": "fake:() => ({ runtime: { available: true }, jobs: [], timezone: 'UTC' })",
    "/api/goose/schedules/provider-access": "fake:() => ({ providers: [] })",
  }, "#recipes");
  const access = '[data-recipes-mount="schedules"] > .panel-head .secondary';
  await wait(() => evalPage(`${$(access)}?.disabled === false`), "provider access button");
  await evalPage(`${$(access)}.click()`);
  const providers = 'dialog[aria-label="Scheduled provider access"]';
  await wait(() => visible(providers + " li"), "empty provider list");
  assert(await evalPage(`${$(providers + " button")}.getBoundingClientRect().top -
    ${$(providers + " li")}.getBoundingClientRect().bottom >= 6`), "space above provider Close button");

  // Hold readiness until a different session is streaming and has a pending file.
  await open(historyPatches, "#chat");
  await evalPage("window.__delayReady = true; document.querySelector('#open-history').click()");
  await wait(() => visible('#history-list button[data-chat="s2"]'), "second history list");
  await evalPage(`${$('#history-list button[data-chat="s2"]')}.click()`);
  await wait(() => visible("#history-load-model"), "delayed load available");
  await evalPage(`${$("#history-load-model")}.click()`);
  await wait(() => evalPage("window.__launched"), "delayed launch", 45_000);
  await evalPage(`window.__chat = { revision: 8, session: "newer", model: "other", state: "ready",
    busy: true, messages: [], tools: [], workspace: "fixture", attachment_types: ["text"] };
    document.querySelector("#chat").dispatchEvent(new Event("sandboxrefresh"))`);
  await wait(() => visible("#cancel-chat"), "newer reply");
  await evalPage(`(() => {
    const picker = document.querySelector("#attachment-picker");
    const data = new DataTransfer();
    data.items.add(new File(["pending"], "new.txt", { type: "text/plain" }));
    picker.files = data.files;
    picker.dispatchEvent(new Event("change"));
    document.querySelector("#prompt").value = "keep this";
    window.__delayReady = false;
  })()`);
  await wait(async () => (await text("#chat-error")).includes("current chat changed"), "stale continuation refused", 20_000);
  assert.equal(await calls("^/api/chat/(resume|cancel)$"), 0);
  assert(await visible("#cancel-chat"));
  assert.equal(await evalPage(`${$("#prompt")}.value`), "keep this");
  assert.equal(await text("#attachment-previews .filename"), "new.txt");
  report.launch_calls = await calls("^/api/launch$");
  console.log(JSON.stringify(report));
} finally {
  page?.close();
  if (control) await Promise.race([control.send("Browser.close").catch(() => {}), exited]);
  control?.close();
  if (control) await exited;
}
