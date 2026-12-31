// Installed models, file identity, validated patches, load controls and the shared BetterBench selection.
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
  const searchModels = (query) => evalPage(`(() => {
    const search = ${$("#model-search")};
    search.value = ${JSON.stringify(query)};
    search.dispatchEvent(new Event("input"));
  })()`);
  const canLoad = () => evalPage(`!${$("#launch")}.hidden && !${$("#start")}.hidden && !${$("#start")}.disabled`);
  async function assertNoSelection() {
    assert.equal(await text("#profile-title"), "Select a model");
    assert.equal(await evalPage(`${$("#profile-title")}.title`), "");
    assert(await evalPage(`${$("#preset-picker")}.hidden && ${$("#launch")}.hidden &&
      ${$("#start")}.disabled && ${$("#review-download")}.disabled`));
    assert.equal(await evalPage(`${$("#bench-model")}.title`), "");
  }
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
  const clickRow = (profile) => evalPage(`(() => {
    const name = ${JSON.stringify(profile)};
    const row = [...document.querySelectorAll("#model-list [data-file]")].find(r =>
      r.dataset.file.endsWith("/" + name + ".rad") ||
      (name === "minicpm5-2b-1card" && r.dataset.file.endsWith("minicpm5-2b-iq8r.rad")) ||
      (name === "qwen4-35b-1card-df2" && r.dataset.file.endsWith("exact.rad")));
    if (!row) return false;
    row.click();
    return true;
  })()`);

  // Several presets can point at the same file. Pipeline presets cannot be launched by Desktop.
  await open({ "/api/catalog": `c => {
    c.local_models = [];
    const base = c.profiles.find(p => p.profile === "qwen4-35b-1card-16g");
    delete base.display; // Earlier installations supply just the base and streaming companion.
    const profile = base.profile + "-stream";
    c.profiles = c.profiles.filter(p => p.profile !== profile);
    c.profiles.unshift({ ...base, profile, stream_base: base.profile, recommended: false,
      variant: base.variant + " · Optional expert streaming" });
    c.preferred_profiles = { "shared.rad": base.profile };
    for (const item of c.profiles) {
      item.entries[0].detected = item.pipeline ? "C:/fixture/pipe.rad" :
        item.profile.startsWith("qwen4-35b-1card-") ? "C:/fixture/shared.rad" : null;
    }
    return c;
  }`, "/api/model-file": "fake:() => ({bytes:1,plugins:{required:false,choices:[]}})" });
  assert.deepEqual(await evalPage('[...document.querySelectorAll("#model-list [data-file]")].map(r => r.dataset.file)'),
    ["C:/fixture/shared.rad"]);
  assert(await evalPage('document.querySelectorAll("#local-preset option").length > 1'));
  assert(!(await evalPage('[...document.querySelectorAll("#local-preset option")].some(o => o.value.includes("pp2tp2"))')));
  const pinned = "qwen4-35b-1card-16g";
  const stream = pinned + "-stream";
  const options = await evalPage('[...document.querySelectorAll("#local-preset option")].map(o => [o.value, o.text])');
  assert.equal(await evalPage($("#local-preset") + ".value"), pinned);
  assert.deepEqual(options.slice(0, 2).map(([value]) => value), [pinned, stream]);
  assert.match(options[0][1], /Matched.*Pinned experts/);
  assert.match(options[1][1], /16 GB cards.*Optional expert streaming/);
  assert(await evalPage($("#expert-options") + ".hidden"));
  assert.equal(options.filter(([value]) => value === stream).length, 1);
  await evalPage(`(() => {
    const pick = ${$("#local-preset")};
    pick.value = ${JSON.stringify(stream)};
    pick.dispatchEvent(new Event("change", { bubbles: true }));
  })()`);
  assert.match(await text("#preset-summary"), /Optional expert streaming/);
  await searchModels("SHARED.RAD");
  assert.equal(await text("#model-list strong"), "shared.rad");
  await wait(canLoad, "detected file ready");
  await searchModels("zznotamodel");
  assert.equal(await text("#model-list"), "No matching files.");
  await assertNoSelection();
  await searchModels("");
  assert.equal(await text("#profile-title"), "shared.rad");
  assert(await canLoad());
  pass("installed-files", "one row per file, case-insensitive search, empty result and reset, pipeline excluded");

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
  await evalPage(`${$('[data-filter="local"]')}.click()`);
  assert(await clickRow("minicpm5-2b-1card"), "MiniCPM lists");
  await wait(() => visible("#start"), "Load button");
  const start = await evalPage(`({ text: ${$("#start")}.textContent, title: ${$("#start")}.title })`);
  assert.equal(start.text, "Load", JSON.stringify(start));
  assert.equal(start.title, "Load MiniCPM5 2B · IQ8R · 1 × 32 GiB");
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
  await evalPage(`${$('[data-filter="local"]')}.click()`);
  for (const name of looperProfiles) {
    assert(await clickRow(name), name);
    await wait(async () => await calls("^/api/model-file") > 0 && (await lastFileQuery()).plugins_for === name &&
      await evalPage(`${$("#patch-summary")}.textContent === "Radiance Looper"`), "fixed patch for " + name);
    assert(await evalPage(`${$("#plugin")}.disabled && ${$("#plugin")}.options.length === 1 && !${$("#plugin")}.value`));
    assert.match(await text("#patch-status"), /Choose a stock profile/);
  }

  // Provider-aware engines resolve the file first. Fixed provider IDs are never patch overrides.
  const providerRows = [
    ["hy41-ktq-2card", "ktq", "KTQ", "ktq"],
    ["minicpm5-2b-1card", "radiance", "Radiance Core", "auto"],
  ];
  await open({
    "/api/catalog": `(c) => {
      for (const [name] of ${JSON.stringify(providerRows)}) {
        c.profiles.find(p => p.profile === name).entries[0].detected = "C:/fake/" + name + ".rad";
      }
      return c;
    }`,
    "/api/model-file": `fake:() => {
      const name = new URL(window.__log.findLast(r => r.address.startsWith("/api/model-file?")).address,
        location.href).searchParams.get("plugins_for");
      const [, provider, label, selected] = ${JSON.stringify(providerRows)}.find(row => row[0] === name);
      const fixed = selected !== "auto";
      return { bytes: 100, plugins: { provider, selected, fixed, required: false,
        choices: fixed ? [{ id: selected, label }] : [], reason: "From preset" } };
    }`,
    "/api/launch": "fake:() => ({})",
  });
  await evalPage(`${$('[data-filter="local"]')}.click()`);
  for (const [name, , label] of providerRows) {
    assert(await clickRow(name), name);
    await wait(async () => (await text("#model-provider")).startsWith("Provider · " + label), name + " provider");
    assert(!(await visible("#patch-picker")));
    assert(await evalPage(`${$("#plugin")}.disabled && !${$("#plugin")}.value`));
  }
  await wait(() => evalPage(`!${$("#start")}.disabled`), "native provider ready");
  await evalPage(`${$("#start")}.click()`);
  await wait(() => calls("^/api/launch$"), "provider-only launch");
  const nativeLaunch = await evalPage('JSON.parse(window.__log.find(r => r.address === "/api/launch").body)');
  assert.equal(nativeLaunch.provider, "radiance");
  assert(!("plugin" in nativeLaunch));
  pass("model-providers", "KTQ and Radiance Core preserve the preset without patch overrides");

  // BetterBench must follow the validated Models choice. An ambiguous patch blocks both actions.
  await open({
    "/api/catalog": detected,
    "/api/model-file": `fake:() => ({ plugins: ${JSON.stringify({ ...patches, provider: "radiance", selected: "auto", required: true })} })`,
    "/api/benchmarks": "fake:() => ({ runs: [], scheduled: false })",
    "/api/benchmarks/start": "fake:() => ({})",
  });
  assert(await clickRow("minicpm5-2b-1card"));
  await wait(() => evalPage($("#plugin") + ".required"), "ambiguous Models patch");
  assert.equal(await text("#model-provider"), "Provider · Radiance Core");
  assert(!(await evalPage('[...document.querySelector("#plugin").options].some(o => o.value === "auto")')));
  await evalPage("location.hash = '#benchmarks'");
  await wait(() => visible("#bench-launch"), "benchmark launch");
  assert(await evalPage($("#bench-launch") + ".disabled"));
  await evalPage($("#bench-launch") + ".click()");
  assert.equal(await calls("^/api/benchmarks/start$"), 0);
  assert(!(await evalPage($("#bench-options") + ".open")));
  for (const choice of ["off", "other"]) {
    await evalPage("location.hash = '#models'");
    await wait(() => visible("#models"), "Models");
    await choosePatch(choice);
    await evalPage("location.hash = '#benchmarks'");
    await wait(async () => (await text("#bench-profile")).includes(choice) && !await evalPage($("#bench-launch") + ".disabled"),
      "validated benchmark choice");
    await evalPage($("#bench-launch") + ".click()");
    await wait(async () => await calls("^/api/benchmarks/start$") === (choice === "off" ? 1 : 2), "benchmark request");
  }
  assert.deepEqual(await evalPage(`window.__log.filter(r => r.address === "/api/benchmarks/start")
    .map(r => JSON.parse(r.body)).map(b => [b.provider, b.plugin])`), [["radiance", "off"], ["radiance", "other"]]);
  pass("benchmark-patches", "ambiguous Auto blocked, Off and alternative submitted");

  // 4. One scan line: the scope is in its tooltip, not a line of its own; a cancelled scan says what's shown.
  const scan = (phase) => `fake:() => ({ phase: "${phase}", scope: "known", roots: ["D:\\\\models\\\\hf"], folders: 12, found: 3,
    folder: "D:\\\\models\\\\hf\\\\a", cancelling: false })`;
  await open({ "/api/catalog": detected, "/api/model-file": detectedFile, "/api/model-scan": scan("scanning") });
  await wait(() => visible("#scan-progress"), "scan line");
  assert(!(await visible("#scan-scope")));
  assert.match(await text("#scan-progress"), /^Scanning D:\\models\\hf\\a · 12 folders · 3 local models$/);
  assert.match(await evalPage(`${$("#scan-progress")}.title`), /^Scan scope: .*D:\\models\\hf$/);
  await open({ "/api/catalog": detected, "/api/model-file": detectedFile, "/api/model-scan": scan("cancelled") });
  await wait(async () => (await text("#scan-progress")) === "Scan cancelled · last catalog shown", "cancelled line");
  // The scan found two files. One is also a preset match, and another preset
  // points outside the scan. Each file should appear once under its own source.
  const scanned = ["first", "second"].map(name => ({ name: name + ".rad", path: "C:/" + name + "/" + name + ".rad",
    bytes: 1024, profile: "minicpm5-2b-1card" }));
  await open({
    "/api/catalog": `c => {
      c.local_models = ${JSON.stringify(scanned)};
      for (const p of c.profiles) p.entries[0].detected = p.profile === "minicpm5-2b-1card" ? "C:/first/first.rad" :
        p.profile === "qwen4-35b-1card-df2" ? "D:/other/automatic.rad" : null;
      return c;
    }`,
    "/api/model-file": detectedFile,
    "/api/model-scan": 'fake:() => ({ phase: "complete", scope: "folders", roots: ["C:/first", "C:/second"], folders: 2, found: 2 })',
  });
  assert.equal(await text("#scan-progress"), "Folders I choose · Found 2 local models in 2 folders.");
  assert.equal(await evalPage(`${$("#scan-progress")}.title`), "Scan scope: Folders I choose · C:/first · C:/second");
  const library = () => evalPage('[...document.querySelectorAll("#model-list > *")].map(el => el.dataset.file || el.textContent)');
  assert.deepEqual(await library(), ["Scan results", ...scanned.map(file => file.path), "Found automatically", "D:/other/automatic.rad"]);
  await evalPage('const search = document.querySelector("#model-search"); search.value = "automatic.rad"; search.dispatchEvent(new Event("input"))');
  assert.deepEqual(await library(), ["Found automatically", "D:/other/automatic.rad"]);
  await evalPage(`${$("#model-list [data-file]")}.click()`);
  await wait(canLoad, "choose a file from the filtered results");
  assert.equal(await evalPage(`${$("#profile-title")}.title`), "D:/other/automatic.rad");
  await searchModels("");
  assert.equal(await evalPage(`${$('#model-list [aria-pressed="true"]')}.dataset.file`), "D:/other/automatic.rad");
  pass("scan-line", "scope, cancellation, distinct scan and automatic results after filtering");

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
        p.entries[0].detected = null;
      }
      return c;
    }`,
    "/api/model-file": `fake:async () => {
      if (window.__refuse) throw new Error("Different architectures");
      const plugins = ${JSON.stringify({ ...patches, provider: "radiance" })};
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
  await evalPage("document.querySelector('#bench-options').open = document.querySelector('#bench-gpus').open = true");
  await wait(() => visible('#bench-cards [data-bus="9"]'), "scheduled card choices");
  const fileLabels = await evalPage("[...document.querySelectorAll('#model-list [data-file]')].map(row => row.textContent)");
  for (const path of [swift, second]) assert(fileLabels.some(label => label.includes(path)), "same-name paths shown");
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
  assert(await evalPage(`document.activeElement === ${$("#profile-title")}`));
  assert.equal(await evalPage($("#local-preset") + ".value"), "native-local");
  await evalPage($("#preset-picker") + ".open = true");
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
  await searchModels("zznotamodel");
  await assertNoSelection();
  assert(await visible("#stop:enabled"));
  await evalPage(`${$('[data-filter="local"]')}.click()`);
  assert.equal(await text("#start"), "Switch");
  assert(await canLoad());
  await evalPage(`${$("#start")}.click()`);
  await wait(async () => (await calls("^/api/launch$")) === 2, "queued switch launch");
  const operations = await evalPage(`window.__log.filter(r => ["/api/model-memory-estimate", "/api/launch",
    "/api/switch-check", "/api/stop"].includes(r.address)).map(r => [r.address, JSON.parse(r.body)])`);
  assert.deepEqual(operations.map(([path]) => path), ["/api/model-memory-estimate", "/api/launch",
    "/api/switch-check", "/api/stop", "/api/launch"]);
  for (const i of [0, 1, 2, 4]) {
    assert.equal(operations[i][1].profile, preset);
    assert.equal(operations[i][1].provider, "radiance");
    assert.equal(operations[i][1].model_path, i < 2 ? swift : second);
  }
  assert.equal(operations[2][1].expected_generation, 11);
  assert.equal(operations[3][1].switching, true);
  assert.equal(operations[4][1].expected_generation, 12);
  for (const i of [0, 1]) assert(!("plugin" in operations[i][1]));
  for (const i of [2, 4]) assert.equal(operations[i][1].plugin, "other");

  await open(localPatches);
  assert(!(await clickRow("native-local")), "native stays outside the file list");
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
  assert.match(await text("#running-identity"), /Radiance Core.*Patch other/);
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
  await evalPage(`${$('[data-filter="local"]')}.click()`);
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

  // A second model is serving while this selection loads.
  await open({ ...localPatches, "/api/status": `s => ({
    ...s, generation: 14, stage: "loading", ready: true, selected_ready: false, can_start: false, can_stop: true,
    active: { profile: "isolated", title: "Selected model", model: "pending", devices: [], requested_buses: [3] }
  })` });
  await wait(async () => (await text("#running-identity")).includes("Loading model"), "selected model loading");
  assert.equal(await evalPage(`${$("#connection-dot")}.classList.contains("ready")`), false);
  assert.doesNotMatch(await text("#running-identity"), /Ready/);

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
  await evalPage(`${$('[data-filter="local"]')}.click()`);
  assert(await clickRow(preset));
  await wait(canLoad, "detected A offered over B");
  assert.equal(await text("#start"), "Switch");
  await setBus("255");
  await evalPage(`${$("#start")}.click()`);
  await wait(async () => (await text("#launch-message")).includes("Unavailable PCI bus"), "preflight refused");
  assert.match(await text("#launch-message"), /Qwen4 35B.*Unavailable PCI bus.*Qwen4 35B.*still running/);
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

  // A sparse family has no fixed streaming preset. A pipeline and a different
  // family offer tempting matches that the two selectors must never offer.
  await open({ ...localPatches,
    "/api/preferences": `p => ({ ...p, models: { selected: { profile: "friendly-base", path: ${JSON.stringify(swift)} } } })`,
    "/api/catalog": `c => {
      c = (${localPatches["/api/catalog"]})(c);
      const base = c.profiles.find(p => p.profile === ${JSON.stringify(preset)});
      const make = (profile, alias, offload, cache, family = "same") => ({
        ...base, profile, recommended: profile === base.profile,
        display: { canonical: alias, label: "Sample · " + offload + " · " + cache, model: "Sample", quant: "IQ4",
          features: ["Drafting"], hardware: "1 × 16 GB", budget_mib: 14336, context: 8192, slots: 2,
          offload, cache, family, credit: "Sample author" },
        entries: [{ ...base.entries[0], defaults: { tp: "1" } }], gpu_memory_mib: null
      });
      c.native_profile = null;
      c.profiles = [make(base.profile, "friendly-base", "pinned", "dynamic"),
        { ...make("old-stream", "friendly-stream", "stream", "dynamic"), stream_base: base.profile },
        make("old-fixed", "friendly-fixed", "pinned", "fixed"),
        make("other", "different", "disk", "dynamic", "other"),
        { ...make("pipeline", "pipeline", "vram", "dynamic"), pipeline: true }];
      c.local_models = [{ ...c.local_models[0], profile: base.profile }];
      c.load_settings = { [base.profile]: { context: 4096, buses: "9", parallel: 1, drafting: "off" } };
      return c;
    }`
  });
  await wait(canLoad, "saved preset alias");
  const valuesOf = selector => evalPage(`[...${$(selector)}.options].map(o => o.value)`);
  assert.deepEqual(await valuesOf("#expert-offload"), ["pinned", "stream"]);
  assert.deepEqual(await valuesOf("#expert-cache"), ["dynamic", "fixed"]);
  assert.equal(await getValue("#local-preset"), preset);
  assert.equal(await getValue("#context"), "4096");
  assert.equal((await valuesOf("#local-preset")).length, 4);
  assert.match(await text("#local-preset option"), /Matched.*Recommended.*Sample.*friendly-base/);
  assert.match(await text("#preset-facts"), /16 GB.*VRAM budget.*MiB per GPU.*context tokens.*2 parallel requests.*Drafting/);
  assert.match(await text("#preset-credit"), /Sample author/);
  assert.match(await text("#expert-help"), /pinned staging.*file fallback.*promote.*evict.*deterministic.*observed/s);
  await searchModels("FRIENDLY-BASE");
  assert.equal(await getValue("#local-preset"), preset);
  await choosePatch("other");
  await evalPage($("#context") + ".value = '6144'");
  await choosePatch("stream", "#expert-offload");
  assert.equal(await getValue("#local-preset"), "old-stream");
  assert.deepEqual(await valuesOf("#expert-cache"), ["dynamic"]);
  assert(await evalPage($("#expert-cache") + ".disabled"));
  assert.match(await text("#preset-summary"), /Sample · stream · dynamic/);
  await wait(canLoad, "streaming preset checked");
  assert.equal(await getValue("#plugin"), "other");
  // A second change before the first response must retain the explicit patch.
  await evalPage("window.__hold = true");
  await choosePatch("pinned", "#expert-offload");
  await wait(() => evalPage("Boolean(window.__releaseFile)"), "pinned lookup held");
  await choosePatch("fixed", "#expert-cache");
  await wait(canLoad, "fixed preset checked");
  await evalPage("window.__releaseFile(); new Promise(resolve => setTimeout(resolve, 0))");
  assert.equal(await getValue("#plugin"), "other");
  assert.deepEqual(await valuesOf("#expert-offload"), ["pinned"]);
  assert.equal(await getValue("#local-preset"), "old-fixed");
  assert.deepEqual(await lastFileQuery(), { path: swift, preset: "old-fixed", plugins_for: "old-fixed" });
  assert(await evalPage($("#expert-streaming") + ".hidden"), "choices never imply observed transfers");
  assert.equal(await calls("^/api/launch$"), 0);
  await evalPage($("#start") + ".click()");
  await wait(() => calls("^/api/launch$"), "fixed variant launch");
  const chosen = await evalPage("window.__running");
  assert.deepEqual([chosen.profile, chosen.model_path, chosen.buses, chosen.context, chosen.parallel,
    chosen.drafting, chosen.plugin], ["old-fixed", swift, "9", 6144, 1, "off", "other"]);
  pass("expert-settings", "saved alias, independent available modes, unchanged overrides and real launch ID");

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
      c.profiles.find(p => p.profile === c.default_profile).entries[0].detected = ${JSON.stringify(files[2].path)};
      c.load_settings = { [c.default_profile]: { buses: "9", context: 65536, parallel: 2, drafting: "off" } }; return c; }`,
    "/api/switch-check": "fake:async () => { if (window.__holdCheck) await new Promise(r => window.__releaseCheck = r); return {}; }",
    "/api/stop": "fake:() => { window.__stopped = true; return { generation: 18 }; }",
    "/api/launch": 'fake:() => { throw new Error("Fixture replacement refused"); }'
  };
  await open(runningPreset);
  await wait(async () => (await text("#start")) === "Running", "unchanged reduced capacity");
  const canonical = "qwen4-35b-iq4r-v4-1x32g-df2-vram";
  await wait(async () => (await text("#server-name")).includes("Qwen4 35B"), "canonical running label");
  assert((await text("#running-identity")).startsWith(await text("#server-name")));
  assert.equal(await evalPage($("#stop") + ".title"), "Stop " + await text("#server-name"));
  for (const identity of [await text("#profile-name"), await evalPage($("#running-identity") + ".title")]) {
    assert(identity.includes(`Profile ${canonical} · Earlier name ${preset}`), identity);
  }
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

  // Manual file selection, patch and GPU must reach the same benchmark request.
  await open({ ...localPatches,
    "/api/benchmarks": "fake:() => ({ runs: [], scheduled: false })",
    "/api/benchmarks/start": "fake:() => ({})" });
  await chooseRow(0);
  await choosePreset(preset);
  await wait(canLoad, "shared manual selection");
  await choosePatch("off");
  await setBus("9");
  await searchModels("exact.rad");
  assert.equal(await text("#model-list strong"), "exact.rad");
  await assertNoSelection();
  await searchModels("Swift");
  assert.equal(await evalPage(`${$('#model-list [aria-pressed="true"]')}.dataset.file`), swift);
  assert.equal(await getValue("#local-preset"), preset);
  assert(await canLoad());
  await evalPage("location.hash = '#benchmarks'");
  await wait(async () => await visible("#bench-launch") && !await evalPage($("#bench-launch") + ".disabled"), "benchmark ready");
  assert.equal(await evalPage($("#bench-model") + ".title"), swift);
  assert.equal(await getValue("#bench-buses"), "9");
  await evalPage($("#bench-launch") + ".click()");
  await wait(() => calls("^/api/benchmarks/start$"), "benchmark submission");
  const sent = await evalPage('JSON.parse(window.__log.find(r => r.address === "/api/benchmarks/start").body)');
  assert.deepEqual([sent.profile, sent.model_path, sent.buses, sent.plugin, sent.provider], [preset, swift, "9", "off", "radiance"]);
  pass("shared-selection", "explicit file, GPU and patch across Models and BetterBench");

  // Visual polish contracts: root text scaling, >=3:1 control borders in both themes,
  // semantic badges, active guide state, sticky dialog headings and single catalog scroller.
  const polish = await evalPage(`(() => {
    const root = document.documentElement;
    const cs = (el) => getComputedStyle(el);
    const hex = (value) => {
      const parts = value.trim().match(/^#([0-9a-f]{3}|[0-9a-f]{6})$/i)?.[1];
      if (!parts) throw new Error("Expected a hex color, got " + value);
      const full = parts.length === 3 ? [...parts].map(c => c + c).join("") : parts;
      return [0, 2, 4].map(i => parseInt(full.slice(i, i + 2), 16) / 255);
    };
    const lum = (rgb) => rgb.map(c => c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4)
      .reduce((sum, c, i) => sum + c * [.2126, .7152, .0722][i], 0);
    const contrast = (a, b) => {
      const [x, y] = [lum(hex(a)), lum(hex(b))].sort((p, q) => q - p);
      return (x + .05) / (y + .05);
    };
    const theme = root.dataset.theme;
    const checkBorders = () => {
      const v = (name) => cs(root).getPropertyValue(name);
      const line = v("--control-line");
      return ["--canvas", "--surface", "--rail", "--panel"].map(name => contrast(line, v(name)));
    };
    root.dataset.theme = "dark";
    const darkBorders = checkBorders();
    root.dataset.theme = "light";
    const lightBorders = checkBorders();
    if (!theme) delete root.dataset.theme;
    else root.dataset.theme = theme;
    const badge = document.createElement("span");
    badge.className = "fit-badge fits";
    const guide = document.createElement("button");
    guide.dataset.guide = "probe";
    guide.setAttribute("aria-expanded", "true");
    const plain = document.createElement("button");
    // A direct grid child would be blockified by the browser.
    document.querySelector("#selection-fit").parentElement.append(badge);
    document.body.append(guide, plain);
    const visual = {
      rootFont: parseFloat(cs(root).fontSize),
      uniqueIds: new Set([...document.querySelectorAll("[id]")].map(el => el.id)).size === document.querySelectorAll("[id]").length,
      badgeDisplay: cs(badge).display,
      badgeRadius: cs(badge).borderRadius,
      badgeBg: cs(badge).backgroundColor,
      activeGuideBg: cs(guide).backgroundColor,
      plainButtonBg: cs(plain).backgroundColor,
      catalogOverflow: cs(document.querySelector(".catalog")).overflowY,
      catalogListOverflow: cs(document.querySelector(".catalog-list")).overflowY,
      dialogHeadPosition: cs(document.querySelector("#help .panel-head")).position,
      actionsOutsideLaunch: !document.querySelector("#launch").contains(document.querySelector("#selection-actions")),
      actionsAboveDetails: Boolean(document.querySelector("#selection-actions").compareDocumentPosition(
        document.querySelector("#verified-details")) & Node.DOCUMENT_POSITION_FOLLOWING),
      controlBorderDark: darkBorders,
      controlBorderLight: lightBorders,
    };
    badge.remove(); guide.remove(); plain.remove();
    return visual;
  })()`);
  assert(polish.rootFont >= 14, "root font scales with rem: " + polish.rootFont);
  assert(polish.uniqueIds, "every control has a unique id");
  for (const [theme, ratios] of [["dark", polish.controlBorderDark], ["light", polish.controlBorderLight]]) {
    assert(ratios.every(ratio => ratio >= 3), theme + " control border contrast: " + JSON.stringify(ratios));
  }
  assert.equal(polish.badgeDisplay, "inline-flex");
  assert.notEqual(polish.badgeRadius, "0px");
  assert.notEqual(polish.badgeBg, "rgba(0, 0, 0, 0)");
  assert.notEqual(polish.activeGuideBg, polish.plainButtonBg, "active guide has a distinct state");
  assert.equal(polish.catalogOverflow, "hidden", "catalog has a single scroll container");
  assert.equal(polish.catalogListOverflow, "auto");
  assert.equal(polish.dialogHeadPosition, "sticky");
  assert(polish.actionsOutsideLaunch && polish.actionsAboveDetails, "load actions stay above verified details");
  for (const width of [390, 728]) {
    await page.send("Emulation.setDeviceMetricsOverride", { width, height: 800, deviceScaleFactor: 1, mobile: false });
    await delay(60);
    const overflow = await evalPage(`[document.documentElement.scrollWidth - innerWidth,
      document.querySelector(".catalog").scrollWidth - document.querySelector(".catalog").clientWidth]`);
    assert(overflow.every(delta => delta <= 1), "no horizontal overflow at " + width + "px: " + JSON.stringify(overflow));
  }
  await page.send("Emulation.clearDeviceMetricsOverride");
  pass("visual-polish", "rem text scale, 3:1 control borders, badges, active guides, sticky heads, single scroller");

  report.launch_calls = await calls("^/api/launch$");
  console.log(JSON.stringify(report));
} finally {
  page?.close();
  if (control) await Promise.race([control.send("Browser.close").catch(() => {}), exited]);
  control?.close();
  if (control) await exited;
}
