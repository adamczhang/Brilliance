// Click races from the 0.4.4 Desktop review, driven in headless Chromium (dashboard_races_test.py).
// The page's fetch is wrapped so a chosen API reply can be held, failed or replaced.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const [chrome, url, profile, firstChat, secondChat, only] = process.argv.slice(2);
// Every step starts from its own page state, so one can run alone (dashboard_races_test.py's
// DASHBOARD_RACE_STEPS), for example to show each one fails on the code before the fix.
const steps = new Set((only || "scan,picker,review,estimate,plan,history,sandbox,status,catalog,view").split(","));
const extras = steps.has("extras");
if (extras) {
  assert.equal(only, "extras", "Use the standalone static fixture for extras");
  assert.match(url, /^http:\/\/127\.0\.0\.1:\d+\/$/);
}
const initial = extras ? "about:blank" : url;
const browser = spawn(chrome, [
  "--headless", "--disable-gpu", "--disable-gpu-compositing", "--disable-software-rasterizer",
  "--disable-crash-reporter", "--disable-background-networking", "--disable-component-update",
  "--disable-sync", "--no-first-run", "--no-default-browser-check", "--remote-debugging-port=0",
  "--window-size=1220,900", "--user-data-dir=" + profile, initial,
], { windowsHide: true, stdio: "ignore" });
const exited = once(browser, "exit");

async function wait(check, label, timeout = 9_000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    const value = await check();
    if (value) return value;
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

let control;
let page;
const report = { view_writes: null, plan: null, catalog: null };
try {
  const active = await wait(() => readFile(join(profile, "DevToolsActivePort"), "utf8").catch(() => ""),
    "headless browser");
  const [port, browserPath] = active.trim().split(/\r?\n/);
  control = await connect("ws://127.0.0.1:" + port + browserPath);
  const endpoint = "http://127.0.0.1:" + port + "/json/list";
  const target = await wait(async () => (await (await fetch(endpoint)).json()).find((item) => item.url === initial), initial);
  page = await connect(target.webSocketDebuggerUrl);

  async function evalPage(expression) {
    const { result, exceptionDetails } = await page.send("Runtime.evaluate", {
      expression, returnByValue: true, awaitPromise: true,
    });
    assert.equal(exceptionDetails, undefined, exceptionDetails?.exception?.description || exceptionDetails?.text);
    return result.value;
  }
  const $ = (selector) => "document.querySelector(" + JSON.stringify(selector) + ")";
  const go = async (hash, view) => {
    await evalPage("location.hash = " + JSON.stringify(hash));
    await wait(() => evalPage("!" + $("#" + view) + ".hidden"), view + " page");
  };
  const held = (pattern) => evalPage("window.__waiting(" + JSON.stringify(pattern) + ")");
  const hold = (pattern) => evalPage("window.__hold(" + JSON.stringify(pattern) + ")");
  const release = (pattern, fail = false) =>
    evalPage("window.__release(" + JSON.stringify(pattern) + ", " + fail + ")");

  await page.send("Emulation.setFocusEmulationEnabled", { enabled: true });
  if (extras) {
    const { runExtras } = await import("./dashboard_races_extras.mjs");
    report.extras = await runExtras({ control, page, url, wait, evalPage, go });
  }
  await wait(() => evalPage("document.readyState === 'complete' && Boolean(" + $("#scan-settings-open") + ")"),
    "Dashboard");
  // The page's fetch hook. The catalog step also installs it before a reload, ahead of the page's own first requests.
  const hooks = `(() => {
    const real = window.fetch.bind(window);
    const holds = new Map();
    window.__log = [];
    window.__chat = null;
    window.__hold = (pattern) => holds.set(pattern, []);
    window.__waiting = (pattern) => holds.get(pattern)?.length || 0;
    window.__release = (pattern, fail) => {
      const waiting = holds.get(pattern) || [];
      holds.delete(pattern);
      for (const resume of waiting) resume(fail);
      return waiting.length;
    };
    window.fetch = async (input, init = {}) => {
      const address = typeof input === "string" ? input : input.url;
      window.__log.push({ address, method: init.method || "GET", body: init.body || null, at: performance.now() });
      // A canned reply is chosen when the request is made, so a held or late request keeps its own reply.
      const canned = window.__canned?.(address, init);
      for (const [pattern, waiting] of holds) {
        if (new RegExp(pattern).test(address)) {
          if (await new Promise((resume) => waiting.push(resume))) throw new TypeError("Failed to fetch");
          break;
        }
      }
      if (canned) return canned;
      if (window.__chat && address.startsWith("/api/chat?")) return window.__chat(await real(input, init));
      if (address === "/api/download-review") return Response.json({ files: [], free_bytes: 1024,
        destination: "fixture", confirmation: "test" });
      if (window.__engine && address === "/api/status") {
        const status = await (await real(input, init)).json();
        return Response.json({ ...status, ...window.__engine });
      }
      if (window.__engine && address === "/api/stop") return Response.json({ generation: 2 });
      return real(input, init);
    };
  })()`;
  if (!extras) await evalPage(hooks);

  if (steps.has("scan")) {
    // 1. Detect local models, then Sandbox, before the preference and catalog reads return.
    //    Live defect: the scan dialog opened over #chat 29 ms after the click.
    await go("#models", "models");
    await hold("^/api/preferences$");
    await evalPage($("#scan-settings-open") + ".click()");
    await wait(async () => await held("^/api/preferences$") === 1, "held scan preference read");
    await go("#chat", "chat");
    await release("^/api/preferences$");
    await wait(() => evalPage("!" + $("#scan-settings-open") + ".disabled"), "scan opener settles");
    await delay(150);
    assert.equal(await evalPage($("#scan-settings") + ".open"), false, "Scan settings opened over Sandbox");
    assert.equal(await evalPage("location.hash"), "#chat");
    // Staying on Local Models still opens it, and closing returns focus to the opener.
    await go("#models", "models");
    await evalPage($("#scan-settings-open") + ".click()");
    await wait(() => evalPage($("#scan-settings") + ".open"), "Scan settings on Local Models");
    await evalPage($("#scan-settings") + ".close()");
    await wait(() => evalPage("document.activeElement.id === 'scan-settings-open'"), "focus back on the opener");
  }

  if (steps.has("picker")) {
    await go("#models", "models");
    await evalPage($("#scan-settings-open") + ".click()");
    await wait(() => evalPage($("#scan-settings") + ".open"), "scan settings");
    const folder = JSON.stringify(join(profile, "..", "workspace"));
    await evalPage(`${$("#scan-folders")}.value = ${folder}; ${$("#choose-scan-folder")}.click()`);
    await wait(() => evalPage("!" + $("#use-picker-folder") + ".disabled"), "valid folder");
    const edit = (value) => evalPage(`${$("#folder")}.value = ${value};
      ${$("#folder")}.dispatchEvent(new Event('input', { bubbles: true }))`);
    await edit("'new path'");
    assert(await evalPage($("#use-picker-folder") + ".disabled"));
    assert.equal(await evalPage($("#folder-list") + ".childElementCount"), 0);
    await edit(folder);
    await hold("^/api/browse");
    await evalPage($("#folder-form") + ".requestSubmit()");
    await wait(() => held("^/api/browse"), "held folder");
    await edit("'newer path'");
    await release("^/api/browse");
    await delay(250);
    assert.equal(await evalPage($("#folder") + ".value"), "newer path");
    assert(await evalPage($("#use-picker-folder") + ".disabled"));
    await evalPage(`${$("#picker")}.close(); ${$("#scan-settings")}.close()`);
  }

  if (steps.has("review")) {
    await go("#models", "models");
    await evalPage($('[data-filter="all"]') + ".click()");
    const absent = $('#model-list [data-profile="absent"]');
    await wait(() => evalPage(`Boolean(${absent})`), "absent profile");
    await evalPage(absent + ".click()");
    await wait(() => evalPage("!" + $("#review-download") + ".disabled"), "review available");
    await hold("^/api/download-review");
    await evalPage($("#review-download") + ".click()");
    await wait(() => held("^/api/download-review"), "held review");
    await go("#chat", "chat");
    await release("^/api/download-review");
    await wait(() => evalPage("!" + $("#review-download") + ".disabled"), "review settled");
    assert.equal(await evalPage($("#download") + ".open"), false);
    await go("#models", "models");
    await evalPage($("#review-download") + ".click()");
    await wait(() => evalPage($("#download") + ".open"), "review opens in Models");
    await go("#chat", "chat");
    assert.equal(await evalPage($("#download") + ".open"), false);
    await go("#models", "models");
  }

  if (steps.has("estimate")) {
    // 2. A finished, then a pending, memory estimate survives engine-port and API-mode edits.
    await evalPage($('[data-filter="all"]') + ".click()");
    await wait(() => evalPage("Boolean(" + $('#model-list [data-profile="tiny"]') + ")"), "tiny profile row");
    await evalPage($('#model-list [data-profile="tiny"]') + ".click()");
    await evalPage(`(() => { const buses = ${$("#buses")}; buses.value = "3";
      buses.dispatchEvent(new Event("input", { bubbles: true })); })()`);
    const estimateShown = "!" + $("#estimate-figures") + ".hidden && " +
      $("#estimate-summary") + ".textContent.includes('weights pool')";
    const edit = (selector, value) => evalPage(`(() => { const field = ${$(selector)};
      if (field.type === "checkbox") field.checked = ${JSON.stringify(Boolean(value))}; else field.value = ${JSON.stringify(String(value))};
      field.dispatchEvent(new Event("input", { bubbles: true }));
      field.dispatchEvent(new Event("change", { bubbles: true })); })()`);
    await wait(() => evalPage("!" + $("#estimate-memory") + ".disabled"), "estimate available",
    ).catch(async (error) => { throw new Error(error.message + ": " + await evalPage($("#estimate-status") + ".textContent")); });
    await evalPage($("#estimate-memory") + ".click()");
    await wait(() => evalPage(estimateShown), "first estimate")
      .catch(async (error) => { throw new Error(error.message + ": " + await evalPage($("#estimate-status") + ".textContent")); });
    await edit("#engine-port", "");
    await edit("#engine-port", "8011");
    await edit("#api-mode", true);
    await edit("#api-mode", false);
    await delay(100);
    assert(await evalPage(estimateShown), "a launch-only edit discarded the finished estimate");
    await edit("#context", "16384");
    await wait(() => evalPage($("#estimate-figures") + ".hidden"), "a context edit still clears the estimate");
    await wait(() => evalPage("!" + $("#estimate-memory") + ".disabled"), "estimate available again");
    await hold("^/api/model-memory-estimate$");
    await evalPage($("#estimate-memory") + ".click()");
    await wait(async () => await held("^/api/model-memory-estimate$") === 1, "held estimate request");
    await edit("#engine-port", "");
    await edit("#api-mode", true);
    await release("^/api/model-memory-estimate$");
    await wait(() => evalPage(estimateShown), "pending estimate kept across launch-only edits");
    assert.match(await evalPage($("#estimate-status") + ".textContent"), /16,384 context tokens/);
    await edit("#api-mode", false);
  }

  if (steps.has("plan")) {
    // 6. Plan details from canned replies, so no plan process or machine reading runs: requested and
    //    effective settings with the engine's reason, tiers, refusals with their shortfall, legacy and newer
    //    formats, freshness at its exact thresholds and one below, and late memory readings. The page clock
    //    is frozen so the 600 s threshold is exact. Load must never change because of any of it.
    await go("#models", "models");
    await evalPage($('[data-filter="all"]') + ".click()");
    await wait(() => evalPage("Boolean(" + $('#model-list [data-profile="tiny"]') + ")"), "tiny profile row");
    await evalPage($('#model-list [data-profile="tiny"]') + ".click()");
    const edit = (selector, value) => evalPage(`(() => { const field = ${$(selector)};
      if (field.type === "checkbox") field.checked = ${JSON.stringify(Boolean(value))}; else field.value = ${JSON.stringify(String(value))};
      field.dispatchEvent(new Event("input", { bubbles: true }));
      field.dispatchEvent(new Event("change", { bubbles: true })); })()`);
    for (const field of ["#context", "#parallel", "#engine-port"]) await edit(field, "");
    await edit("#api-mode", false);
    await edit("#buses", "3");
    const MiB = 1024 ** 2;
    const GiB = 1024 ** 3;
    const taken = "2026-12-14T21:05:38.031Z";
    const T = Date.parse(taken);
    const required = 24 * GiB;
    const others = 2 * GiB;
    await evalPage(`(() => {
      window.__plan = { now: ${T + 21_000}, realNow: Date.now, snapshots: [], estimates: [], deferred: [],
        estimate: null, samples: [] };
      Date.now = () => window.__plan.now;
      window.__canned = (address, init) => {
        const body = init.body ? JSON.parse(init.body) : {};
        if (address === "/api/model-memory-estimate" && window.__plan.estimate) {
          window.__plan.estimates.push(body);
          return window.__plan.estimate(body);
        }
        if (address === "/api/model-memory-snapshot") {
          window.__plan.snapshots.push(body);
          const next = window.__plan.samples.shift();
          return next ? next(body) : Response.json({ generation: body.generation, snapshot: null });
        }
        return undefined;
      };
      // A reply that waits until the test resolves it, by its order of arrival.
      window.__plan.later = (make) => (body) => new Promise((resolve) =>
        window.__plan.deferred.push(() => resolve(make(body))));
    })()`);
    const facts = (extra = "") => `({ minor: 0, snapshot_to: ${JSON.stringify(taken)},
      cards: { "pci-bus:3": { other_processes: ${others} } }, required_available: ${required},
      available: ${90 * GiB}, shortfall: 0, pins_lower_bound: false,
      verdict: { ok: true, code: "", stage: "from-the-plans" }, limiting: null,
      changed: [{ key: "--max-num-seqs", requested: 4, effective: 2, changed_by: "busy-card-fit" }],
      ranks: [{ rank: 0, planned: true, units: { vram: 2048, pool: 896, ram: 192, drive: 0, mapped: 0 },
        bytes: { vram: ${16 * GiB}, pool: ${7 * GiB}, ram: ${1536 * MiB}, drive: 0, mapped: 0 } }],
      unknown: ["snapshot.cards[0].vram_free"],
      fit_notice: "other programs hold 2.0 GiB on this card: serving 2 concurrent requests instead of 4", ${extra} })`;
    const budget = (fields) => `(body) => Response.json({ generation: body.generation, version: 1,
      max_model_len: 32768, max_num_seqs: 2, ranks: [{ rank: 0, bdf: "0000:03:00.0", integrated: false,
        weights_pool_bytes: ${20 * GiB}, kv_budget_bytes: ${4 * GiB}, arena_and_scratch_bytes: ${768 * MiB},
        batch_and_tier_staging_bytes: ${64 * MiB}, expert_prefetch_bytes: ${256 * MiB} }], ${fields} })`;
    const refused = (fields, extra = "") => `(body) => Response.json({ error: "GPU memory estimate refused. Not enough available RAM for this plan.",
      generation: body.generation, refused: true, plan_state: "ok", plan: { ...${facts(`verdict: { ok: false, code: "host-floor",
        stage: "before-the-pools" }, limiting: { resource: "host-ram", code: "host-floor" }, available: ${14 * GiB},
        shortfall: ${10 * GiB}, changed: [], fit_notice: null, ranks: [{ rank: 0, planned: false, units: null, bytes: null }]`)},
        ${extra} }, ${fields} }, { status: 400 })`;
    // A machine reading: captured `at` ms after the plan's snapshot (or a raw string), with RAM and bus 3. Its
    // RAM (`ram`) and other programs' GPU memory (`busy`) were each read over their own span, by default just
    // before the capture: [from, to] in ms after the plan's snapshot (or raw strings), else a raw expression.
    const stampAt = (offset) => typeof offset === "string" ? JSON.stringify(offset) : `new Date(${T} + ${offset}).toISOString()`;
    const span = (value) => Array.isArray(value) ? `{ from: ${stampAt(value[0])}, to: ${stampAt(value[1])} }` : value;
    const sample = ({ at = 5_000, available = required, growth = 0, cards, generation = "body.generation",
      snapshot, ram, busy, samples } = {}) => {
      const base = typeof at === "number" ? at : 5_000;
      return `(body) => Response.json({ generation: ${generation}, snapshot: ${snapshot ?? `{
        captured_utc: ${stampAt(at)},
        available: ${available}, cards: ${cards ?? `{ "pci-bus:3": { other_processes: ${others + growth} } }`},
        samples: ${samples ?? `{ machine: ${span(ram ?? [base - 120, base - 113])},
          other_processes: ${span(busy ?? [base - 110, base - 30])} }`} }`} })`;
    };
    const queue = (...makers) => evalPage(`window.__plan.samples.push(${makers.join(", ")})`);
    const setNow = (offset) => evalPage(`window.__plan.now = ${T + offset}`);
    const repaint = () => evalPage($("#launch") + ".dispatchEvent(new Event('input'))");
    const panel = () => evalPage(`(() => {
      const text = (selector) => document.querySelector(selector).textContent;
      const items = (selector) => [...document.querySelector(selector).children].map((node) => node.textContent);
      return { status: text("#estimate-status"), error: ${$("#estimate-status")}.classList.contains("error"),
        figures: !${$("#estimate-figures")}.hidden, note: text("#estimate-note"), changes: items("#estimate-changes"),
        state: ${$("#estimate-freshness")}.hidden ? null : ${$("#estimate-state")}.dataset.state ?? "",
        age: text("#estimate-age"), reasons: items("#estimate-reasons"), live: text("#estimate-live"),
        refresh: ${$("#estimate-refresh")}.hidden ? null : ${$("#estimate-refresh")}.disabled ? "busy" : "ready",
        refusal: ${$("#estimate-refusal")}.hidden ? null : [...document.querySelectorAll(
          "#estimate-refusal :is(p, dt, dd)")].map((node) => node.textContent), tiers: items("#estimate-tiers"),
        unknown: text("#estimate-unknown"), load: ${$("#start")}.disabled, estimate: ${$("#estimate-memory")}.disabled,
        snapshots: window.__plan.snapshots.length,
        probes: window.__log.filter(({ address }) => address === "/api/model-memory-snapshot").length };
    })()`);
    const estimate = async (reply, label) => {
      await evalPage(`window.__plan.estimate = ${reply}`);
      await wait(() => evalPage("!" + $("#estimate-memory") + ".disabled"), "estimate available for " + label);
      const before = await evalPage("window.__plan.estimates.length");
      await evalPage($("#estimate-memory") + ".click()");
      await wait(async () => await evalPage("window.__plan.estimates.length") > before, "estimate request for " + label);
      await wait(() => evalPage("!" + $("#estimate-memory") + ".disabled"), label + " settled");
      return panel();
    };
    const refreshMemory = async (...makers) => {
      await queue(...makers);
      const before = await evalPage("window.__plan.snapshots.length");
      await evalPage($("#estimate-refresh") + ".click()");
      await wait(async () => (await panel()).snapshots === before + 1 && (await panel()).refresh === "ready", "memory reading");
      return panel();
    };

    await wait(() => evalPage("!" + $("#estimate-memory") + ".disabled"), "estimate available");
    const loadBefore = await evalPage($("#start") + ".disabled");
    const generation = await evalPage(`fetch('/api/status', { headers: { 'X-Brilliance-Dashboard': '1' } })
      .then((reply) => {
        if (!reply.ok) throw new Error('Status request failed with HTTP ' + reply.status);
        return reply.json();
      }).then((status) => status.generation)`);
    assert.ok(Number.isSafeInteger(generation) && generation >= 0, 'Expected a real engine generation');

    // A valid plan: requested against effective with the engine's reason, tiers and units, one reading.
    await queue(sample({ at: 5_000, available: required, growth: 256 * MiB - 1 }));
    await estimate(budget(`plan_state: "ok", plan: ${facts()}`), "plan");
    await wait(async () => (await panel()).state === "fresh" && (await panel()).age.includes("memory checked"), "first reading");
    let shown = await panel();
    assert.equal(shown.figures, true);
    assert.equal(shown.error, false);
    assert.equal(shown.status, "PCI bus 3 · Reduced plan · 32,768 context tokens per request · 2 concurrent slots (4 requested)");
    assert(await evalPage($("#estimate-status") + ".classList.contains('reduced-limits')"));
    assert.deepEqual(shown.changes, [
      "Parallel requests: 4 requested, 2 planned (the engine lowered it because other programs use memory on this card).",
      "Engine: other programs hold 2.0 GiB on this card: serving 2 concurrent requests instead of 4"]);
    assert.equal(shown.age, "Measured 21 s ago · memory checked 16 s ago");
    assert.deepEqual(shown.reasons, []);
    assert.deepEqual(shown.tiers, ["GPU memory", "2,048 experts · 16 GiB", "Pinned RAM pool", "896 experts · 7 GiB",
      "RAM store", "192 experts · 1.5 GiB", "Drive", "0 experts · 0 bytes", "Mapped from the model file", "0 experts · 0 bytes"]);
    assert.equal(shown.unknown, "Not reported for this plan: free GPU memory.");
    assert.equal(shown.note, "");
    assert.equal(shown.load, loadBefore, "a plan or its reading changed Load");
    assert.equal(await evalPage($("#estimate-memory") + ".textContent"), "Estimate again");
    assert.deepEqual(await evalPage("window.__plan.snapshots"), [{ generation }]);

    // Status ticks only update the age line: no second machine reading.
    await delay(4_500);
    shown = await panel();
    assert.equal(shown.snapshots, 1, "a status tick read the machine again");
    assert.equal(shown.probes, 1);

    // Age: one millisecond below 600 s is current; exactly 600 s is stale. Load stays as it was.
    for (const [offset, state] of [[599_000, "fresh"], [599_999, "fresh"], [600_000, "stale"], [1_523_000, "stale"]]) {
      await setNow(offset);
      await repaint();
      shown = await panel();
      assert.equal(shown.state, state, `age ${offset} ms`);
      assert.deepEqual(shown.reasons, state === "stale" ? ["Measured 10 minutes ago or more."] : [], `age ${offset} ms`);
      assert.equal(shown.load, loadBefore, "a stale estimate changed Load");
      assert.equal(shown.figures, true, "a stale estimate must stay visible");
    }
    assert.equal(shown.age, "Measured 25 min ago · memory checked 25 min ago");
    assert.match(shown.live, /^Estimate again for current figures\. Load is not blocked/);
    assert.equal(shown.snapshots, 1, "rendering read the machine again");
    await setNow(60_000);
    await repaint();

    // Available RAM: one byte below the plan's need is stale, exactly the need is current.
    shown = await refreshMemory(sample({ available: required - 1 }));
    assert.equal(shown.state, "stale");
    assert.deepEqual(shown.reasons, ["Available RAM is 1 byte short of the 24 GiB this plan needs."]);
    assert.equal(shown.load, loadBefore);
    shown = await refreshMemory(sample({ available: required }));
    assert.equal(shown.state, "fresh");
    // Other programs on the same card: exactly 256 MiB more is stale, one byte less is current.
    shown = await refreshMemory(sample({ growth: 256 * MiB }));
    assert.deepEqual(shown.reasons, ["Other programs now use 256 MiB more GPU memory on PCI bus 3."]);
    shown = await refreshMemory(sample({ growth: 256 * MiB - 1 }));
    assert.equal(shown.state, "fresh");
    // Only a newer, valid reading of the same card is compared; unknowns stay unknown.
    const bad = { available: 1, growth: 8 * GiB };
    for (const [at, note] of [[-1_000, /not newer than this estimate/], [0, /not newer than this estimate/],
      [61_000, /later than this PC’s clock/], ["2026-12-14 21:06", /no valid time/], ["2026-02-31T00:00:00Z", /no valid time/]]) {
      shown = await refreshMemory(sample({ ...bad, at }));
      assert.equal(shown.state, "unknown", String(at));
      assert.match(shown.live, note, String(at));
    }
    // BRT review F4: each figure is compared only when its own reading began after the plan's reading ended,
    // whatever the capture time says. The plan's reading ended at T; the clock is T + 60 s.
    const ramNote = (what) => `The latest RAM reading ${what}, so it was not compared.`;
    const busyNote = (what) => `The latest reading of other programs’ GPU memory ${what}, so it was not compared.`;
    const bothNote = (what) => `The latest memory reading ${what}, so it was not compared.`;
    // The review's counterexample: captured 69 ms after the plan, but other programs were read 11 ms before it.
    shown = await refreshMemory(sample({ at: 69, growth: 8 * GiB, ram: [40, 45], busy: [-51, -11] }));
    assert.equal(shown.state, "unknown");
    assert.deepEqual(shown.reasons, []);
    assert.equal(shown.live, busyNote("was taken before this estimate"));
    // Span boundaries against the plan's time T: ending at T is older, starting at T overlaps, starting 1 ms
    // after T is newer and compared. Ending at the PC's clock is compared; 1 ms later is not.
    for (const [busy, note] of [[[-10, 0], "was taken before this estimate"], [[-10, 1], "began before this estimate was measured"],
      [[0, 30], "began before this estimate was measured"], [[1, 30], null], [[1, 60_000], null],
      [[1, 60_001], "is timed later than this PC’s clock"]]) {
      shown = await refreshMemory(sample({ at: 60_000, growth: 256 * MiB, ram: [1, 2], busy }));
      assert.equal(shown.state, note ? "unknown" : "stale", String(busy));
      assert.deepEqual(shown.reasons, note ? [] : ["Other programs now use 256 MiB more GPU memory on PCI bus 3."], String(busy));
      assert.equal(shown.live, note ? busyNote(note)
        : "Estimate again for current figures. Load is not blocked: it checks memory when it starts.", String(busy));
    }
    // The same boundaries for Available RAM: a reading 1 byte short is compared only when its span is newer.
    for (const [ram, note] of [[[-10, 0], "was taken before this estimate"], [[0, 30], "began before this estimate was measured"],
      [[1, 60_001], "is timed later than this PC’s clock"]]) {
      shown = await refreshMemory(sample({ at: 60_000, available: 1, ram, busy: [1, 2] }));
      assert.equal(shown.state, "unknown", String(ram));
      assert.deepEqual(shown.reasons, [], String(ram));
      assert.equal(shown.live, ramNote(note), String(ram));
    }
    shown = await refreshMemory(sample({ at: 60_000, available: required - 1, ram: [1, 60_000], busy: [1, 2] }));
    assert.equal(shown.state, "stale");
    assert.deepEqual(shown.reasons, ["Available RAM is 1 byte short of the 24 GiB this plan needs."]);
    // Missing, unknown and malformed reading times are told apart; none is compared.
    for (const [fields, live] of [
      [{ samples: "undefined" }, bothNote("does not say when it was taken")],
      [{ samples: "null" }, bothNote("does not say when it was taken")],
      [{ samples: "{}" }, bothNote("does not say when it was taken")],
      [{ ram: "null" }, ramNote("does not say when it was taken")],
      [{ busy: '"unknown"' }, busyNote("was taken at a time the engine could not read")],
      [{ ram: '"unknown"', busy: '"unknown"' }, bothNote("was taken at a time the engine could not read")],
      [{ busy: '"malformed"' }, busyNote("has a time that could not be read")],
      [{ ram: [4_000, 3_999] }, ramNote("has a time that could not be read")],
      [{ ram: ["2026-02-31T00:00:00Z", 3_999] }, ramNote("has a time that could not be read")],
      [{ busy: "{ from: null, to: null }" }, busyNote("has a time that could not be read")],
      [{ busy: '"later"' }, busyNote("has a time that could not be read")],
      [{ ram: "7", busy: "[]" }, bothNote("has a time that could not be read")],
      [{ ram: '"unknown"', busy: [-10, 0] }, `${ramNote("was taken at a time the engine could not read")} ${busyNote("was taken before this estimate")}`],
      [{ ram: "null", busy: '"unknown"' }, `${ramNote("does not say when it was taken")} ${busyNote("was taken at a time the engine could not read")}`]]) {
      shown = await refreshMemory(sample({ ...fields, available: required, growth: 0 }));
      assert.equal(shown.state, "unknown", JSON.stringify(fields));
      assert.deepEqual(shown.reasons, [], JSON.stringify(fields));
      assert.equal(shown.live, live, JSON.stringify(fields));
    }
    // A partial reading keeps the definite reason the timed figure gives: RAM short with other programs untimed,
    // and other programs' growth with RAM untimed.
    shown = await refreshMemory(sample({ available: required - 1, growth: 8 * GiB, busy: '"unknown"' }));
    assert.equal(shown.state, "stale");
    assert.deepEqual(shown.reasons, ["Available RAM is 1 byte short of the 24 GiB this plan needs."]);
    assert.match(shown.live, /^Estimate again for current figures\. .* The latest reading of other programs’ GPU memory was taken at a time/);
    shown = await refreshMemory(sample({ available: 1, growth: 256 * MiB, ram: "null" }));
    assert.equal(shown.state, "stale");
    assert.deepEqual(shown.reasons, ["Other programs now use 256 MiB more GPU memory on PCI bus 3."]);
    assert.match(shown.live, /The latest RAM reading does not say when it was taken, so it was not compared\.$/);
    // Both timed and newer: current again.
    shown = await refreshMemory(sample({ growth: 256 * MiB - 1 }));
    assert.equal(shown.state, "fresh");
    assert.equal(shown.live, "");
    shown = await refreshMemory(sample({ available: null, cards: `{ "pci-bus:9": { other_processes: ${20 * GiB} } }` }));
    assert.equal(shown.state, "unknown");
    assert.match(shown.live, /Available RAM now: not known\. Other programs’ GPU memory on PCI bus 3 now: not known\./);
    shown = await refreshMemory(sample({ available: -5, cards: `{ "pci-bus:3": { other_processes: ${2 ** 53} } }` }));
    assert.equal(shown.state, "unknown", "an out-of-range reading must read as unknown");
    shown = await refreshMemory(sample({ snapshot: "null" }));
    assert.equal(shown.state, "unknown");
    assert.equal(shown.live, "A memory reading is not available on this PC now.");
    assert.equal(shown.age, "Measured 1 min ago");
    // A reply for another generation is dropped: the earlier state stays.
    await refreshMemory(sample({ growth: 256 * MiB - 1 }));
    shown = await refreshMemory(sample({ available: 1, generation: "body.generation + 1" }));
    assert.equal(shown.state, "fresh");
    assert.match(shown.age, /memory checked/);

    // Late readings: one in flight while the inputs change is dropped, even when it lands after a newer one.
    await queue(`window.__plan.later(${sample({ available: 1 })})`);
    await evalPage($("#estimate-refresh") + ".click()");
    await wait(async () => (await panel()).refresh === "busy", "reading in flight");
    shown = await panel();
    assert.equal(shown.load, loadBefore, "a memory reading in flight held Load");
    assert.equal(shown.estimate, false, "a memory reading in flight held Estimate again");
    assert.equal(await evalPage($("#estimate-refresh") + ".textContent"), "Checking memory…");
    await edit("#context", "16384");
    await wait(async () => (await panel()).state === null && !(await panel()).figures, "an input change clears the estimate");
    assert(!await evalPage($("#estimate-status") + ".classList.contains('reduced-limits')"));
    assert.doesNotMatch((await panel()).status, /requested/);
    await queue(`window.__plan.later(${sample({ growth: 0 })})`);
    await estimate(budget(`max_model_len: 16384, plan_state: "ok", plan: ${facts()}`), "second plan");
    await wait(async () => await evalPage("window.__plan.deferred.length") === 2, "second reading requested");
    await evalPage("window.__plan.deferred[1]()");
    await wait(async () => (await panel()).age.includes("memory checked"), "newer reading");
    await evalPage("window.__plan.deferred[0]()");
    await delay(200);
    shown = await panel();
    assert.equal(shown.state, "fresh", "a reading for the replaced estimate was applied");
    assert.deepEqual(shown.reasons, []);
    // A reading that lands after the GPU selection changed is dropped as well.
    await queue(`window.__plan.later(${sample({ available: 1 })})`);
    await evalPage($("#estimate-refresh") + ".click()");
    await wait(async () => await evalPage("window.__plan.deferred.length") === 3, "third reading requested");
    await edit("#buses", "");
    await wait(async () => (await panel()).state === null, "selection change clears the estimate");
    await evalPage("window.__plan.deferred[2]()");
    await edit("#buses", "3");
    await delay(200);
    shown = await panel();
    assert.equal(shown.state, null);
    assert.equal(shown.figures, false);
    // A late estimate reply after an input change is dropped and starts no reading.
    const readings = shown.snapshots;
    await evalPage(`window.__plan.estimate = window.__plan.later(${budget(`plan_state: "ok", plan: ${facts()}`)})`);
    await wait(() => evalPage("!" + $("#estimate-memory") + ".disabled"), "estimate available");
    await evalPage($("#estimate-memory") + ".click()");
    await wait(async () => await evalPage("window.__plan.deferred.length") === 4, "held estimate");
    await edit("#context", "8192");
    await evalPage("window.__plan.deferred[3]()");
    await wait(() => evalPage("!" + $("#estimate-memory") + ".disabled"), "late estimate settled");
    await delay(200);
    shown = await panel();
    assert.equal(shown.figures, false, "a late estimate reply was shown");
    assert.equal(shown.snapshots, readings, "a late estimate reply read the machine");
    await edit("#context", "");

    // Capture times the estimate itself cannot vouch for: freshness unknown, never current.
    for (const [stamp, note] of [["undefined", "This estimate has no capture time."],
      ["null", "This estimate has no capture time."],
      ['"2026-14-40T99:00:00Z"', "This estimate’s capture time could not be read."],
      [JSON.stringify(new Date(T + 61_000).toISOString()), "This estimate’s capture time is later than this PC’s clock."]]) {
      await queue(sample({ available: 1 }));
      await estimate(budget(`plan_state: "ok", plan: ${facts(`snapshot_to: ${stamp}`)}`), "stamp " + stamp);
      await wait(async () => (await panel()).refresh === "ready" && (await panel()).state !== null, "reading for " + stamp);
      shown = await panel();
      assert.equal(shown.state, "unknown", stamp);
      assert.match(shown.age, /^Capture time unknown( · memory checked 55 s ago)?$/, stamp);
      assert.equal(shown.live, note, stamp);
      assert.deepEqual(shown.reasons, [], stamp);
      assert.equal(shown.load, loadBefore);
    }

    // Engine text that is not plain, and settings Desktop cannot name, are not echoed.
    await estimate(budget(`plan_state: "ok", plan: ${facts(`fit_notice: "see C:/Users/user/run.log <b>now</b>",
      changed: [{ key: "--max-model-len", requested: 32768, effective: 16384, changed_by: "startup-resolution" },
        { key: "rm -rf", requested: "x", effective: 3, changed_by: 7 },
        { key: "--expert-ram-mib", requested: 2048, effective: 1024, changed_by: "busy-card-fit" }]`)}`), "unusual text");
    shown = await panel();
    assert.deepEqual(shown.changes, [
      "Context tokens: 32,768 requested, 16,384 planned (the engine set it at startup).",
      "Another setting: unreadable requested, 3 planned (reason not reported).",
      "Expert RAM store: 2 GiB requested, 1 GiB planned (the engine lowered it because other programs use memory on this card)."]);

    // Rows shaped as a real engine writes them. The explicit parallel override keeps requested and planned with the
    // engine's reason. The GPU budgets no flag sets show only what was planned, even when a requested zero arrives.
    // The pinned pool the profile set keeps its request beside the planned size (BRT review F2: the companion passes a
    // pool request only from the profile or command line). The producer's RAM fallback notice is shown as written,
    // within the unchanged 240-character limit.
    const ramNotice = "Other programs are using GPU memory. The plan could not reserve RAM for experts. " +
      "Reading them from disk can make responses much slower.";
    const engineShaped = facts(`fit_notice: ${JSON.stringify(ramNotice)},
      changed: [{ key: "--max-num-seqs", requested: 4, effective: 2, changed_by: "busy-card-fit" },
        { key: "--host-pool-mib", requested: 8192, effective: 8806, changed_by: "startup-resolution" },
        { key: "--weights-disk-tier", requested: false, effective: true, changed_by: null },
        { key: "--vram-weights-mib", requested: null, effective: 19968, changed_by: "startup-resolution" },
        { key: "--vram-kv-mib", requested: 0, effective: 4096, changed_by: "startup-resolution" }]`);
    shown = await estimate(budget(`plan_state: "ok", plan: ${engineShaped}`), "engine-shaped plan");
    assert.equal(shown.error, false);
    assert.deepEqual(shown.changes, [
      "Parallel requests: 4 requested, 2 planned (the engine lowered it because other programs use memory on this card).",
      "Pinned RAM pool: 8 GiB requested, 8.6 GiB planned (the engine set it at startup).",
      "Drive tier: off requested, on planned (reason not reported).",
      "GPU weights budget: 19.5 GiB planned (the engine set it at startup).",
      "GPU KV budget: 4 GiB planned (the engine set it at startup).",
      `Engine: ${ramNotice}`]);
    assert(!shown.changes.some((line) => /\b0 bytes requested/.test(line)), "a requested zero was shown");
    // One character past the limit is still withheld.
    const pastLimit = ramNotice + " ab".repeat(Math.floor((240 - ramNotice.length) / 3)) + "c";
    assert.equal(pastLimit.length, 241);
    shown = await estimate(budget(`plan_state: "ok", plan: ${facts(`fit_notice: ${JSON.stringify(pastLimit)}`)}`),
      "notice past the limit");
    assert.deepEqual(shown.changes, [
      "Parallel requests: 4 requested, 2 planned (the engine lowered it because other programs use memory on this card)."]);

    // A real engine refusal (HTTP 400): the error stays, with the limit and shortfall beside it. No budgets,
    // no reading, Load unchanged.
    const readingsBefore = (await panel()).snapshots;
    shown = await estimate(refused(""), "refusal");
    assert.equal(shown.error, true);
    assert.equal(shown.status, "GPU memory estimate refused. Not enough available RAM for this plan.");
    assert.equal(shown.figures, false, "a refusal was shown as a plan");
    assert.deepEqual(shown.refusal, ["Limited by available RAM. The engine stopped before placing experts.",
      "Needs available", "24 GiB", "Available", "14 GiB", "Short by", "10 GiB",
      "This is an estimate. Load is not blocked: it checks memory when it starts."]);
    assert.equal(shown.refresh, null);
    assert.equal(shown.state, "unknown", "a refusal without current readings must not say Current");
    assert.deepEqual(shown.changes, []);
    assert.equal(shown.load, loadBefore, "a refusal changed Load");
    assert.equal(shown.estimate, false);
    await delay(300);
    assert.equal((await panel()).snapshots, readingsBefore, "a refusal read the machine");
    // The engine's refusal as it writes it, prefixed with the admission stage, beside engine-shaped rows and the RAM
    // fallback notice: the error is shown as written, with the same limit and shortfall, and nothing else.
    const prefixed = "GPU memory estimate refused. host admission (before the pools): host memory check [host-floor]: " +
      "not enough evidence of fit; the plan needs 24.0 GiB available (6.0 GiB floor included), 14.0 GiB is available";
    shown = await estimate(refused(`error: ${JSON.stringify(prefixed)}`, `fit_notice: ${JSON.stringify(ramNotice)},
      changed: [{ key: "--host-pool-mib", requested: 8192, effective: 8806, changed_by: "startup-resolution" },
        { key: "--vram-weights-mib", requested: null, effective: 19968, changed_by: "startup-resolution" },
        { key: "--vram-kv-mib", requested: 0, effective: 4096, changed_by: "startup-resolution" }]`), "prefixed refusal");
    assert.equal(shown.error, true);
    assert.equal(shown.status, prefixed);
    assert.equal(shown.figures, false, "a prefixed refusal was shown as a plan");
    assert.deepEqual(shown.refusal, ["Limited by available RAM. The engine stopped before placing experts.",
      "Needs available", "24 GiB", "Available", "14 GiB", "Short by", "10 GiB",
      "This is an estimate. Load is not blocked: it checks memory when it starts."]);
    assert.deepEqual(shown.changes, []);
    assert.equal(shown.load, loadBefore, "a prefixed refusal changed Load");
    await delay(300);
    assert.equal((await panel()).snapshots, readingsBefore, "a prefixed refusal read the machine");
    // Refusals without coherent plan facts keep today's error alone.
    for (const [reply, label] of [
      [`(body) => Response.json({ error: "GPU memory estimate refused. Host floor." }, { status: 400 })`, "legacy refusal"],
      [refused("", "verdict: { ok: true }"), "refusal claiming admission"],
      [refused('generation: body.generation + 1'), "refusal for another generation"],
      [refused('plan_state: "malformed"'), "malformed refusal"],
      [refused("", "verdict: null"), "refusal without a verdict"],
      [`(body) => Response.json({ error: "Wait for the current Desktop operation to finish before estimating.", refused: true,
        generation: body.generation, plan_state: "ok", plan: ${facts()} }, { status: 409 })`, "refused flag on another status"]]) {
      shown = await estimate(reply, label);
      assert.equal(shown.error, true, label);
      assert.equal(shown.refusal, null, label);
      assert.equal(shown.figures, false, label);
      assert.equal(shown.state, null, label);
      assert.equal(shown.load, loadBefore, label);
    }
    assert.equal((await panel()).snapshots, readingsBefore, "an error read the machine");

    // Older and newer formats keep today's budgets, say what is missing, and read nothing more.
    for (const [fields, note] of [
      ["", "This engine reported budgets only, without a capture time or plan details."],
      ['plan_state: "legacy", plan: null', "This engine reported budgets only, without a capture time or plan details."],
      ['plan_state: "unsupported-major", plan: null', "Plan details need a newer Brilliance Desktop."],
      ['plan_state: "malformed", plan: null', "Plan details could not be read."],
      ['plan_state: "brand-new", plan: null', "Plan details could not be read."],
      ['plan_state: "ok", plan: null', "Plan details could not be read."],
      [`plan_state: "ok", plan: ${facts('verdict: { ok: false, code: "host-floor" }')}`, "Plan details could not be read."]]) {
      shown = await estimate(budget(fields), fields || "legacy reply");
      assert.equal(shown.figures, true, fields);
      assert.equal(shown.error, false, fields);
      assert.equal(shown.note, note, fields);
      assert.equal(shown.state, null, fields);
      assert.deepEqual([shown.changes, shown.tiers, shown.refusal, shown.refresh], [[], [], null, null], fields);
      assert.equal(shown.load, loadBefore, fields);
    }
    await delay(300);
    assert.equal((await panel()).snapshots, readingsBefore, "a legacy or unsupported plan read the machine");

    // An admitted budget can show a reduction against its own request without any notice or change list.
    shown = await estimate(budget(`max_model_len: 89900, max_num_seqs: 1,
      requested: { max_model_len: 156000, max_num_seqs: 2 }, plan_state: "legacy"`), "reduced budget");
    assert.equal(shown.status, "PCI bus 3 · Reduced plan · 89,900 context tokens per request (156,000 requested) · " +
      "1 concurrent slot (2 requested)");
    assert.equal(shown.load, loadBefore);
    shown = await estimate(budget(`requested: { max_model_len: 32768, max_num_seqs: 2 },
      max_num_batched_tokens: 512, plan_state: "legacy"`), "matching budget");
    assert.equal(shown.status, "PCI bus 3 · Planned · 32,768 context tokens per request · 2 concurrent slots · " +
      "Batch budget of 512 tokens per step");
    assert(!await evalPage($("#estimate-status") + ".classList.contains('reduced-limits')"));

    // Phone and narrow widths in the dark theme: everything readable, details open, nothing scrolls sideways.
    await setNow(700_000);
    await queue(sample({ available: required - 1, growth: 256 * MiB }));
    await estimate(budget(`plan_state: "ok", plan: ${facts()}`), "narrow");
    await wait(async () => (await panel()).reasons.length === 3, "every stale reason");
    await evalPage($("#estimate-figures") + ".open = true");
    const layoutAt = async (width) => {
      await page.send("Emulation.setDeviceMetricsOverride", { width, height: 800, deviceScaleFactor: 1, mobile: false });
      await delay(150);
      return evalPage(`(() => {
        const panel = ${$("#memory-estimate")};
        panel.scrollIntoView();
        const style = (selector) => getComputedStyle(document.querySelector(selector));
        return { page: document.documentElement.scrollWidth <= innerWidth,
          panel: panel.clientWidth > 0 && panel.scrollWidth <= panel.clientWidth,
          dark: document.documentElement.dataset.theme !== "light" && getComputedStyle(document.documentElement).colorScheme.includes("dark"),
          readable: ["#estimate-age", "#estimate-reasons", "#estimate-live", "#estimate-tiers", "#estimate-changes"]
            .every((selector) => style(selector).color !== style("html").backgroundColor && parseFloat(style(selector).fontSize) >= 11) };
      })()`);
    };
    for (const width of [390, 728]) {
      assert.deepEqual(await layoutAt(width), { page: true, panel: true, dark: true, readable: true }, `width ${width}`);
    }
    // The same with engine-shaped rows and the RAM fallback notice, the longest lines the panel lists.
    await queue(sample({ available: required - 1, growth: 256 * MiB }));
    await estimate(budget(`plan_state: "ok", plan: ${engineShaped}`), "narrow engine-shaped plan");
    await wait(async () => (await panel()).reasons.length === 3, "every stale reason, engine-shaped");
    await evalPage($("#estimate-figures") + ".open = true");
    assert.equal((await panel()).changes.length, 6);
    for (const width of [390, 728]) {
      assert.deepEqual(await layoutAt(width), { page: true, panel: true, dark: true, readable: true },
        `engine-shaped plan at width ${width}`);
    }
    await estimate(refused(""), "narrow refusal");
    for (const width of [390, 728]) {
      await page.send("Emulation.setDeviceMetricsOverride", { width, height: 800, deviceScaleFactor: 1, mobile: false });
      await delay(150);
      assert(await evalPage("document.documentElement.scrollWidth <= innerWidth && " + $("#memory-estimate") +
        ".scrollWidth <= " + $("#memory-estimate") + ".clientWidth"), `refusal at width ${width}`);
    }

    // BRT review F1-F3 with the facts the companion gives for the two plan reports a real engine wrote (job b5cb:
    // dense and routed, bus 3; asserted in dashboard_test.py CapturedPlanReportTests). Both RAM needs leave out pins
    // the plan makes (pins_lower_bound true): never an exact total, never proof memory is enough, and the dense
    // plan's unrecorded checkpoint pins are named. The routed profile's 8,960 MiB pool request is shown beside the
    // 9,930 MiB the engine planned; the dense pool's derived default shows only what was planned. The stale
    // thresholds stay exact, and Load never changes.
    const pinTrue = "Some pinned memory is missing from this estimate. The plan may need more RAM. Current describes the readings. Load checks whether the model fits.";
    const pinUnknown = "This estimate may omit some pinned memory. The plan may need more RAM. Current describes the readings. Load checks whether the model fits.";
    const staleLead = "Estimate again for current figures. Load is not blocked: it checks memory when it starts.";
    const startup = (key, effective, requested = null) =>
      `{ key: "${key}", requested: ${requested}, effective: ${effective}, changed_by: "startup-resolution" }`;
    const captured = {
      dense: { taken: "2026-12-15T07:10:16.836Z", required: 15_763_371_528, available: 103_227_105_280,
        changed: [startup("--host-pool-mib", 616), startup("--vram-weights-mib", 17203), startup("--vram-kv-mib", 11971)],
        units: "{ vram: 0, pool: 0, ram: 0, drive: 0, mapped: 0 }", bytes: "{ vram: 0, pool: 0, ram: 0, drive: 0, mapped: 0 }",
        unknown: '["snapshot.cards[0].vram_free", "candidate.checkpoint_pins"]',
        budgets: `max_model_len: 32768, max_num_seqs: 5, ranks: [{ rank: 0, bdf: "0000:03:00.0", integrated: false,
          weights_pool_bytes: 18038652928, kv_budget_bytes: 12552503296, arena_and_scratch_bytes: 993275904,
          batch_and_tier_staging_bytes: 72422408, expert_prefetch_bytes: 0 }]` },
      routed: { taken: "2026-12-15T07:10:25.747Z", required: 28_272_399_112, available: 103_546_843_136,
        changed: [startup("--host-pool-mib", 9930, 8960), startup("--vram-weights-mib", 8105), startup("--vram-kv-mib", 821)],
        units: "{ vram: 3546, pool: 5690, ram: 1004, drive: 0, mapped: 0 }",
        bytes: "{ vram: 5626395648, pool: 9028254720, ram: 1593034752, drive: 0, mapped: 0 }",
        unknown: '["snapshot.cards[0].vram_free"]',
        budgets: `max_model_len: 65536, max_num_seqs: 1, ranks: [{ rank: 0, bdf: "0000:03:00.0", integrated: false,
          weights_pool_bytes: 8498708480, kv_budget_bytes: 860880896, arena_and_scratch_bytes: 1201946624,
          batch_and_tier_staging_bytes: 59568392, expert_prefetch_bytes: 0 }]` },
    };
    const capturedBusy = 2_674_688;
    const capturedFacts = (name, extra = "") => {
      const c = captured[name];
      return `({ minor: 0, snapshot_to: ${JSON.stringify(c.taken)},
        cards: { "pci-bus:3": { other_processes: ${capturedBusy} } }, required_available: ${c.required},
        available: ${c.available}, shortfall: 0, pins_lower_bound: true,
        verdict: { ok: true, code: "", stage: "from-the-plans" }, limiting: null, changed: [${c.changed.join(", ")}],
        ranks: [{ rank: 0, planned: true, units: ${c.units}, bytes: ${c.bytes} }],
        unknown: ${c.unknown}, fit_notice: null, ${extra} })`;
    };
    const capturedReply = (name, extra = "") => budget(`${captured[name].budgets}, plan_state: "ok", plan: ${capturedFacts(name, extra)}`);
    // A machine reading `at` ms after the capture, each figure read over its own span just before it.
    const capturedSample = (name, { at = 5_000, available = captured[name].required, growth = 0 } = {}) => {
      const base = Date.parse(captured[name].taken);
      const when = (offset) => `new Date(${base + offset}).toISOString()`;
      return `(body) => Response.json({ generation: body.generation, snapshot: { captured_utc: ${when(at)},
        available: ${available}, cards: { "pci-bus:3": { other_processes: ${capturedBusy + growth} } },
        samples: { machine: { from: ${when(at - 120)}, to: ${when(at - 113)} },
          other_processes: { from: ${when(at - 110)}, to: ${when(at - 30)} } } } })`;
    };
    const badgeClass = () => evalPage($("#estimate-state") + ".className");
    const showCapture = async (name, extra = "") => {
      await evalPage(`window.__plan.now = ${Date.parse(captured[name].taken) + 60_000}`);
      await queue(capturedSample(name));
      await estimate(capturedReply(name, extra), `captured ${name} plan`);
      await wait(async () => (await panel()).age.includes("memory checked"), `first reading of the ${name} plan`);
      return panel();
    };

    // Dense: fresh readings keep "Current" (the age and RAM thresholds are unchanged), but never in the fit style,
    // and the minimum note and the checkpoint unknown are shown.
    shown = await showCapture("dense");
    assert.equal(shown.state, "fresh");
    assert.doesNotMatch(await badgeClass(), /\bfits\b/, "freshness took the fit style");
    assert.equal(await badgeClass(), "fit-badge current");
    assert.deepEqual(shown.reasons, []);
    assert.equal(shown.live, pinTrue);
    assert.equal(shown.unknown, "Not reported for this plan: free GPU memory, pinned memory for checkpoints.");
    assert.deepEqual(shown.changes, [
      "Pinned RAM pool: 616 MiB planned (the engine set it at startup).",
      "GPU weights budget: 16.8 GiB planned (the engine set it at startup).",
      "GPU KV budget: 11.7 GiB planned (the engine set it at startup)."]);
    assert(!shown.changes.some((line) => /requested/.test(line)), "the dense pool's derived default was shown as a request");
    assert.equal(shown.load, loadBefore, "the captured dense plan changed Load");
    // One byte below the minimum need is stale and says "at least"; exactly the need is current again.
    shown = await refreshMemory(capturedSample("dense", { at: 30_000, available: captured.dense.required - 1 }));
    assert.equal(shown.state, "stale");
    assert.deepEqual(shown.reasons, ["This plan needs at least 14.7 GiB of available RAM. It is short by at least 1 byte."]);
    assert.equal(shown.live, `${staleLead} ${pinTrue}`);
    assert.equal(shown.load, loadBefore);
    shown = await refreshMemory(capturedSample("dense", { at: 31_000 }));
    assert.equal(shown.state, "fresh");
    assert.equal(shown.live, pinTrue);
    // Other programs' growth keeps its exact threshold beside the note.
    shown = await refreshMemory(capturedSample("dense", { at: 32_000, growth: 256 * MiB }));
    assert.deepEqual(shown.reasons, ["Other programs now use 256 MiB more GPU memory on PCI bus 3."]);
    shown = await refreshMemory(capturedSample("dense", { at: 33_000, growth: 256 * MiB - 1 }));
    assert.equal(shown.state, "fresh");
    // The age threshold is unchanged: one millisecond below 600 s is current, exactly 600 s is stale.
    for (const [offset, state] of [[599_999, "fresh"], [600_000, "stale"]]) {
      await evalPage(`window.__plan.now = ${Date.parse(captured.dense.taken) + offset}`);
      await repaint();
      shown = await panel();
      assert.equal(shown.state, state, `captured dense age ${offset} ms`);
      assert.equal(shown.live, state === "stale" ? `${staleLead} ${pinTrue}` : pinTrue, `captured dense age ${offset} ms`);
      assert.equal(shown.load, loadBefore);
    }

    // Routed: the profile's pool request beside the planned pool, the tiers as placed, the same minimum note.
    shown = await showCapture("routed");
    assert.equal(shown.state, "fresh");
    assert.equal(await badgeClass(), "fit-badge current");
    assert.equal(shown.live, pinTrue);
    assert.equal(shown.unknown, "Not reported for this plan: free GPU memory.");
    assert.deepEqual(shown.changes, [
      "Pinned RAM pool: 8.8 GiB requested, 9.7 GiB planned (the engine set it at startup).",
      "GPU weights budget: 7.9 GiB planned (the engine set it at startup).",
      "GPU KV budget: 821 MiB planned (the engine set it at startup)."]);
    assert.deepEqual(shown.tiers, ["GPU memory", "3,546 experts · 5.2 GiB", "Pinned RAM pool", "5,690 experts · 8.4 GiB",
      "RAM store", "1,004 experts · 1.5 GiB", "Drive", "0 experts · 0 bytes", "Mapped from the model file", "0 experts · 0 bytes"]);
    shown = await refreshMemory(capturedSample("routed", { at: 30_000, available: captured.routed.required - 1 }));
    assert.deepEqual(shown.reasons, ["This plan needs at least 26.3 GiB of available RAM. It is short by at least 1 byte."]);
    assert.equal(shown.load, loadBefore, "the captured routed plan changed Load");
    // A pool with no request (a derived default, or a zero) shows only what was planned, never "0 bytes requested".
    for (const requested of ["null", "0"]) {
      shown = await showCapture("routed", `changed: [${startup("--host-pool-mib", 9930, requested)}]`);
      assert.deepEqual(shown.changes, ["Pinned RAM pool: 9.7 GiB planned (the engine set it at startup)."], requested);
    }
    // Only an exact false keeps today's wording, with no note; anything else is unknown and still says "at least".
    shown = await showCapture("routed", "pins_lower_bound: false");
    assert.equal(shown.state, "fresh");
    assert.equal(shown.live, "");
    shown = await refreshMemory(capturedSample("routed", { at: 30_000, available: captured.routed.required - 1 }));
    assert.deepEqual(shown.reasons, ["Available RAM is 1 byte short of the 26.3 GiB this plan needs."]);
    assert.equal(shown.live, staleLead);
    for (const flag of ["null", "undefined", '"true"', "1"]) {
      shown = await showCapture("routed", `pins_lower_bound: ${flag}`);
      assert.equal(shown.state, "fresh", flag);
      assert.equal(shown.live, pinUnknown, flag);
      shown = await refreshMemory(capturedSample("routed", { at: 30_000, available: captured.routed.required - 1 }));
      assert.deepEqual(shown.reasons, ["This plan needs at least 26.3 GiB of available RAM. It is short by at least 1 byte."], flag);
      assert.equal(shown.load, loadBefore, flag);
    }

    // The captured routed plan with every stale reason, in the dark theme at phone and narrow widths.
    await evalPage(`window.__plan.now = ${Date.parse(captured.routed.taken) + 700_000}`);
    await queue(capturedSample("routed", { at: 600_000, available: captured.routed.required - 1, growth: 256 * MiB }));
    await estimate(capturedReply("routed"), "narrow captured routed plan");
    await wait(async () => (await panel()).reasons.length === 3, "every stale reason, captured routed plan");
    await evalPage($("#estimate-figures") + ".open = true");
    shown = await panel();
    assert.equal(shown.live, `${staleLead} ${pinTrue}`);
    // No path, user name or engine file name reaches what the panel lists.
    const listed = JSON.stringify([shown.changes, shown.reasons, shown.live, shown.unknown, shown.tiers, shown.age]);
    assert(!/[A-Za-z]:[\\/]|\\\\|Users|\.rad\b|\.yaml\b|qwen|m28/i.test(listed), "the panel listed a path or file name");
    for (const width of [390, 728]) {
      assert.deepEqual(await layoutAt(width), { page: true, panel: true, dark: true, readable: true },
        `captured routed plan at width ${width}`);
    }
    // A refusal whose need is a minimum: "at least" on the need and the shortfall, the available reading exact, the
    // same error, and Load unchanged. Unknown says "at least" too.
    for (const [flag, note] of [["true", pinTrue], ["null", pinUnknown]]) {
      shown = await estimate(refused("", `pins_lower_bound: ${flag}`), `refusal with pins_lower_bound ${flag}`);
      assert.equal(shown.error, true, flag);
      assert.equal(shown.status, "GPU memory estimate refused. Not enough available RAM for this plan.", flag);
      assert.equal(shown.figures, false, flag);
      assert.deepEqual(shown.refusal, ["Limited by available RAM. The engine stopped before placing experts.",
        "Needs available", "at least 24 GiB", "Available", "14 GiB", "Short by", "at least 10 GiB",
        "This is an estimate. Load is not blocked: it checks memory when it starts."], flag);
      assert(shown.live.endsWith(note), flag);
      assert.notEqual(shown.state, "fresh", flag);
      assert.equal(shown.load, loadBefore, flag);
      for (const width of [390, 728]) {
        await page.send("Emulation.setDeviceMetricsOverride", { width, height: 800, deviceScaleFactor: 1, mobile: false });
        await delay(150);
        assert(await evalPage("document.documentElement.scrollWidth <= innerWidth && " + $("#memory-estimate") +
          ".scrollWidth <= " + $("#memory-estimate") + ".clientWidth"), `minimum refusal at width ${width}`);
      }
    }
    // The existing refusal (an exact need) keeps its wording.
    shown = await estimate(refused(""), "exact refusal");
    assert.deepEqual(shown.refusal.slice(1, 7), ["Needs available", "24 GiB", "Available", "14 GiB", "Short by", "10 GiB"]);
    await page.send("Emulation.clearDeviceMetricsOverride");
    report.plan = await evalPage(`({ estimates: window.__plan.estimates.length, readings: window.__plan.snapshots.length,
      probes: window.__log.filter(({ address }) => address === "/api/model-memory-snapshot").length })`);
    await evalPage("Date.now = window.__plan.realNow; window.__canned = null; window.__plan.estimate = null");
    await edit("#buses", "");
  }

  if (steps.has("history")) {
    // 3. History: while the second chat's detail loads (and after it fails), nothing targets the first.
    await go("#chat", "chat");
    await evalPage($("#open-history") + ".click()");
    const row = (chat) => $(`#history-list [data-chat="${chat}"]`);
    await wait(() => evalPage(`Boolean(${row(firstChat)} && ${row(secondChat)})`), "saved chat rows");
    await evalPage(row(firstChat) + ".click()");
    await wait(() => evalPage("!" + $("#history-detail") + ".hidden && " + $("#saved-title") +
      ".textContent === 'Race chat 1'"), "first chat detail");
    assert.equal(await evalPage($("#rename-saved-chat") + ".disabled"), false);
    await evalPage($("#delete-chat") + ".click()");
    assert.equal(await evalPage($("#delete-chat") + ".textContent"), "Confirm delete");
    const detail = "^/api/goose/history/detail\\?id=" + secondChat;
    await hold(detail);
    await evalPage(row(secondChat) + ".click()");
    await wait(async () => await held(detail) === 1, "held second detail");
    const inert = async (label) => {
      const state = await evalPage(`({
        hidden: ${$("#history-detail")}.hidden, title: ${$("#saved-title")}.textContent,
        resume: ${$("#resume-chat")}.disabled, remove: ${$("#delete-chat")}.disabled,
        removeText: ${$("#delete-chat")}.textContent, rename: ${$("#rename-saved-chat")}.disabled,
        exported: ${$("#export-saved-chat")}.disabled, first: ${row(firstChat)}.getAttribute("aria-pressed"),
        second: ${row(secondChat)}.getAttribute("aria-pressed") })`);
      assert.deepEqual(state, { hidden: true, title: "", resume: true, remove: true, removeText: "Delete chat",
        rename: true, exported: true, first: "false", second: "true" }, label);
    };
    await inert("the first chat stayed actionable while the second loaded");
    // A click that lands now must not send the first chat's ID anywhere.
    const before = await evalPage("window.__log.length");
    await evalPage($("#resume-chat") + ".click();" + $("#delete-chat") + ".click();" +
      $("#export-saved-chat") + ".click();" + $("#rename-saved-chat") + ".click()");
    await delay(150);
    const sent = await evalPage(`window.__log.slice(${before}).filter(({ address, body }) =>
      (address + (body || "")).includes(${JSON.stringify(firstChat)})).map(({ address }) => address)`);
    assert.deepEqual(sent, [], "an action reached the previously shown chat");
    assert.equal(await evalPage($("#history-transfer") + ".open || " + $("#history-rename") + ".open"), false);
    await release(detail, true);
    await wait(() => evalPage($("#history-status") + ".classList.contains('error')"), "failed detail reported");
    await inert("the first chat became actionable again after the second failed to load");
    await evalPage(row(secondChat) + ".click()");
    await wait(() => evalPage($("#saved-title") + ".textContent === 'Race chat 2'"), "second chat detail");
    assert.equal(await evalPage($("#rename-saved-chat") + ".disabled"), false);
    await evalPage($("#close-history") + ".click()");
    await wait(() => evalPage("!" + $("#history") + ".open"), "History closed");
  }

  if (steps.has("sandbox")) {
    // 4. A reply streaming while Sandbox is hidden: state stays current, painting waits, polling slows.
    await evalPage(`(() => {
      let tick = 0;
      window.__chat = async (response) => {
        const real = response.status === 204 ? null : await response.json().catch(() => null);
        tick += 1;
        const chat = { ...(real || {}), revision: "race-" + tick, session: "race-session", state: "ready",
          busy: true, model: real?.model || "", generation: 0, error: "",
          messages: [{ id: "race-u", role: "user", text: "Stream please" },
                     { id: "race-g", role: "goose", text: "Streaming token " + tick, literal: true }] };
        window.__chatTick = tick;
        return new Response(JSON.stringify(chat), { headers: { "Content-Type": "application/json" } });
      };
    })()`);
    const streamed = `${$('#chat [data-sandbox-message="race-g"]')}?.closest("article")
      ?.querySelector(".message-text")?.textContent || ""`;
    await wait(async () => (await evalPage(streamed)).startsWith("Streaming token"), "streamed reply on Sandbox");
    // Enter should cancel the pending first-match search, even on a streaming transcript.
    await evalPage(`(() => {
      window.__canned = address => address.includes("/history/find?")
        ? Response.json({ selection: Number(new URL(address, location.href).searchParams.get("selection")), count: 3 })
        : undefined;
      [...document.querySelectorAll("#sandbox-history-actions button")].find(b => b.textContent === "Find in chat").click();
      const query = document.querySelector("#sandbox-find-query");
      query.value = "token";
      query.dispatchEvent(new Event("input"));
      query.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter" }));
    })()`);
    await wait(() => evalPage(`${$("#sandbox-find-status")}.textContent === "2 of 3 matches"`), "Find advances");
    await delay(300);
    assert.equal(await evalPage(`${$("#sandbox-find-status")}.textContent`), "2 of 3 matches");
    await evalPage("window.__canned = null");
    await go("#models", "models");
    await delay(300);
    const hidden = await evalPage(`({ text: ${streamed}, tick: window.__chatTick, stop: ${$("#cancel-chat")}?.hidden,
      log: window.__log.length })`);
    await delay(2_300);
    const later = await evalPage(`({ text: ${streamed}, tick: window.__chatTick, stop: ${$("#cancel-chat")}?.hidden,
      polls: window.__log.slice(${hidden.log}).filter(({ address }) => address.startsWith("/api/chat?")).length })`);
    assert(later.tick > hidden.tick, "hidden Sandbox stopped refreshing chat state");
    assert(later.polls <= 4, `hidden Sandbox polled ${later.polls} times in 2.3 s`);
    assert.equal(later.text, hidden.text, "hidden Sandbox repainted the transcript");
    assert.equal(later.stop, false, "Stop must stay current while Sandbox is hidden");
    await go("#chat", "chat");
    await wait(async () => (await evalPage(streamed)) === "Streaming token " + await evalPage("window.__chatTick") ||
      (await evalPage(streamed)) !== later.text, "transcript catches up on return");
    await evalPage("window.__chat = null");
  }

  if (steps.has("status")) {
    await go("#models", "models");
    await page.send("Emulation.setDeviceMetricsOverride", { width: 390, height: 800, deviceScaleFactor: 1, mobile: false });
    await evalPage(`window.__engine = { stage: 'ready', ready: true, can_stop: true, can_start: false,
      generation: 1, active: { title: 'Tiny', model: 'tiny', port: 8111, requested_buses: [], devices: [],
        limits: { requested: { max_model_len: 156000, max_num_seqs: 2 },
          max_model_len: 89900, max_num_seqs: 1, max_num_batched_tokens: 2048, prefill_staging_bytes: 0 } },
      client_api: { base_url: 'fixture', model: 'tiny' }, engine_version: 'test', log: 'fixture' }`);
    await wait(() => evalPage("!" + $("#client-api") + ".hidden"), "connected API");
    const liveLimits = "Serving less than requested · 89,900 context tokens per request (156,000 requested) · " +
      "1 concurrent slot (2 requested)";
    assert.equal(await evalPage($("#running-budget") + ".textContent"), "Batch budget of 2,048 tokens per step · No prefill staging ring");
    assert.equal(await evalPage($("#running-limits") + ".textContent"), liveLimits);
    assert.equal(await evalPage($("#chat-limits") + ".textContent"), "Tiny · " + liveLimits);
    assert(await evalPage($("#running-limits") + ".classList.contains('reduced-limits')"));
    await evalPage(`${$("#context")}.value = "230000"; ${$("#parallel")}.value = "8";
      ${$("#context")}.dispatchEvent(new Event("input", { bubbles: true }))`);
    assert(await evalPage("document.documentElement.scrollWidth <= innerWidth"));
    await evalPage(`window.__changes = 0; new MutationObserver(() => window.__changes++)
      .observe(${$("#connection")}, { childList: true })`);
    await delay(2300);
    assert.equal(await evalPage("window.__changes"), 0);
    assert.equal(await evalPage($("#running-limits") + ".textContent"), liveLimits, "next load edits changed this load");
    await evalPage("window.__engine.stage = 'loading'; window.__engine.ready = false");
    await wait(() => evalPage($("#running-limits") + ".hidden && " + $("#chat-limits") + ".hidden"), "stale limits cleared");
    await evalPage(`Object.assign(window.__engine, { stage: "ready", ready: true });
      window.__engine.active.limits = { max_model_len: 125000, max_num_seqs: 2, max_in_flight: 1,
        max_num_batched_tokens: "2048" }`);
    await wait(() => evalPage("!" + $("#running-limits") + ".hidden"), "new limits");
    assert.equal(await evalPage($("#running-limits") + ".textContent"),
      "Serving · 125,000 context tokens per request · 2 concurrent slots · Live cap of 1 request at a time");
    assert(await evalPage($("#chat-limits") + ".hidden"));
    await hold("^/api/status$");
    await wait(() => held("^/api/status$"), "old poll");
    await evalPage($("#stop") + ".click()");
    await wait(() => evalPage("window.__log.some(entry => entry.address === '/api/stop')"), "stop");
    await release("^/api/status$");
    await wait(() => evalPage("!" + $("#stop") + ".disabled"), "stop settled");
    assert.equal(await evalPage("window.__log.filter(entry => ['/api/status','/api/stop'].includes(entry.address)).at(-1).address"), "/api/status");
    await evalPage("window.__engine.download = { can_cancel: true }");
    await wait(() => evalPage("!" + $("#cancel-download") + ".disabled"), "progress");
    await hold("^/api/status$");
    await wait(() => held("^/api/status$"), "next poll");
    await release("^/api/status$", true);
    await wait(() => evalPage($("#connection") + ".textContent === 'Desktop offline'"), "offline");
    for (const selector of ["#client-api", "#connected-version", "#log-section", "#download-progress", "#running-limits", "#chat-limits"]) {
      assert(await evalPage($(selector) + ".hidden"), selector);
    }
    await evalPage("window.__engine = { stage: 'failed', message: 'The server exited. See the server log.' }");
    await wait(() => evalPage($("#connection") + ".textContent === 'Load failed'"), "failure state");
    assert.match(await evalPage($("#chat-engine-status") + ".textContent"), /The server exited/);
    await evalPage("window.__engine = null");
    await page.send("Emulation.clearDeviceMetricsOverride");
  }

  if (steps.has("polling")) {
    // Updates: navigating between unrelated views must not re-fetch /api/update, while #updates still does.
    await wait(() => evalPage("Boolean(" + $("#app-version") + ".textContent.trim())"), "initial update read");
    const navStart = await evalPage("window.__log.length");
    await go("#models", "models");
    await go("#recipes", "recipes");
    await go("#chat", "chat");
    await delay(150);
    assert.equal(await evalPage(`window.__log.slice(${navStart}).filter(e => e.address === "/api/update").length`), 0,
      "unrelated navigation triggered /api/update");
    await go("#updates", "updates");
    await wait(() => evalPage(`window.__log.slice(${navStart}).some(e => e.address === "/api/update")`),
      "#updates refreshes /api/update");

    // Closing and reopening provider access must invalidate the first request.
    await evalPage(`(() => {
      window.__canned = address => {
        if (address === "/api/goose/schedules") {
          return Response.json({ runtime: { available: true }, timezone: "UTC", jobs: [] });
        }
        if (address === "/api/goose/schedules/provider-access") {
          const reply = name => Response.json({ providers: [{ name }] });
          if (window.__oldAccess) return reply("Current provider");
          return new Promise(resolve => { window.__oldAccess = () => resolve(reply("Previous provider")); });
        }
      };
    })()`);
    await go("#recipes", "recipes");
    const access = '[data-recipes-mount="schedules"] > .panel-head .secondary';
    const dialog = 'dialog[aria-label="Scheduled provider access"]';
    await wait(() => evalPage(`!${$(access)}.disabled`), "provider access enabled");
    await evalPage($(access) + ".click()");
    await wait(() => evalPage("Boolean(window.__oldAccess)"), "first provider request");
    await evalPage($(dialog) + ".close()");
    await wait(() => evalPage("document.activeElement === " + $(access)), "provider dialog closed");
    await evalPage($(access) + ".click()");
    const providerName = $(dialog) + ".querySelector('strong')?.textContent";
    await wait(async () => await evalPage(providerName) === "Current provider", "new provider list");
    await evalPage("window.__oldAccess()");
    await delay(100);
    assert.equal(await evalPage(providerName), "Current provider");
    await evalPage($(dialog) + ".close(); delete window.__oldAccess; window.__canned = null");

    // Benchmarks: switching A -> B -> A while A's first result is still pending must not duplicate #bench-results.
    const runA = "a".repeat(32);
    const runB = "b".repeat(32);
    await evalPage(`(() => {
      const base = { profile: "tiny", phases: ["decode"], quick: true, buses: "3", created: 1700000000,
        phase: "done", has_result: true, can_cancel: false };
      window.__benchDeferred = [];
      window.__canned = (address) => {
        if (address === "/api/benchmarks") {
          return Response.json({ scheduled: false, observe: false, runs: [
            { ...base, id: ${JSON.stringify(runA)} },
            { ...base, id: ${JSON.stringify(runB)} },
          ] });
        }
        if (address === "/api/benchmarks/result?id=" + ${JSON.stringify(runA)}) {
          return new Promise((resolve) => window.__benchDeferred.push(() => resolve(
            Response.json({ betterbench_version: "26.12.2.2", combined: { decode: 42, ttft_p50: 11 },
              decode: [{ category: "prose", batched: true, tok_per_update: 3, update_p50: 12, update_p99: 777, tail_ok: false },
                       { category: "code", batched: true, tok_per_update: 2, update_p50: 10, update_p99: 31, tail_ok: true }],
              prefill: [], concurrency: [] })
          )));
        }
        if (address === "/api/benchmarks/result?id=" + ${JSON.stringify(runB)}) {
          return Response.json({ combined: { decode: 11, ttft_p50: 22 }, decode: [], prefill: [], concurrency: [] });
        }
        return undefined;
      };
    })()`);
    await go("#benchmarks", "benchmarks");
    await wait(() => evalPage("window.__benchDeferred.length === 1"), "first run A result in flight");
    await evalPage(`document.querySelector('#bench-runs [data-run="${runB}"]').click()`);
    await wait(() => evalPage(`${$("#bench-results")}.textContent.includes("Combined decode: 11 tok/s")`),
      "run B result shown");
    assert.equal(await evalPage(`${$("#bench-results")}.querySelectorAll("table").length`), 0);
    await evalPage(`document.querySelector('#bench-runs [data-run="${runA}"]').click()`);
    await wait(() => evalPage("window.__benchDeferred.length === 2"), "second run A result in flight");
    await evalPage("for (const finish of window.__benchDeferred) finish()");
    await wait(() => evalPage(`${$("#bench-results")}.textContent.includes("Combined decode: 42 tok/s")`),
      "run A result shown");
    assert.ok(await evalPage(`${$("#bench-results")}.textContent.includes("BetterBench 26.12.2.2")`));
    assert.deepEqual(await evalPage(`Array.from(${$("#bench-results")}.querySelectorAll(".scroll-table:last-child tbody tr"),
      row => Array.from(row.cells, cell => cell.textContent))`), [["prose", "3", "12", "—"], ["code", "2", "10", "31"]]);
    await delay(100);
    assert.equal(await evalPage(`${$("#bench-results")}.textContent.split("Combined decode: 42 tok/s").length - 1`), 1,
      "run A result rendered twice after A -> B -> A switch");
    // Minimize and restore with a poll scheduled. Don't issue a hidden poll
    // or wait a full interval before refreshing the restored window.
    const hiddenAt = await evalPage(`(() => {
      Object.defineProperty(document, "hidden", { configurable: true, value: true });
      document.dispatchEvent(new Event("visibilitychange"));
      return window.__log.length;
    })()`);
    const polls = `window.__log.slice(${hiddenAt}).filter(e => e.address === "/api/benchmarks").length`;
    await delay(3700);
    assert.equal(await evalPage(polls), 0);
    await evalPage('delete document.hidden; document.dispatchEvent(new Event("visibilitychange"))');
    await wait(() => evalPage(polls), "benchmark refresh on restore", 1500);
    await evalPage("window.__canned = null; delete window.__benchDeferred");
    await go("#chat", "chat");
  }

  if (steps.has("catalog")) {
    // 6. First start on a new PC: the first catalog request is held, then fails (live defect: one request at page
    //    load, its error written inside the hidden launch form, nothing asked again). The page shows the wait and
    //    the error where the list goes, keeps asking, and shows the list when one arrives, with no user action.
    // Chromium runs scripts added for new documents only while the Page domain is enabled.
    await page.send("Page.enable");
    const { identifier } = await page.send("Page.addScriptToEvaluateOnNewDocument",
      { source: hooks + ';window.__hold("^/api/catalog$");' });
    await page.send("Page.reload", {});
    await wait(() => evalPage("window.__waiting?.('^/api/catalog$') === 1"), "held first catalog request")
      .catch(async (error) => {
        const seen = await evalPage("JSON.stringify({ hooked: typeof window.__waiting, log: window.__log?.map((e) => e.address) })")
          .catch((failure) => failure.message);
        throw new Error(error.message + ": " + seen);
      });
    await page.send("Page.removeScriptToEvaluateOnNewDocument", { identifier });
    await go("#models", "models");
    const notice = () => evalPage(`(() => { const node = ${$("#catalog-status")};
      return { text: node.textContent, error: node.classList.contains("error"),
               shown: !node.hidden && node.getClientRects().length > 0 }; })()`);
    assert.deepEqual(await notice(), { text: "Loading the model list…", error: false, shown: true });
    assert.equal(await evalPage($("#native-file") + ".hidden"), true, "Open .rad… before a catalog");
    assert.equal(await evalPage($("#model-list") + ".textContent"), "", "no empty-list hint while loading");
    await evalPage($('[data-filter="local"]') + ".click()");
    assert.equal(await evalPage($("#model-list") + ".textContent"), "", "My models claims no files while loading");
    assert.equal((await notice()).shown, true);
    const asked = () => evalPage("window.__log.filter((entry) => entry.address === '/api/catalog').length");
    assert.equal(await asked(), 1);
    // The request fails; the next one waits to be asked, then is held too.
    await release("^/api/catalog$", true);
    await hold("^/api/catalog$");
    await wait(async () => (await notice()).error, "catalog error shown");
    assert.deepEqual(await notice(), {
      text: "The model list did not load: Failed to fetch. Brilliance keeps trying.", error: true, shown: true });
    assert.equal(await evalPage($("#native-file") + ".hidden"), true);
    await wait(async () => await held("^/api/catalog$") === 1, "catalog asked again", 6_000);
    assert.equal(await asked(), 2, "one catalog request at a time");
    assert.equal((await notice()).shown, true);
    await release("^/api/catalog$");
    // The list fills in: rows, or the catalog's own "nothing here" hint (on My models, if the page switches there).
    await wait(async () => !(await notice()).shown && await evalPage($("#model-list") + ".children.length > 0"),
      "model list shown");
    assert.equal(await notice().then((value) => value.text), "");
    const native = await evalPage(`fetch("/api/catalog", { headers: { "X-Brilliance-Dashboard": "1" } })
      .then((reply) => reply.json()).then((data) => Boolean(data.native_profile))`);
    assert.equal(await evalPage($("#native-file") + ".hidden"), !native, "Open .rad… follows the catalog");
    // The machine reading finishes after the catalog: the page asks once for the new memory figures.
    const before = await asked();
    await evalPage('window.__engine = { memory_reading: "read" }');
    await wait(async () => await asked() > before, "catalog asked for the memory figures", 6_000);
    await delay(4_500);
    assert.equal(await asked(), before + 1, "one catalog request per change in the machine reading");
    await evalPage("delete window.__engine");
    report.catalog = { native, requests: await asked() };
    await go("#chat", "chat");
  }

  if (steps.has("view")) {
    // 5. A navigation burst writes the view once, after it settles. Runs last: it sets the saved view.
    await delay(600);
    const start = await evalPage("window.__log.length");
    await evalPage(`(async () => {
      for (const hash of ["#models", "#recipes", "#chat", "#models", "#chat", "#recipes", "#models", "#recipes"]) {
        location.hash = hash;
        await new Promise((resolve) => setTimeout(resolve, 25));
      }
    })()`);
    await delay(1_000);
    const writes = await evalPage(`window.__log.slice(${start})
      .filter(({ address, method }) => address === "/api/preferences/view" && method === "POST")
      .map(({ body }) => { const { view, sequence, client } = JSON.parse(body);
        return { view, sequence, client: typeof client === "string" && client.length > 0 }; })`);
    for (const write of writes) {
      assert.equal(write.client, true);
      delete write.client;
    }
    report.view_writes = writes.map(({ view, sequence }) => ({ view, sequence }));
  }
  console.log(JSON.stringify(report));
} finally {
  page?.close();
  if (control) await Promise.race([control.send("Browser.close").catch(() => {}), exited]);
  control?.close();
  if (control) await exited;
}
