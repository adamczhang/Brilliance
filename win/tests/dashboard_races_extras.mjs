// Standalone DASHBOARD_RACE_STEPS=extras. Only the loopback static server is reachable by the fixture.
import assert from "node:assert/strict";

// Installed in the page before any dashboard module runs. No API request falls through to fetch.
function installFixture({ held, finished, folder, file, monitor, files }) {
  const activeEngine = { connected: true, root: folder, exe: folder + "/bin/radiance.exe",
    selection: null, installation: folder, source: "packaged", reason: "", detail: "" };
  const f = window.__extras = { posts: [], exports: [], blocked: [], copies: [], reads: [], ready: false,
    engine: activeEngine };
  const run = { profile: "tiny", phases: ["decode"], quick: true, buses: "3", created: 1700000000 };
  const runs = [{ ...run, id: finished, phase: "done", has_result: true, can_cancel: false }];
  const catalog = { roots: [folder], drives: [], profiles: [{ profile: "tiny", title: "Tiny", recommended: true,
    source: "Built-in", downloads: [], entries: [{ id: "tiny", configured: file, detected: file, defaults: { tp: 1 } }] }] };

  // Capture the actual blob referenced by the detached download link. Never activate an anchor.
  const blobs = new Map();
  const create = URL.createObjectURL.bind(URL);
  URL.createObjectURL = (blob) => {
    const url = create(blob);
    blobs.set(url, blob);
    return url;
  };
  HTMLAnchorElement.prototype.click = async function () {
    const blob = blobs.get(this.href);
    if (!blob || !this.download) return f.blocked.push("unexpected anchor");
    f.exports.push({ name: this.download, text: await blob.text() });
  };
  window.open = () => { f.blocked.push("window.open"); return null; };
  document.addEventListener("click", event => {
    if (event.target.closest("a")) {
      event.preventDefault();
      f.blocked.push("anchor navigation");
    }
  }, true);
  Object.defineProperty(navigator, "clipboard", { value: {
    async writeText(value) { f.copies.push(value === "fixture-copy-marker"); },
  } });
  document.execCommand = () => { f.blocked.push("execCommand"); return false; };

  const json = Response.json.bind(Response);
  const accepted = () => json({ ok: true }, { status: 202 });
  window.fetch = async (input, init = {}) => {
    const path = typeof input === "string" ? input : input.url;
    const method = init.method || "GET";
    if (method === "GET") {
      if (path === "/api/chat") return json({ messages: [], running: false, error: "" });
      if (path === "/api/verified-models") return json({ schema: 1, models: [] });
      if (path === "/api/preferences") return json({ preferences: { theme: "dark", welcome_hidden: true },
        desktop: true, install_path: folder, agent_instructions: "", models: {}, workspaces: {} });
      if (path === "/api/model-scan") return json({ phase: "idle", folders: 0, found: 0 });
      if (path.startsWith("/api/model-file?")) return json({ plugins: { selected: "", required: false, choices: [] } });
      if (path === "/api/catalog") return json(catalog);
      if (path === "/api/engine/selection") return json({ engine: f.engine });
      if (path === "/api/status") return json({
        stage: f.ready ? "ready" : "idle", generation: f.ready ? 17 : 16, ready: f.ready,
        can_stop: f.ready, can_start: !f.ready, models: [], message: "", log: "",
        desktop: true, engine: f.engine, adapters: [{ bus: 3, name: "Fixture", bytes: 32 * 1024 ** 3 }],
        active: f.ready ? { title: "Tiny", profile: "tiny", monitor, monitor_key: "temporary",
          devices: [], requested_buses: [], port: 8111 } : null,
      });
      if (path === "/api/benchmarks") return json({ scheduled: true, observe: false, runs });
      if (path === "/api/benchmarks/result?id=" + finished) {
        f.reads.push(path);
        return json({ combined: { decode: 42, ttft_p50: 11 }, decode: [], prefill: [], concurrency: [] });
      }
      for (const [name, text] of Object.entries(files)) {
        if (path === "/api/benchmarks/file?id=" + finished + "&name=" + name) {
          f.reads.push(path);
          return new Response(text, { headers: { "Content-Type": name.endsWith(".html") ? "text/html" : "application/json" } });
        }
      }
    } else if (method === "POST") {
      if (path === "/api/preferences/view") return json({ ok: true });
      const body = JSON.parse(init.body);
      f.posts.push([path, body]);
      switch (path) {
        case "/api/benchmarks/start": {
          const job = "1216-010203-abcd-dashboard-betterbench";
          runs.unshift({ ...run, id: held, phase: "held", job, has_result: false, can_cancel: true });
          return json({ id: held, job, phase: "held" }, { status: 202 });
        }
        case "/api/benchmarks/cancel":
          Object.assign(runs[0], { phase: "cancelled", can_cancel: false });
          return accepted();
        case "/api/live-monitor":
          return json(body.action === "copy-key" ? { key: "fixture-copy-marker" } : { ok: true });
        case "/api/engine/selection":
          // A selection takes effect only after reopening Brilliance Desktop, so the active engine stays.
          return json({ ok: true, engine: activeEngine }, { status: 202 });
      }
    }
    f.blocked.push(method + " " + new URL(path, location.href).pathname);
    throw new Error("Request outside the extras fixture");
  };
}

export async function runExtras({ control, page, url, wait, evalPage, go }) {
  const held = "a".repeat(32), finished = "b".repeat(32);
  const folder = "C:/fixture", file = folder + "/chosen.rad", monitor = url + "fixture-monitor";
  const files = { "results.html": "<p>Fixture report 42</p>", "results.json": '{"decode":42}' };
  const args = { held, finished, folder, file, monitor, files };
  await control.send("Browser.setDownloadBehavior", { behavior: "deny" });
  await page.send("Page.enable");
  await page.send("Page.addScriptToEvaluateOnNewDocument", {
    source: "(" + installFixture.toString() + ")(" + JSON.stringify(args) + ")",
  });
  const navigation = await page.send("Page.navigate", { url: url + "#benchmarks" });
  assert.equal(navigation.errorText, undefined);
  await wait(() => evalPage("document.readyState === 'complete' && !!window.__extras").catch(() => false),
    "static dashboard with extras mocks");

  const inPage = (fn, ...values) => evalPage("(" + fn.toString() + ")(..." + JSON.stringify(values) + ")");
  const until = (fn, label) => wait(() => inPage(fn), label);
  const clicks = [];
  async function click(selector, name) {
    const point = await wait(() => inPage(sel => {
      const el = document.querySelector(sel);
      if (!el || el.matches(":disabled") || el.closest('[inert], [aria-disabled="true"], [hidden]')) return false;
      el.scrollIntoView({ block: "center", inline: "nearest", behavior: "instant" });
      const r = el.getBoundingClientRect();
      const x = r.left + r.width / 2, y = r.top + r.height / 2;
      if (!r.width || !r.height || !el.contains(document.elementFromPoint(x, y))) return false;
      for (let node = el; node; node = node.parentElement) {
        const css = getComputedStyle(node);
        if (css.visibility !== "visible" || Number(css.opacity) === 0) return false;
      }
      window.__extras.hit = false;
      el.addEventListener("click", event => {
        window.__extras.hit = event.isTrusted && !el.matches(":disabled");
      }, { capture: true, once: true });
      return { x, y };
    }, selector), "visible, enabled and unobscured " + selector);
    for (const type of ["mousePressed", "mouseReleased"]) {
      await page.send("Input.dispatchMouseEvent", { type, ...point, button: "left", clickCount: 1 });
    }
    assert.equal(await evalPage("window.__extras.hit"), true, "trusted click on " + selector);
    if (name) clicks.push(name);
  }
  const button = id => click("#" + id, id);
  const setValue = (id, value) => inPage((id, value) => {
    const el = document.getElementById(id);
    el.value = value;
    el.dispatchEvent(new Event("change", { bubbles: true }));
  }, id, value);
  const expected = [];
  async function post(path, body) {
    expected.push(["/api/" + path, body]);
    assert.deepEqual(await evalPage("window.__extras.posts"), expected, path);
  }

  // The waiting job must be distinct from the already-completed run used for export.
  await until(() => document.querySelector("#bench-profile").textContent.includes("tiny") &&
    document.querySelector("#bench-results").textContent.includes("Combined decode: 42 tok/s"), "completed run");
  assert.equal(await evalPage("document.querySelector('#bench-model').title"), file);
  assert.equal(await evalPage("document.querySelector('#bench-options').open"), false);
  await setValue("bench-buses", "3");
  await button("bench-launch");
  await until(() => document.querySelector("#bench-run-state").textContent === "Waiting for manager approval" &&
    document.querySelector("#bench-launch").disabled && document.querySelector("#bench-save-report").hidden,
    "waiting scheduler job");
  await post("benchmarks/start", { profile: "tiny", model_path: file, buses: "3", context: null,
    parallel: null, drafting: "default", quick: true, phases: ["decode"], ram: null, estimate: 5 });
  await button("bench-cancel");
  await until(() => document.querySelector("#bench-run-state").textContent === "Cancelled" &&
    document.querySelector("#bench-cancel").hidden && !document.querySelector("#bench-launch").disabled,
    "cancelled job releases launch");
  await post("benchmarks/cancel", { id: held });
  await click('#bench-runs [data-run="' + finished + '"]');
  await until(() => document.querySelector("#bench-results").textContent.includes("Combined decode: 42 tok/s"),
    "completed job reselected");
  await button("bench-save-report");
  await until(() => window.__extras.exports.length === 1, "captured HTML");
  await button("bench-save-data");
  await until(() => window.__extras.exports.length === 2, "captured JSON");
  assert.deepEqual(await evalPage("window.__extras.exports"), Object.entries(files).map(([name, text]) => ({ name, text })));
  assert.deepEqual(await evalPage("window.__extras.reads"), [
    "/api/benchmarks/result?id=" + finished,
    "/api/benchmarks/result?id=" + finished, "/api/benchmarks/file?id=" + finished + "&name=results.html",
    "/api/benchmarks/file?id=" + finished + "&name=results.json",
  ]);

  // Let the normal status poll expose Fleet. The fake clipboard stores only a match flag.
  await evalPage("window.__extras.ready = true");
  await go("#models", "models");
  await evalPage("location.hash = '#running-model'");
  await until(() => document.querySelector("#running-model").open, "server details");
  await until(() => !document.querySelector("#open-monitor").hidden, "temporary monitor available");
  assert.equal(await evalPage("document.querySelector('#monitor-access').open"), false);
  await click("#monitor-access > summary");
  await button("open-monitor");
  await post("live-monitor", { action: "open", generation: 17 });
  assert.equal(await evalPage("document.querySelector('#monitor-access').open"), true);
  assert.equal(await evalPage("document.querySelector('#monitor-address').textContent"), monitor);
  await button("copy-monitor-key");
  await until(() => !document.querySelector("#running-message").hidden &&
    document.querySelector("#running-message").textContent.includes("API key copied"), "copy acknowledgement");
  await post("live-monitor", { action: "copy-key", generation: 17 });
  assert.deepEqual(await evalPage("window.__extras.copies"), [true]);

  // Settings shows the active engine path, and Select/Clear post only the chosen root string.
  const selected = "C:/fixture-engine";
  const saved = "Selection saved. Reopen Brilliance Desktop for this change to take effect.";
  const active = "Bundled engine: " + folder;
  await click("#running-model form[method=dialog] button");
  await button("open-settings", "open-settings");
  await wait(() => inPage(expected => document.querySelector("#settings").open &&
    document.querySelector("#engine-current").textContent === expected, active), "engine path in Settings");
  assert.equal(await evalPage("document.body.dataset.engineConnected"), "true");
  assert.equal(await evalPage("document.querySelector('#engine-disconnected').hidden"), true);
  await setValue("engine-root-input", selected);
  await button("engine-select", "engine-select");
  await wait(() => inPage(expected => document.querySelector("#engine-feedback").textContent === expected, saved),
    "engine selection saved");
  await post("engine/selection", { root: selected });
  assert.equal(await evalPage("document.querySelector('#engine-current').textContent"), active);
  await button("engine-clear", "engine-clear");
  await post("engine/selection", { root: "" });
  assert.equal(await evalPage("document.querySelector('#engine-current').textContent"), active);
  await click("#settings form[method='dialog'] button");
  await until(() => !document.querySelector("#settings").open, "Settings closed");

  // An idle companion can advertise can_start even while its engine is disconnected.
  // Exercise real status refreshes, followed by independent form and BetterBench renders.
  const refreshEngine = connected => inPage(async connected => {
    const f = window.__extras;
    f.ready = false;
    f.engine = { ...f.engine, connected, detail: connected ? "" : "No local Brilliance engine is connected." };
    await new Promise(resolve => {
      document.addEventListener("brilliance:status", () => resolve(), { once: true });
      document.dispatchEvent(new Event("visibilitychange"));
    });
  }, connected);
  const guarded = () => inPage(() => ["start", "review-download", "confirm-download", "estimate-memory",
    "recover-previous", "bench-launch"].every(id => document.getElementById(id)?.disabled));
  await refreshEngine(false);
  await wait(() => inPage(expected => !document.querySelector("#engine-disconnected").hidden &&
    document.querySelector("#engine-disconnected-detail").textContent === expected,
    "No local Brilliance engine is connected."), "disconnected engine banner");
  assert.equal(await evalPage("document.body.dataset.engineConnected"), "false");
  await setValue("buses", "3");
  assert(await guarded(), "editing a valid selection cannot enable disconnected controls");
  await button("engine-open-settings", "engine-open-settings");
  await until(() => document.querySelector("#settings").open && document.querySelector("#engine-current").textContent &&
    document.querySelector("#start").disabled, "banner opens Settings with Load disabled");
  await refreshEngine(false);
  await setValue("context", "2048");
  assert(await guarded(), "status and form refresh keep the connection guard");
  await click("#settings form[method='dialog'] button");
  await go("#benchmarks", "benchmarks");
  await setValue("bench-buses", "3");
  assert(await guarded(), "BetterBench respects the disconnect");
  await refreshEngine(true);
  await until(() => document.querySelector("#engine-disconnected").hidden && !document.querySelector("#start").disabled &&
    !document.querySelector("#estimate-memory").disabled && !document.querySelector("#bench-launch").disabled &&
    document.querySelector("#confirm-download").disabled, "reconnect restores only eligible actions");
  assert.deepEqual(await evalPage("window.__extras.posts"), expected, "no extra actions dispatched");

  assert.equal(await evalPage("Boolean(document.querySelector('a[href=\"#updates\"], #updates, #app-version, .update-icon'))"), false,
    "embedded updater UI is absent");
  assert.deepEqual(await evalPage("window.__extras.blocked"), []);
  return clicks;
}
