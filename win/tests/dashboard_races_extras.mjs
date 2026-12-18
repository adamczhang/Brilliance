// Standalone DASHBOARD_RACE_STEPS=extras. Only the loopback static server is reachable by the fixture.
import assert from "node:assert/strict";

// Installed in the page before any dashboard module runs. No API request falls through to fetch.
function installFixture({ held, finished, folder, file, monitor, files }) {
  const f = window.__extras = { posts: [], exports: [], blocked: [], copies: [], reads: [], ready: false };
  const offer = { kind: "versioned", automatic: false, channel: "stable", outcome: "current" };
  const update = { app: { kind: "package", version: "1.0.0" }, desktop: true, phase: "idle", offer };
  const run = { profile: "tiny", phases: ["decode"], quick: true, buses: "3", created: 1700000000 };
  const runs = [{ ...run, id: finished, phase: "done", has_result: true, can_cancel: false }];
  const catalog = { roots: [folder], drives: [], profiles: [{ profile: "tiny", title: "Tiny", recommended: true,
    source: "Fixture", downloads: [], entries: [{ id: "tiny", configured: file, defaults: { tp: 1 } }] }] };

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
      if (path.startsWith("/api/chat?")) return new Response(null, { status: 204 });
      if (path === "/api/goose/defaults") return json({ local: true, model: "" });
      if (path === "/api/goose/history?recent=1") return json({ sessions: [] });
      if (path === "/api/preferences") return json({ preferences: { theme: "dark", welcome_hidden: true },
        desktop: true, install_path: folder, agent_instructions: "", models: {}, workspaces: {} });
      if (path === "/api/model-scan") return json({ phase: "idle", folders: 0, found: 0 });
      if (path.startsWith("/api/model-file?")) return json({ plugins: { selected: "", required: false, choices: [] } });
      if (path === "/api/catalog") return json(catalog);
      if (path === "/api/status") return json({
        stage: f.ready ? "ready" : "idle", generation: f.ready ? 17 : 16, ready: f.ready,
        can_stop: f.ready, can_start: !f.ready, models: [], adapters: [], message: "", log: "",
        active: f.ready ? { title: "Tiny", profile: "tiny", monitor, monitor_key: "temporary",
          devices: [], requested_buses: [], port: 8111 } : null,
      });
      if (path === "/api/update") return json({ ...update, owned: f.ready });
      if (path === "/api/benchmarks") return json({ scheduled: true, observe: false, runs });
      if (path === "/api/browse?folder=" + encodeURIComponent(folder)) {
        f.reads.push(path);
        return json({ folder, parent: folder, entries: [{ name: "chosen.rad", path: file, bytes: 1024 }] });
      }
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
        case "/api/update/preferences":
          Object.assign(offer, { channel: body.channel, automatic: body.automatic });
          update.notify = body.notify;
          return json({ ...update, owned: f.ready });
        case "/api/update/check":
          offer.outcome = "available";
          offer.candidate = { version: "1.1.0", asset: "fixture.zip", size: 2097152, confirmation: "offer-17" };
          return accepted();
        case "/api/update/install":
          f.ready = false;
          update.phase = "installed";
          update.installed = { version: offer.candidate.version };
          return accepted();
        case "/api/update/reopen":
          // Keep the action in flight until the test observes its disabled state.
          await new Promise(resolve => { f.finishReopen = resolve; });
          return accepted();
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
  await until(() => document.querySelector("#bench-profile option[value=tiny]") !== null &&
    document.querySelector("#bench-results").textContent.includes("Combined decode: 42 tok/s"), "completed run");
  await setValue("bench-profile", "tiny");
  await setValue("bench-buses", "3");
  await button("bench-browse");
  await until(() => document.querySelector("#picker").open &&
    document.querySelector("#folder-list").textContent.includes("chosen.rad"), "model picker");
  await click("#folder-list button");
  await until(() => !document.querySelector("#picker").open, "picker closed");
  assert.equal(await evalPage("document.querySelector('#bench-model').value"), file);
  await button("bench-launch");
  await until(() => document.querySelector("#bench-run-state").textContent === "Waiting for manager approval" &&
    document.querySelector("#bench-launch").disabled && document.querySelector("#bench-save-report").hidden,
    "waiting scheduler job");
  await post("benchmarks/start", { profile: "tiny", model_path: file, buses: "3", context: null,
    parallel: null, quick: true, phases: ["decode"], ram: null, estimate: 5 });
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
    "/api/benchmarks/result?id=" + finished, "/api/browse?folder=" + encodeURIComponent(folder),
    "/api/benchmarks/result?id=" + finished, "/api/benchmarks/file?id=" + finished + "&name=results.html",
    "/api/benchmarks/file?id=" + finished + "&name=results.json",
  ]);

  // Let the normal status poll expose Fleet. The fake clipboard stores only a match flag.
  await evalPage("window.__extras.ready = true");
  await go("#running-model", "models");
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

  await go("#updates", "updates");
  await click("#update-settings > summary");
  await setValue("update-channel", "prerelease");
  assert.equal(await evalPage("document.querySelector('#update-notify').disabled"), true);
  await click("#update-automatic");
  await click("#update-notify");
  const save = '#update-settings-form button[type="submit"]';
  assert.equal(await inPage(sel => document.querySelector(sel).textContent.trim(), save), "Save update settings");
  await click(save, "Save update settings");
  await until(() => document.querySelector("#update-preference").textContent ===
    "Prerelease channel · Automatic checks on" && !document.querySelector("#update-settings-form").dataset.changed,
    "settings saved and rendered");
  await post("update/preferences", { channel: "prerelease", automatic: true, notify: true });
  assert.equal(await evalPage("document.querySelector('#update-notify').checked"), true);
  assert.equal(await evalPage("document.querySelector('#install-update').hidden"), true);
  await button("check-update");
  await until(() => document.querySelector("#update-status").textContent === "Brilliance 1.1.0 is available." &&
    !document.querySelector("#update-attention").hidden, "fresh package offer");
  await post("update/check", {});
  for (const choice of ["cancel-update", "confirm-update"]) {
    await button("install-update");
    await until(() => document.querySelector("#update-confirm").open, "confirmation dialog");
    assert.equal(await evalPage("document.querySelector('#update-confirm-details').textContent"),
      "Install Brilliance 1.1.0 from fixture.zip? Brilliance will stop the running model before installing.");
    assert.deepEqual(await evalPage("window.__extras.posts"), expected, "no install before confirmation");
    await button(choice);
    await until(() => !document.querySelector("#update-confirm").open, "confirmation dismissed");
    if (choice === "cancel-update") {
      await until(() => document.activeElement.id === "install-update", "focus restored after cancellation");
      assert.deepEqual(await evalPage("window.__extras.posts"), expected, "cancel did not install");
    }
  }
  await post("update/install", { confirmation: "offer-17", drain: true });
  await until(() => document.querySelector("#update-status").textContent ===
    "Brilliance 1.1.0 is installed. Reopen to use it." && document.querySelector("#install-update").hidden,
    "installed state");
  await button("reopen-update");
  await until(() => !!window.__extras.finishReopen && document.querySelector("#reopen-update").disabled,
    "reopen blocked while pending");
  await post("update/reopen", {});
  await evalPage("window.__extras.finishReopen()");
  await until(() => !document.querySelector("#reopen-update").disabled, "reopen request settled");
  assert.deepEqual(await evalPage("window.__extras.blocked"), []);
  assert.equal(await evalPage("location.href"), url + "#updates");
  return clicks;
}
