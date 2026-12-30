import assert from "node:assert/strict";

export async function exerciseModelPath(run, wait, click) {
  await wait(() => run("!document.querySelector('#models')?.hidden && !!document.querySelector('#model-list > *')"),
    "initial catalog");
  await run(`(async () => {
    const nativeFetch = window.fetch;
    // Use the active build's reviewed identity. The fixture intercepts every load and download.
    const registry = await (await nativeFetch("/api/verified-models", {
      headers: { "X-Brilliance-Dashboard": "1" },
    })).json();
    const reviewed = registry.models.find(model => model.download_profile);
    if (!reviewed) throw new Error("No reviewed download available in the packaged registry");
    window.reviewedFixture = reviewed;
    const oldModel = "C:/test/old.rad";
    const newModel = "C:/test/new.rad";
    const profiles = [
      { profile: "old-test", title: "Old test", source: "Built-in", recommended: true, downloads: [],
        entries: [{ id: "old", configured: oldModel, detected: oldModel, defaults: { tp: "1" } }] },
      { profile: "new-test", title: "New test", source: "Built-in", recommended: true, downloads: [],
        entries: [{ id: "new", configured: newModel, detected: newModel, defaults: { tp: "1" } }] },
      { profile: reviewed.download_profile, title: "Missing test", source: "Built-in", recommended: true, downloads: [
        { kind: "model", url: "https://example.invalid/files" }],
        entries: [{ id: "missing", configured: "C:/test/missing.rad", defaults: { tp: "1" } }] },
    ];
    const cards = [{ bus: 3, name: "Discrete fixture", bytes: 32 * 1024 ** 3, integrated: false },
                   { bus: 33, name: "Integrated fixture", bytes: 512 * 1024 ** 2, integrated: true }];
    window.modelFixture = {
      scan: { phase: "idle", roots: [], folders: 0, found: 0 },
      status: { generation: 4, stage: "idle", desktop: true, can_start: true, can_stop: false,
        engine_port: 8001, models: [], cards: [], adapters: cards, log: "", message: "" },
    };
    window.fetch = (path, options) => {
      if (path === "/api/preferences") {
        return Promise.resolve(Response.json({ desktop: true, preferences: { model_scan: { scope: "known" } } }));
      }
      if (path === "/api/catalog") {
        return Promise.resolve(Response.json({ profiles, roots: ["C:/test"], drives: [], default_profile: "old-test" }));
      }
      if (path === "/api/status") return Promise.resolve(Response.json(window.modelFixture.status));
      if (path === "/api/model-scan") return Promise.resolve(Response.json(window.modelFixture.scan));
      if (path === "/api/model-scan/settings") {
        window.savedScan = JSON.parse(options.body);
        return Promise.resolve(Response.json(window.modelFixture.scan));
      }
      if (path === "/api/model-scan/start") {
        window.startedScan = JSON.parse(options.body);
        window.modelFixture.scan = { phase: "scanning", scope: window.startedScan.scope,
          roots: ["C:/test"], folders: 1, found: 1 };
        return Promise.resolve(Response.json(window.modelFixture.scan));
      }
      if (path === "/api/model-scan/cancel") {
        window.modelFixture.scan = { ...window.modelFixture.scan, phase: "cancelled" };
        return Promise.resolve(Response.json(window.modelFixture.scan));
      }
      if (path === "/api/download-review") {
        window.reviewRequests = (window.reviewRequests || 0) + 1;
        window.reviewedOptions = JSON.parse(options.body);
        return Promise.resolve(Response.json({
          destination: window.reviewedOptions.download_dir || "C:/test/models",
          files: [{ file: "missing.rad", kind: "model", repo: "fixture/model", revision: "pinned",
            bytes: 2 ** 30, url: "https://example.invalid/files" }],
          free_bytes: 5 * 2 ** 30, known_bytes: 2 ** 30, unknown_sources: 0, confirmation: "fixture",
        }));
      }
      if (path === "/api/model-memory-estimate") {
        window.estimateRequest = JSON.parse(options.body);
        window.estimateCalls = (window.estimateCalls || 0) + 1;
        return new Promise(resolve => {
          const request = window.estimateRequest;
          window.finishEstimate = () => resolve(Response.json({
            version: 1, generation: request.generation, max_model_len: request.context || 32768,
            max_num_seqs: request.parallel || 8, ranks: [{ rank: 0, integrated: false, bdf: "0000:03:00.0",
              weights_pool_bytes: 2 ** 31, kv_budget_bytes: 2 ** 30, arena_and_scratch_bytes: 2 ** 27,
              batch_and_tier_staging_bytes: 2 ** 20, expert_prefetch_bytes: 0 }],
          }));
        });
      }
      if (path.startsWith("/api/model-file?")) {
        const requested = new URL(path, location.href).searchParams.get("path");
        if (window.deferModelValidation && requested === oldModel) {
          return new Promise((resolve) => {
            window.finishOldValidation = () => resolve(Response.json({ error: "Stale validation error" }, { status: 400 }));
          });
        }
        return Promise.resolve(Response.json({ path: requested }));
      }
      if (path === "/api/switch-check") {
        window.recordedSwitchCheck = JSON.parse(options.body);
        return Promise.resolve(Response.json({ ok: true }));
      }
      if (path === "/api/launch") {
        window.recordedLaunch = JSON.parse(options.body);
        return Promise.resolve(Response.json({ ok: true }));
      }
      if (path === "/api/stop" && options?.method === "POST") {
        window.recordedStop = JSON.parse(options.body);
        window.modelFixture.status = { ...window.modelFixture.status, active: null, generation: 5,
          stage: "idle", ready: false, can_start: true, can_stop: false };
        return Promise.resolve(Response.json({ generation: 5 }));
      }
      return nativeFetch(path, options);
    };
    location.hash = "models";
    document.dispatchEvent(new Event("visibilitychange"));
  })()`);
  await click("#scan-settings-open");
  await wait(() => run("document.querySelector('#scan-settings').open"), "explicit scan scope");
  assert.equal(await run("Boolean(window.startedScan)"), false);
  assert.equal(await run("document.querySelector('#scan-scope-choice').value"), "known");
  await click("#rescan");
  assert.deepEqual(await wait(() => run("window.startedScan"), "explicit scan request"), { scope: "known" });
  await click('[data-filter="local"]');
  const oldRow = '[data-file="C:/test/old.rad"]';
  const newRow = '[data-file="C:/test/new.rad"]';
  await wait(() => run(`!!document.querySelector('${oldRow}')`), "fixture profiles");
  await wait(() => run("!document.querySelector('#scan-cancel').hidden"), "scan in progress");
  assert.match(await run(`document.querySelector('${newRow}').textContent`), /new\.rad/);
  await click("#scan-cancel");
  await wait(() => run("document.querySelector('#scan-progress').textContent.includes('Scan cancelled')"), "scan cancelled");
  assert.match(await run(`document.querySelector('${newRow}').textContent`), /new\.rad/);
  await click(oldRow);

  const enterOldPath = () => run(`(() => {
    const input = document.querySelector("#model-path");
    input.value = "C:/test/old.rad";
    input.dispatchEvent(new Event("input"));
  })()`);
  const path = () => run("document.querySelector('#model-path').value");
  await enterOldPath();
  await wait(() => run("!document.querySelector('#start').disabled"), "verified manual path");
  await click(newRow);
  assert.equal(await path(), "");
  assert.equal(await run("Boolean(window.estimateCalls)"), false);
  assert.equal(await run("document.querySelector('#estimate-memory').disabled"), true);
  const set = (id, value) => run(`(() => {
    const control = document.getElementById(${JSON.stringify(id)});
    control.value = ${JSON.stringify(value)};
    control.dispatchEvent(new Event("input", { bubbles: true }));
  })()`);
  await set("buses", "3");
  await set("context", "32768");
  await set("parallel", "8");
  await set("drafting", "off");
  async function beginEstimate() {
    await run("delete window.finishEstimate");
    await wait(() => run("!document.querySelector('#estimate-memory').disabled"), "model validation");
    await click("#estimate-memory");
    await wait(() => run("Boolean(window.finishEstimate)"), "estimate request");
    assert.equal(await run("document.querySelector('#start').disabled"), true);
  }
  async function endEstimate(visible) {
    await run("window.finishEstimate()");
    await wait(() => run("!document.querySelector('#start').disabled"), "estimate settled");
    assert.equal(await run("!document.querySelector('#estimate-figures').hidden"), visible);
  }
  await beginEstimate();
  assert.deepEqual(await run("window.estimateRequest"),
    { profile: "new-test", model_path: "", buses: "3", context: 32768, parallel: 8,
      drafting: "off", generation: 4 });
  await set("context", "16384");
  await set("context", "32768");
  await endEstimate(false);
  await beginEstimate();
  await set("model-path", "C:/test/old.rad");
  await set("model-path", "");
  await endEstimate(false);
  await beginEstimate();
  await endEstimate(true);
  assert.match(await run("document.querySelector('#estimate-status').textContent"), /PCI bus 3.*context tokens.*8 concurrent slots/);
  assert.match(await run("document.querySelector('#estimate-components').textContent"), /Weights pool budget.*KV budget/);
  await beginEstimate();
  await run("window.modelFixture.status.adapters = window.modelFixture.status.adapters.map(card => ({ ...card, name: card.name + ' changed' }))");
  await endEstimate(false);
  await beginEstimate();
  await run("window.modelFixture.status.generation = 6");
  await endEstimate(false);
  await run("window.modelFixture.status.generation = 4");
  await click("#start");
  const launch = await wait(() => run("window.recordedLaunch"), "captured launch");
  assert.equal(launch.profile, "new-test");
  assert.equal(launch.model_path, "");

  await click(oldRow);
  await run("window.deferModelValidation = true");
  await enterOldPath();
  await wait(() => run("!!window.finishOldValidation"), "old validation in flight");
  await click(newRow);
  await run("window.finishOldValidation()");
  await wait(() => run("!document.querySelector('#start').disabled"), "new model validated");
  await wait(() => run("document.querySelector('#model-info').textContent.includes('new.rad')"), "new model path");
  assert.equal(await path(), "");
  assert.equal(await run("document.querySelector('#model-info').classList.contains('error')"), false);

  await click('[data-filter="verified"]');
  await wait(() => run("[...document.querySelectorAll('[data-verified]')].some(row => row.dataset.verified === window.reviewedFixture.id)"),
    "reviewed model row");
  await run("[...document.querySelectorAll('[data-verified]')].find(row => row.dataset.verified === window.reviewedFixture.id).click()");
  assert.equal(await run("document.querySelector('#verified-details').hidden"), false);
  assert.equal(await run("document.querySelector('#review-download').disabled"), false);
  await click("#review-download");
  await wait(() => run("document.querySelector('#download').open"), "download review");
  assert.equal(await run("window.reviewedOptions.profile"), await run("window.reviewedFixture.download_profile"));
  assert.match(await run("document.querySelector('#download-title').textContent"), /Missing test/);
  assert.match(await run("document.querySelector('#download-size').textContent"), /Combined file size: 1 GiB/);
  await run(`(() => {
    const folder = document.querySelector("#download-destination");
    folder.value = "C:/test/other";
    folder.dispatchEvent(new Event("input"));
  })()`);
  assert.equal(await run("document.querySelector('#confirm-download').disabled"), true);
  await click("#check-destination");
  await wait(() => run("!document.querySelector('#confirm-download').disabled"), "destination rechecked");
  assert.equal(await run("window.reviewedOptions.download_dir"), "C:/test/other");
  await run("delete window.recordedLaunch");
  await click("#close-download");
  await wait(() => run("!document.querySelector('#download').open && document.activeElement.id === 'review-download'"),
    "download review dismissed and focus restored");
  assert.equal(await run("Boolean(window.recordedLaunch)"), false);
  await run(`(() => {
    const search = document.querySelector("#model-search");
    search.value = "no matching model";
    search.dispatchEvent(new Event("input"));
  })()`);
  assert.equal(await run("document.querySelector('#launch').hidden && document.querySelector('#start').disabled && document.querySelector('#review-download').disabled"), true);
  assert.equal(await run("window.reviewRequests"), 2);
  await run(`(() => {
    const search = document.querySelector("#model-search");
    search.value = "";
    search.dispatchEvent(new Event("input"));
    const fixture = window.modelFixture;
    fixture.status = { ...fixture.status, stage: "ready", ready: true, can_start: false, can_stop: true,
      active: { profile: "old-test", model: "old", title: "Old test", port: 8001, chat_model: "old",
        requested_buses: [3], model_vram: {}, devices: [] } };
    location.hash = "running-model";
    delete window.recordedLaunch;
  })()`);
  await wait(() => run("document.querySelector('#running-model').open"), "running controls");
  await run("document.querySelector('#running-model').close()");
  await wait(() => run("document.querySelector('#stop').title === 'Stop Old test'"), "running model");
  await click('[data-filter="local"]');
  await click(newRow);
  await wait(() => run("!document.querySelector('#start').disabled"), "switch available");
  assert.equal(await run("document.querySelector('#start').textContent"), "Switch");
  assert.match(await run("document.querySelector('#estimate-status').textContent"), /Stop the running model/);
  assert.equal(await run("document.querySelector('#buses').value"), "3");
  await click("#start");
  const switched = await wait(() => run("window.recordedLaunch"), "switch launch after stop");
  assert.equal(await run("window.recordedSwitchCheck.expected_generation"), 4);
  assert.deepEqual(await run("window.recordedStop"), { expected_generation: 4 });
  assert.equal(switched.expected_generation, 5);
  assert.equal(switched.profile, "new-test");
  assert.equal(switched.buses, "3");
}
