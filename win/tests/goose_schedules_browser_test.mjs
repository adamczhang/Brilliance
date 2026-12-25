import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const [edge, url, profile, evidence] = process.argv.slice(2);
const browser = spawn(edge, [
  "--headless", "--disable-gpu", "--disable-gpu-compositing", "--disable-software-rasterizer",
  "--disable-crash-reporter", "--disable-background-networking", "--disable-component-update",
  "--disable-sync", "--no-first-run", "--no-default-browser-check", "--remote-debugging-port=0",
  "--user-data-dir=" + profile, url,
], { windowsHide: true, stdio: "ignore" });

async function wait(check, label) {
  const deadline = Date.now() + 12_000;
  while (Date.now() < deadline) {
    const value = await check();
    if (value) return value;
    await delay(50);
  }
  throw new Error("Timed out waiting for " + label);
}

async function connect(endpoint) {
  const socket = new WebSocket(endpoint);
  await once(socket, "open");
  let id = 0;
  return {
    close: () => socket.close(),
    send(method, params = {}) {
      const serial = ++id;
      return new Promise((resolve, reject) => {
        const receive = event => {
          const reply = JSON.parse(event.data);
          if (reply.id !== serial) return;
          socket.removeEventListener("message", receive);
          if (reply.error) reject(new Error(reply.error.message));
          else resolve(reply.result);
        };
        socket.addEventListener("message", receive);
        socket.send(JSON.stringify({ id: serial, method, params }));
      });
    },
  };
}

let control;
let page;
const browserExit = once(browser, "exit");
try {
  const active = await wait(() => readFile(join(profile, "DevToolsActivePort"), "utf8").catch(() => ""), "Edge");
  const [port, browserPath] = active.trim().split(/\r?\n/);
  control = await connect("ws://127.0.0.1:" + port + browserPath);
  const target = await wait(async () => {
    const tabs = await (await fetch("http://127.0.0.1:" + port + "/json/list")).json();
    return tabs.find(item => item.url === url);
  }, url);
  page = await connect(target.webSocketDebuggerUrl);

  async function evaluate(expression) {
    const { result, exceptionDetails } = await page.send("Runtime.evaluate", {
      expression, returnByValue: true, awaitPromise: true, userGesture: true,
    });
    assert.equal(exceptionDetails, undefined, exceptionDetails?.exception?.description || exceptionDetails?.text);
    return result.value;
  }

  const mount = "[data-recipes-mount=schedules]";
  const picker = 'dialog[aria-label="Choose a saved recipe"]';
  const editor = "#recipes-editor";
  const consent = ".schedule-consent";
  const query = selector => "document.querySelector(" + JSON.stringify(selector) + ")";
  const click = selector => evaluate(query(selector) + ".click()");
  const ready = selector => evaluate("!!" + query(selector) + " && !" + query(selector) + ".disabled");
  const choose = (selector, value) => evaluate("(() => { const select = " + query(selector) +
    "; select.value = " + JSON.stringify(value) + "; select.dispatchEvent(new Event('change')); return select.value; })()");
  const input = (selector, value) => evaluate("(() => { const input = " + query(selector) +
    "; input.value = " + JSON.stringify(value) + "; input.dispatchEvent(new Event('input')); })()");
  const text = selector => evaluate(query(selector) + ".textContent");
  const clickLabel = (selector, label) => evaluate("[..." + query(selector) +
    ".querySelectorAll('button')].find(b => b.textContent === " + JSON.stringify(label) + ").click()");
  const get = path => evaluate("fetch(" + JSON.stringify(path) +
    ", {headers:{'X-Brilliance-Dashboard':'1'}}).then(r => r.json())");

  await wait(() => ready(mount + " > .panel-head .primary"), "available schedule pane");
  assert.match(await evaluate(query(mount + " > p") + ".textContent"), /Keep running.*Full Quit/);
  assert(await evaluate("![..." + query(mount) + ".querySelectorAll('button')" +
    "].some(b => /Download Goose CLI/.test(b.textContent))"), "native schedules need no CLI download");
  const addSchedule = mount + " > .panel-head .primary";
  const createRecipe = picker + " button[aria-haspopup=dialog]";
  await page.send("Emulation.setFocusEmulationEnabled", { enabled: true });
  await evaluate("if (document.querySelector('#welcome')?.open) document.querySelector('#welcome-close').click()");
  await evaluate("location.hash = 'recipes'");
  await wait(() => evaluate(query(addSchedule) + ".getClientRects().length"), "visible schedules");
  await click(addSchedule);
  await wait(() => evaluate("document.activeElement === " + query(createRecipe)), "create recipe focus");
  assert.equal(await text(createRecipe), "Create a recipe");
  await click(createRecipe);
  assert(await evaluate(query(editor) + ".open && document.activeElement.id === 'recipe-title'"));
  await input("#recipe-title", "Discard this recipe");
  await page.send("Emulation.setFocusEmulationEnabled", { enabled: true });
  await page.send("Input.dispatchKeyEvent", { type: "rawKeyDown", key: "Escape", code: "Escape", windowsVirtualKeyCode: 27 });
  await page.send("Input.dispatchKeyEvent", { type: "keyUp", key: "Escape", code: "Escape", windowsVirtualKeyCode: 27 });
  await wait(() => evaluate("!" + query(editor) + ".open && document.activeElement === " + query(createRecipe)),
    "picker focus after Escape").catch(async error => {
    const state = await evaluate(`[${query(editor)}.open, ${query(picker)}.open, document.activeElement.outerHTML.slice(0, 160)]`);
    throw new Error(error.message + ": " + JSON.stringify(state));
  });
  assert.deepEqual((await get("/api/goose/recipes")).recipes, []);
  assert.deepEqual((await get("/api/goose/schedules")).jobs, []);
  await click(createRecipe);
  assert.equal(await evaluate(query("#recipe-title") + ".value"), "");
  await input("#recipe-title", "External schedule fixture");
  await click("#recipe-extras > summary");
  await input("#recipe-description", "Controlled scheduler fixture.");
  await input("#recipe-prompt", "Acknowledge {{ topic }}.");
  await click("#recipe-parameter-settings > summary");
  await click("#recipe-add-parameter");
  await input('#recipe-parameters [data-field="key"]', "topic");
  await input('#recipe-parameters [data-field="description"]', "Subject");
  await click('#recipe-parameters [data-field="useDefault"]');
  await input('#recipe-parameters [data-field="default"]', "the fixture");
  await click("#recipe-form button[type=submit]");
  await wait(async () => (await text("#recipe-editor-status")) === "Recipe saved.", "saved recipe");
  await click(editor + " [data-close]");
  const recipeId = await wait(() => evaluate(query(picker + " select") + ".value"), "new recipe preselected");
  assert(await evaluate("document.activeElement === " + query(picker + " select")));
  assert.deepEqual((await get("/api/goose/schedules")).jobs, []);
  await clickLabel(picker, "Cancel");
  await wait(() => evaluate("document.activeElement === " + query(addSchedule)), "schedule trigger focus");

  const keys = 'dialog[aria-label="Scheduled provider access"]';
  const enable = keys + ' button[aria-label="Enable Optional key fixture for schedules"]';
  const revoke = keys + ' button[aria-label="Remove schedule access for Optional key fixture"]';
  await click(mount + " > .panel-head .secondary");
  await wait(() => ready(enable), "keyed provider opt-in");
  await click(enable);
  await wait(() => ready(revoke), "keyed provider opt-out");
  await click(revoke);
  await wait(() => ready(enable), "revoked provider access");
  await evaluate("[..." + query(keys) + ".querySelectorAll('button')].find(b => b.textContent === 'Close').click()");
  for (const width of [390, 1050]) {
    for (const theme of ["dark", "light"]) {
      await page.send("Emulation.setDeviceMetricsOverride", { width, height: 780, deviceScaleFactor: 1, mobile: false });
      await evaluate("document.documentElement.dataset.theme = " + JSON.stringify(theme));
      await click(mount + " > .panel-head .primary");
      await wait(() => ready(picker + " button[type=submit]"), "saved recipe picker");
      assert.equal(await choose(picker + " select", recipeId), recipeId);
      await click(picker + " button[type=submit]");
      await wait(() => ready(consent + " input[name=cron]"), "schedule review");
      const scheduleCron = consent + " input[name=cron]";
      const occurrence = consent + " .schedule-next-occurrence";
      await wait(async () => /Next occurrence is .*UTC \(UTC\+0000\)/.test(await text(occurrence)), "default timing preview");
      await input(scheduleCron, "0 25 * * *");
      await wait(async () => (await text(occurrence)).includes("Invalid cron expression"), "invalid timing preview");
      assert.equal(await evaluate(query(scheduleCron) + '.getAttribute("aria-invalid")'), "true");
      await input(scheduleCron, "0 9 1 * *");
      await wait(async () => (await text(occurrence)).startsWith("Next occurrence is"), "monthly timing preview");
      assert.equal(await evaluate(query(scheduleCron) + '.getAttribute("aria-invalid")'), null);
      await input(scheduleCron, "0 8 * * MON-FRI");
      await wait(async () => (await text(occurrence)).startsWith("Next occurrence is"), "weekly timing preview");
      assert.equal(await evaluate(query(consent + " select") + ".value"), "");
      assert.equal(await choose(consent + " select", "custom_stage13_fake"), "custom_stage13_fake");
      assert.equal(await choose(consent + " label:nth-of-type(2) select", "fake-model"), "fake-model");
      await click(consent + " [type=submit]");
      await wait(() => ready(consent + " .recipe-run-confirm input"), "approval checkbox");
      assert.match(await text(occurrence), /Next occurrence is .*UTC \(UTC\+0000\)/);
      await clickLabel(consent, "Back");
      assert.equal(await evaluate(query(scheduleCron) + ".value"), "0 8 * * MON-FRI");
      assert.equal(await evaluate(query(consent + " select") + ".value"), "custom_stage13_fake");
      assert.equal(await evaluate(query(consent + " label:nth-of-type(2) select") + ".value"), "fake-model");
      assert.deepEqual((await get("/api/goose/schedules")).jobs, []);
      await click(consent + " [type=submit]");
      await wait(() => ready(consent + " .recipe-run-confirm input"), "approval checkbox after Back");
      await click(consent + " [type=submit]");
      assert(await evaluate(query(consent) + ".open"), "Unchecked consent must keep the review open.");
      assert.match(await evaluate(query(consent) + ".innerText"), /Auto mode.*without asking/);
      assert(await evaluate("(() => { const d = " + query(consent) + "; const r = d.getBoundingClientRect(); " +
        "return r.left >= 0 && r.right <= innerWidth && r.top >= 0 && r.bottom <= innerHeight " +
        "&& d.scrollWidth <= d.clientWidth + 1; })()"));
      const screenshot = await page.send("Page.captureScreenshot", { format: "png" });
      await writeFile(join(evidence, "schedule-consent-" + width + "-" + theme + ".png"),
        Buffer.from(screenshot.data, "base64"));
      if (width === 1050 && theme === "light") {
        await click(consent + " .recipe-run-confirm input");
        await click(consent + " [type=submit]");
        await wait(() => evaluate("!" + query(consent) + ".open && !" + query(mount + " .schedule-detail") + ".hidden"),
          "created schedule detail");
      } else {
        await evaluate("[..." + query(consent) + ".querySelectorAll('button')].find(b => b.textContent === 'Cancel').click()");
        await wait(() => evaluate("document.activeElement === " + query(picker + " button[type=submit]")), "picker focus");
        await evaluate("[..." + query(picker) + ".querySelectorAll('button')].find(b => b.textContent === 'Cancel').click()");
      }
    }
  }
  await clickLabel(".schedule-detail", "Edit cron");
  const edit = 'dialog[aria-label="Edit cron"]';
  await wait(async () => (await text(edit + " .schedule-next-occurrence")).startsWith("Next occurrence is"),
    "saved timing preview");
  await input(edit + " input", "0 25 * * *");
  await wait(async () => (await text(edit + " .schedule-next-occurrence")).includes("Invalid cron expression"),
    "invalid edit timing preview");
  await clickLabel(edit, "Cancel");
  assert.equal((await get("/api/goose/schedules")).jobs[0].cron, "0 8 * * MON-FRI");
  await click(mount + " .schedule-detail button");
  await wait(async () => (await evaluate(query(".schedule-detail") + ".innerText")).includes("Last outcome: Completed"),
    "completed Run now");
  await wait(() => ready(".schedule-run button"), "Run now history");
  await click(".schedule-run button");
  await wait(async () => (await evaluate(query(".schedule-transcript") + ".textContent")).includes("Fake provider ready."),
    "read-only native preview");
  assert.equal(await evaluate(query(".schedule-transcript") + ".querySelectorAll('*').length"), 0);
  await clickLabel('dialog[aria-label="Scheduled session preview"]', "Close");

  const jobId = (await get("/api/goose/schedules")).jobs[0].id;
  const nextRun = "2026-12-24T20:00:00-06:00";
  const synthetic = {
    job: {
      id: jobId, title: "External schedule fixture", cron: "0 8 * * MON-FRI",
      provider: "Fake external provider", model: "fake-model", provider_enabled: true,
      paused: false, running: true, next_run: nextRun,
      last_result: { state: "completed", seconds: 125, message: null, tokens: 1842 }, manual: null,
    },
    runs: [
      { id: "fixture-skip-session", created: "2026-12-24T18:00:00-06:00", state: "skipped",
        message: "The approved local model was not loaded.", seconds: 0, tokens: null },
      { id: "fixture-done-session", created: "2026-12-24T19:00:00-06:00", state: "completed",
        message: null, seconds: 125, tokens: 1842 },
    ],
    active: { running: true, session_id: "fixture-active-session", started: "2026-12-24T19:59:00-06:00",
      seconds: 42, cancelling: false, can_cancel: true },
    provider_message: null,
  };
  await evaluate(`(() => {
    const original = window.fetch;
    const state = ${JSON.stringify(synthetic)};
    const calls = [];
    window.__scheduleFixture = { state, calls, restore: () => { window.fetch = original; } };
    window.fetch = async (path, options) => {
      const url = typeof path === "string" ? path : path.url;
      if (url === ${JSON.stringify("/api/goose/schedules")}) {
        return new Response(JSON.stringify({ runtime: { available: true, state: "ready" },
          timezone: "UTC (UTC+0000)", keep_running: true, jobs: [state.job] }),
          { status: 200, headers: { "Content-Type": "application/json" } });
      }
      if (url.startsWith(${JSON.stringify("/api/goose/schedules/detail")})) {
        return new Response(JSON.stringify(state), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      if (url === ${JSON.stringify("/api/goose/schedules/cancel-run")}) {
        calls.push(JSON.parse(options.body));
        state.active.cancelling = true;
        return new Response(JSON.stringify({ cancellation_requested: true, job: state.job }),
          { status: 200, headers: { "Content-Type": "application/json" } });
      }
      return original(path, options);
    };
    window.dispatchEvent(new Event("hashchange"));
  })()`);
  const expectedNext = await evaluate("new Date(" + JSON.stringify(nextRun) + ").toLocaleString()");
  await wait(async () => (await text(".schedule-next-run")) === "Next run " + expectedNext, "next run local time");
  const detailText = await evaluate(query(".schedule-detail") + ".innerText");
  assert.match(detailText, /Last outcome: Completed/);
  assert.match(detailText, /2 min 5 s/);
  assert.match(detailText, /1,842 tokens/);
  assert.match(detailText, /The approved local model was not loaded\./);
  assert.match(detailText, /Running since/);
  assert.match(detailText, /42 s/);
  const cancelEnabled = () => evaluate("(() => { const b = [..." + query(".schedule-detail") +
    ".querySelectorAll('button')].find(b => b.textContent === 'Cancel run'); return !!b && !b.hidden && !b.disabled; })()");
  await wait(cancelEnabled, "enabled active cancellation");
  await clickLabel(".schedule-detail", "Cancel run");
  await wait(async () => (await evaluate("window.__scheduleFixture.calls.length")) === 1, "cancel-run request");
  const sent = await evaluate("window.__scheduleFixture.calls[0]");
  assert.equal(sent.id, jobId);
  assert.equal(sent.session_id, "fixture-active-session");
  await wait(async () => (await evaluate(query(".schedule-detail") + ".innerText")).includes("Cancellation pending"),
    "cancellation pending state");
  await evaluate("(() => { window.__scheduleFixture.restore(); delete window.__scheduleFixture;" +
    " window.dispatchEvent(new Event('hashchange')); })()");

  await evaluate("location.hash = '#benchmarks'");
  await wait(async () => (await text("#bench-results")).includes("Combined decode:") && await evaluate("Boolean(document.querySelector('#bench-profile option'))"),
    "BetterBench fixture render");
  assert.match(await text('label[for="bench-profile"]'), /^Model/);
  assert.match(await text("#bench-results"), /Synthetic example/);
  assert(await evaluate(`(() => {
    document.dispatchEvent(new CustomEvent("brilliance:status", { detail: { can_stop: true, stage: "ready" } }));
    const link = document.getElementById("bench-running-model");
    return document.getElementById("bench-launch").disabled && !link.hidden && link.hash === "#running-model";
  })()`));
  await evaluate(query("#bench-running-model") + ".focus()");
  for (const type of ["rawKeyDown", "keyUp"]) {
    await page.send("Input.dispatchKeyEvent", { type, key: "Enter", code: "Enter", windowsVirtualKeyCode: 13 });
  }
  await wait(() => evaluate("location.hash === '#running-model' && document.activeElement.id === 'running-model'"),
    "BetterBench keyboard route to the running model");
  await click("#open-goose-settings");
  await wait(() => ready("#goose-default-extensions"), "bundled extensions");
  await evaluate("document.querySelector('#goose-default-extensions').open=true");
  const cards = "#goose-default-extensions .goose-extension-card";
  assert.doesNotMatch(await text("#goose-default-extensions"), /Download Goose CLI/);
  await evaluate("window.confirm = () => true");
  for (const name of ["Memory", "Tutorial"]) {
    const card = "[...document.querySelectorAll(" + JSON.stringify(cards) +
      ")].find(c => c.querySelector('strong').textContent === " + JSON.stringify(name) + ")";
    await wait(() => evaluate("!!(" + card + ")"), name + " card");
    await evaluate("(" + card + ").querySelector('button').click()");
    await wait(() => evaluate("!!(" + card + ")?.querySelector('input[type=checkbox]')"), name + " installed");
    assert.equal(await evaluate("(" + card + ").querySelector('input[type=checkbox]').checked"), false);
  }
  console.log("RESULT native-extensions-browser pass both installed disabled");
  console.log("RESULT schedules-browser pass 390px and 1050px in dark and light");
} finally {
  page?.close();
  if (control) {
    void control.send("Browser.close").catch(() => {});
  } else {
    browser.kill();
  }
  await Promise.race([browserExit, delay(3000)]);
  control?.close();
}
