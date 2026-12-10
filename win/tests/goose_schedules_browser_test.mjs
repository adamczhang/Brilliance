import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const [edge, url, profile, recipeId, evidence] = process.argv.slice(2);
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
      expression, returnByValue: true, awaitPromise: true,
    });
    assert.equal(exceptionDetails, undefined, exceptionDetails?.exception?.description || exceptionDetails?.text);
    return result.value;
  }

  const mount = "[data-recipes-mount=schedules]";
  const picker = 'dialog[aria-label="Choose a saved recipe"]';
  const consent = ".schedule-consent";
  const query = selector => "document.querySelector(" + JSON.stringify(selector) + ")";
  const click = selector => evaluate(query(selector) + ".click()");
  const ready = selector => evaluate("!!" + query(selector) + " && !" + query(selector) + ".disabled");
  const choose = (selector, value) => evaluate("(() => { const select = " + query(selector) +
    "; select.value = " + JSON.stringify(value) + "; select.dispatchEvent(new Event('change')); return select.value; })()");

  await wait(() => ready(mount + " > .panel-head .primary"), "available schedule pane");
  assert.match(await evaluate(query(mount + " > p") + ".textContent"), /Keep running.*Full Quit/);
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
      assert.equal(await evaluate(query(consent + " select") + ".value"), "");
      assert.equal(await choose(consent + " select", "custom_stage13_fake"), "custom_stage13_fake");
      assert.equal(await choose(consent + " label:nth-of-type(2) select", "fake-model"), "fake-model");
      await click(consent + " [type=submit]");
      await wait(() => ready(consent + " .recipe-run-confirm input"), "approval checkbox");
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
  await click(mount + " .schedule-detail button");
  await wait(async () => (await evaluate(query(".schedule-detail") + ".innerText")).includes("Goose reported completion"),
    "completed Run now");
  await wait(() => ready(".schedule-run button"), "Run now history");
  await click(".schedule-run button");
  await wait(async () => (await evaluate(query(".schedule-transcript") + ".textContent")).includes("Fake provider ready."),
    "read-only native preview");
  assert.equal(await evaluate(query(".schedule-transcript") + ".querySelectorAll('*').length"), 0);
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
