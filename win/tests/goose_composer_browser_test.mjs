import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const [chrome, url, profile, recipe] = process.argv.slice(2);
const browser = spawn(chrome, [
  "--headless", "--disable-gpu", "--disable-gpu-compositing", "--disable-software-rasterizer",
  "--disable-crash-reporter", "--disable-background-networking", "--disable-component-update",
  "--disable-sync", "--no-first-run", "--no-default-browser-check", "--remote-debugging-port=0",
  "--user-data-dir=" + profile, url,
], { windowsHide: true, stdio: "ignore" });
const exited = once(browser, "exit");

async function wait(check, label) {
  const deadline = Date.now() + 9_000;
  while (Date.now() < deadline) {
    const value = await check();
    if (value) return value;
    await delay(60);
  }
  throw new Error("Timed out waiting for " + label);
}

async function connect(url) {
  const socket = new WebSocket(url);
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
try {
  const active = await wait(() => readFile(join(profile, "DevToolsActivePort"), "utf8").catch(() => ""),
    "headless browser");
  const [port, browserPath] = active.trim().split(/\r?\n/);
  control = await connect("ws://127.0.0.1:" + port + browserPath);
  const endpoint = "http://127.0.0.1:" + port + "/json/list";
  const target = await wait(async () => (await (await fetch(endpoint)).json()).find((item) => item.url === url), url);
  page = await connect(target.webSocketDebuggerUrl);

  async function evalPage(expression) {
    const { result, exceptionDetails } = await page.send("Runtime.evaluate", {
      expression, returnByValue: true, awaitPromise: true,
    });
    assert.equal(exceptionDetails, undefined, exceptionDetails?.exception?.description || exceptionDetails?.text);
    return result.value;
  }

  const $ = (selector) => "document.querySelector(" + JSON.stringify(selector) + ")";
  const press = async (key) => {
    const windowsVirtualKeyCode = { Enter: 13, Tab: 9, Escape: 27, ArrowDown: 40 }[key];
    for (const type of ["rawKeyDown", "keyUp"]) {
      await page.send("Input.dispatchKeyEvent", { type, key, code: key, windowsVirtualKeyCode });
    }
  };
  const type = async (text) => {
    await evalPage("(() => {const entry = " + $("#prompt") + "; entry.focus(); entry.value = ''; " +
      "entry.dispatchEvent(new InputEvent('input', { bubbles: true }));})()");
    await page.send("Input.insertText", { text });
  };
  const withinViewport = () => evalPage("(() => {const menu = " + $(".composer-menu") + ";" +
    "const b = menu.getBoundingClientRect(); const hit = document.elementFromPoint(b.left + 10, b.top + 10);" +
    "return b.width > 100 && b.left >= 0 && b.right <= innerWidth && b.top >= 0 && b.bottom < innerHeight && menu.contains(hit);})()");
  const fixture = (action) => evalPage("fetch('/api/goose/composer-test', {method:'POST', headers:" +
    "{'X-Brilliance-Dashboard':'1', 'Content-Type':'application/json'}, body: JSON.stringify({action:" +
    JSON.stringify(action) + "})}).then(response => response.ok)");

  await wait(() => evalPage($("#prompt") + "?.disabled === false"), "active Sandbox composer");
  await type("/");
  await wait(() => evalPage($(".composer-options") + ".textContent.includes('/daily')"), "native slash commands");
  assert(await withinViewport());
  assert.equal(await evalPage($(".composer-options") + ".textContent.includes('/weekly')"), false);
  await press("Escape");
  assert(await evalPage($(".composer-menu") + ".hidden"));
  await evalPage("window.recipeChanged = false; window.addEventListener('recipeschange', " +
    "() => { window.recipeChanged = true; });");
  await evalPage($('a[href="#recipes"]') + ".click()");
  await wait(() => evalPage($("#recipes-list button") + "?.textContent.includes('Weekly review')"), "saved recipe");
  await evalPage($("#recipes-list button") + ".click()");
  await wait(() => evalPage($("#recipe-shortcut-form") + "?.hidden === false"), "recipe shortcut editor");
  await evalPage($("#recipe-shortcut") + ".value = 'weekly';" + $("#recipe-shortcut-form") + ".requestSubmit()");
  await wait(() => evalPage("window.recipeChanged"), "Recipes workspace change event");
  await wait(() => evalPage("!" + $('button[aria-label="Close recipe editor"]') + ".disabled"), "recipe editor ready");
  await evalPage($('button[aria-label="Close recipe editor"]') + ".click()");
  await evalPage($('nav a[href="#chat"]') + ".click()");
  await wait(() => evalPage("!" + $("#chat") + ".hidden && !" + $("#recipes-editor") + ".open"),
    "return to Sandbox");
  await type("/");
  await wait(() => evalPage($(".composer-options") + ".textContent.includes('/weekly')"), "refreshed recipe shortcut")
    .catch(async (error) => {
      const state = await evalPage("[" + $("#prompt") + ".value, document.activeElement?.id, " +
        $(".composer-menu") + ".textContent]");
      throw new Error(error.message + ": " + JSON.stringify(state));
    });
  await press("Escape");
  assert(await evalPage($(".composer-menu") + ".hidden"));
  for (const [filter, expected] of [["/stat", "/status "], ["/expl", "/explain "], ["/prompts", "/prompts "],
                                    ["/week", "/weekly "]]) {
    await type(filter);
    await wait(() => evalPage($(".composer-option") + "?.textContent"), filter);
    await press("Tab");
    assert.equal(await evalPage($("#prompt") + ".value"), expected);
  }
  await evalPage("window.reviewed = null; document.querySelector('#chat').addEventListener('sandboxrecipe', " +
    "event => { window.reviewed = event.detail; event.preventDefault(); });");
  await press("Enter");
  const review = await wait(() => evalPage("window.reviewed"), "recipe consent handoff");
  assert.equal(review.recipe_id, recipe);
  await wait(() => evalPage("document.querySelector('.recipe-run-dialog')?.open"), "recipe review dialog");
  await press("Escape");
  await wait(() => evalPage("!document.querySelector('.recipe-run-dialog')?.open"), "dismissed recipe review");

  await page.send("Emulation.setDeviceMetricsOverride", { width: 390, height: 780, deviceScaleFactor: 1, mobile: false });
  await evalPage("document.documentElement.dataset.theme = 'light'");
  await type("@ré");
  await wait(() => evalPage($(".composer-option") + "?.textContent.includes('résumé notes.txt')"), "workspace file list");
  assert(await withinViewport());
  await press("Enter");
  assert(await evalPage($(".composer-references") + ".textContent.includes('résumé notes.txt')"));
  await press("Enter");
  await wait(() => evalPage($(".message-attachments") + "?.textContent.includes('File reference: résumé notes.txt')"),
    "sent file reference");

  await type("hold-late");
  await press("Enter");
  await wait(() => evalPage("Array.from(document.querySelectorAll('button')).some(b => b.textContent === 'Steer reply' && !b.disabled)"),
    "active steer");
  await type("correct this");
  await evalPage("Array.from(document.querySelectorAll('button')).find(b => b.textContent === 'Steer reply').click()");
  await wait(() => evalPage("document.querySelector('[data-sandbox-mount=composer]').textContent.includes('Steer accepted')"),
    "accepted steer");
  assert(await fixture("apply"));
  await wait(() => evalPage("document.querySelector('[data-sandbox-mount=composer]').textContent.includes('Steer applied')"),
    "applied steer");
  await type("queued follow-up");
  await press("Enter");
  await wait(() => evalPage($(".composer-draft-text") + "?.textContent === 'queued follow-up'"), "queued draft");
  assert(await fixture("release"));
  await wait(() => evalPage("Array.from(document.querySelectorAll('.message.user')).some(m => m.textContent.includes('queued follow-up'))"),
    "automatically sent draft");
} finally {
  page?.close();
  if (control) await Promise.race([control.send("Browser.close").catch(() => {}), exited]);
  control?.close();
  if (control) await exited;
}
