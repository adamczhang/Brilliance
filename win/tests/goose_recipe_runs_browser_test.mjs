import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const [chrome, url, profile, source, screenshots] = process.argv.slice(2);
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

  async function click(selector) {
    await evalPage("document.querySelector(" + JSON.stringify(selector) + ").click()");
  }
  const modal = ".recipe-run-dialog";
  const visible = () => evalPage("document.querySelector('.recipe-run-dialog').open");
  const sourceIsCurrent = () => evalPage("fetch('/api/chat', {headers:{'X-Brilliance-Dashboard':'1'}}).then(r => r.json()).then(chat => chat.session === " +
    JSON.stringify(source) + ")");
  const press = async (key) => {
    const windowsVirtualKeyCode = { Enter: 13, Escape: 27 }[key];
    for (const type of ["rawKeyDown", "keyUp"]) {
      await page.send("Input.dispatchKeyEvent", { type, key, code: key, windowsVirtualKeyCode });
    }
  };
  await wait(() => evalPage("document.querySelector('#prompt')?.disabled === false"), "source Sandbox");
  await click('a[href="#recipes"]');
  await wait(() => evalPage("document.querySelector('#recipes-list button')?.textContent.includes('Browser fixture')"),
    "saved recipe");
  await click("#recipes-list button");
  await wait(() => evalPage("document.querySelector('#recipes-editor').open"), "recipe editor");

  for (const width of [390, 1050]) {
    for (const theme of ["dark", "light"]) {
      await page.send("Emulation.setDeviceMetricsOverride", { width, height: 780, deviceScaleFactor: 1, mobile: false });
      await evalPage("document.documentElement.dataset.theme = " + JSON.stringify(theme));
      await click("[data-recipes-mount=run] button");
      await wait(() => evalPage("Boolean(document.querySelector('.recipe-run-dialog [name=parameter-topic]'))"),
        "typed parameter field");
      await evalPage("document.querySelector('.recipe-run-dialog [name=parameter-topic]').value = 'public fixture'");
      await click(modal + " [type=submit]");
      await wait(() => evalPage("Boolean(document.querySelector('.recipe-run-confirm input'))"), "bound review");
      assert(await evalPage("(() => { const d = document.querySelector('.recipe-run-dialog'); " +
        "const area = d.getBoundingClientRect(); return area.left >= 0 && area.right <= innerWidth && " +
        "area.top >= 0 && area.bottom <= innerHeight && d.scrollWidth <= d.clientWidth + 1; })()"));
      await click(modal + " [type=submit]");
      assert(await visible(), "Unchecked approval must keep the dialog open");
      const screenshot = await page.send("Page.captureScreenshot", { format: "png" });
      await writeFile(join(screenshots, "recipe-consent-" + width + "-" + theme + ".png"),
        Buffer.from(screenshot.data, "base64"));
      await press("Escape");
      await wait(async () => !await visible(), "closed consent");
      try {
        await wait(() => evalPage(
          "document.activeElement === document.querySelector('[data-recipes-mount=run] button')"), "restored editor focus");
      } catch (error) {
        const focus = await evalPage("({active:document.activeElement.outerHTML.slice(0,160)," +
          "editor:document.querySelector('#recipes-editor').open, " +
          "run:document.querySelector('[data-recipes-mount=run]').hidden})");
        throw new Error(error.message + " " + JSON.stringify(focus));
      }
      assert(await sourceIsCurrent());
    }
  }

  // Interactive review must visibly disclose bundled Memory's user-wide notes reaching the selected model,
  // including external providers, without showing that notice for custom entries or schedules.
  const memoryReview = await evalPage(`(async () => {
    const { mountRecipeConsent } = await import("/goose_recipe_runs.js");
    const host = document.createElement("div");
    document.body.append(host);
    const bundledMemory = { type: "mcp", bundled: true,
      server: { type: "stdio", name: "Memory", command: "python.exe", args: ["memory"] } };
    const customMemory = { type: "mcp", bundled: false,
      server: { type: "stdio", name: "Memory", command: "custom.exe", args: [] } };
    const until = async (check) => {
      for (let i = 0; i < 100; i++) {
        if (check()) return;
        await new Promise(resolve => setTimeout(resolve, 10));
      }
      throw new Error("Timed out waiting for mounted review");
    };
    async function reviewStep(extensions, scheduled = false) {
      const view = mountRecipeConsent(host, {
        scheduled,
        prepare: async () => ({ review: "review-token", title: "Memory review", description: "",
          parameters: [], workspace: "C:/temp", provider: "local", model: "local-model",
          providers: [{ id: "local", label: "Brilliance (local)", models: [{ id: "local-model" }],
            default_model: "local-model" }] }),
        bind: async () => ({ consent: "consent-token", title: "Memory review", provider: "external-fixture",
          provider_label: "External fixture", model: "local-model", external: !scheduled, definition: {},
          workspace: "C:/temp", new_workspace: false, extensions, dependencies: [] }),
        approve: async () => ({ state: "done" }),
        cancel: async () => ({ state: "cancelled" }),
        status: async () => ({ state: "done" }),
        onDone: () => {},
      });
      await view.open({}, document.body);
      await until(() => !view.dialog.querySelector("[type=submit]").disabled);
      view.dialog.querySelector("[type=submit]").click();
      await until(() => Boolean(view.dialog.querySelector(".recipe-run-confirm input")));
      const list = Array.from(view.dialog.querySelectorAll("p.recipe-run-memory-notice")).map(node => ({
        text: node.textContent,
        visible: view.dialog.open && node.getClientRects().length > 0,
        hiddenDetails: Boolean(node.closest("details") && !node.closest("details").open),
      }));
      Array.from(view.dialog.querySelectorAll("button"))
        .find(node => node.textContent === "Cancel").click();
      await until(() => !view.dialog.open);
      return list;
    }
    const bundled = await reviewStep([bundledMemory]);
    const custom = await reviewStep([customMemory]);
    const schedule = await reviewStep([bundledMemory], true);
    await new Promise(resolve => setTimeout(resolve, 20));
    host.remove();
    return { bundled, custom: custom.length, schedule: schedule.length };
  })()`);
  assert.equal(memoryReview.custom, 0, "Custom non-bundled entry must not claim bundled Memory notes");
  assert.equal(memoryReview.schedule, 0, "Schedules must not show the interactive Memory disclosure");
  assert.equal(memoryReview.bundled.length, 1);
  const memoryNotice = memoryReview.bundled[0];
  assert(memoryNotice.visible && !memoryNotice.hiddenDetails, JSON.stringify(memoryNotice));
  assert.match(memoryNotice.text, /user-wide notes/i);
  assert.match(memoryNotice.text, /external provider External fixture/i);

  await click("button[aria-label='Close recipe editor']");
  await click('nav a[href="#chat"]');
  await wait(() => evalPage("document.querySelector('#prompt')?.disabled === false"), "active Sandbox");
  await evalPage("(() => {const entry = document.querySelector('#prompt'); entry.focus(); " +
    "entry.value = '/recipe-fixture selected-word'; entry.dispatchEvent(new InputEvent('input', {bubbles:true})); " +
    "document.querySelector('#chat-form').requestSubmit();})()");
  try {
    await wait(() => evalPage("document.querySelector('.recipe-run-dialog [name=parameter-topic]')?.value === 'selected-word'"),
      "recipe shortcut and argument");
  } catch (error) {
    const status = await evalPage("document.querySelector('.recipe-run-dialog [role=status]').textContent + " +
      "document.querySelector('[data-sandbox-mount=composer]').textContent");
    throw new Error(error.message + " " + status);
  }
  await click(modal + " [type=submit]");
  await wait(() => evalPage("Array.from(document.querySelectorAll('.recipe-run-dialog pre')).some(" +
    "node => node.textContent.includes('selected-word'))"), "rendered prompt");
  await click(".recipe-run-confirm input");
  await evalPage("window.confirm = message => { window.question = message; return false; }");
  await click(modal + " [type=submit]");
  assert.match(await evalPage("window.question"), /Discard.*unsent/);
  assert(await visible());
  assert(await sourceIsCurrent());
  assert.match(await evalPage("document.querySelector('#prompt').value"), /selected-word/);
  await evalPage("window.confirm = () => true");
  await click(modal + " [type=submit]");
  await wait(() => evalPage("document.querySelector('#conversation').textContent.includes('Fixture answer')"),
    "activated recipe reply");
  assert.equal(await sourceIsCurrent(), false);
  await wait(() => evalPage("!document.querySelector('#chat-form').inert && !document.querySelector('#recipe-run-context button').disabled"),
    "ready to return");
  await evalPage("document.querySelector('#prompt').value = 'recipe draft'; window.confirm = () => false");
  await click("#recipe-run-context button");
  assert.equal(await sourceIsCurrent(), false);
  assert.equal(await evalPage("document.querySelector('#prompt').value"), "recipe draft");
  await evalPage("window.confirm = () => true");
  await click("#recipe-run-context button");
  await wait(sourceIsCurrent, "original Sandbox session restored");
  console.log("RESULT recipe-consent-headless pass desktop and 390px in both themes");
} finally {
  page?.close();
  if (control) await Promise.race([control.send("Browser.close").catch(() => {}), exited]);
  control?.close();
  if (control) await exited;
}
