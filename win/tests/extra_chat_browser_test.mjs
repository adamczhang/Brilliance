import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { dashboardSession } from "./dashboard_session.mjs";

const [chrome, url, profile, workspace] = process.argv.slice(2);
const session = await dashboardSession(url);
const scenario = "composer";
const browser = spawn(chrome, [
  "--headless", "--disable-gpu", "--disable-gpu-compositing", "--disable-software-rasterizer",
  "--disable-crash-reporter", "--disable-background-networking", "--disable-component-update",
  "--disable-sync", "--no-first-run", "--no-default-browser-check", "--remote-debugging-port=0",
  "--no-proxy-server", "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1", "--window-size=1500,1080",
  "--user-data-dir=" + profile, "about:blank",
], { windowsHide: true, stdio: "ignore" });
const exited = once(browser, "exit");

async function wait(check, label) {
  const deadline = Date.now() + 15_000;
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
    events: [],
    listen(method) {
      socket.addEventListener("message", ({ data }) => {
        const event = JSON.parse(data);
        if (event.method === method) this.events.push(event.params);
      });
    },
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
  const target = await wait(async () => (await (await fetch(endpoint)).json()).find((item) => item.url === "about:blank"),
    "blank page");
  page = await connect(target.webSocketDebuggerUrl);

  async function evalPage(expression) {
    const { result, exceptionDetails } = await page.send("Runtime.evaluate", {
      expression, returnByValue: true, awaitPromise: true,
    });
    assert.equal(exceptionDetails, undefined, exceptionDetails?.exception?.description || exceptionDetails?.text);
    return result.value;
  }

  const $ = (selector) => "document.querySelector(" + JSON.stringify(selector) + ")";

  await page.send("Page.enable");
  await session.attach(page);
  await page.send("Page.navigate", { url });
  await page.send("Emulation.setFocusEmulationEnabled", { enabled: true });
  // Pass values as JSON arguments. Only the page function runs in the renderer.
  const inPage = (fn, ...args) => evalPage("(" + fn.toString() + ")(..." + JSON.stringify(args) + ")");
  const get = path => inPage(async path => {
    const response = await fetch(path, { headers: { "X-Brilliance-Dashboard": "1" } });
    if (!response.ok) throw new Error(path + " returned " + response.status);
    return response.json();
  }, path);
  const chat = () => get("/api/chat");
  const check = (expression, label = expression) => wait(() => evalPage(expression), label);
  const opened = id => check($(id) + ".open", id + " opened");
  const closed = id => check("!" + $(id) + ".open", id + " closed");
  const contains = (selector, value) => check($(selector) + "?.textContent.includes(" +
    JSON.stringify(value) + ")", selector + " contains " + value);

  async function click(selector) {
    const point = await wait(() => inPage(selector => {
      const item = document.querySelector(selector);
      if (!item || item.matches(":disabled") || item.closest('[inert],[aria-disabled=true]') ||
          !item.checkVisibility({ opacityProperty: true, visibilityProperty: true })) return null;
      item.scrollIntoView({ block: "center", inline: "nearest", behavior: "instant" });
      const box = item.getBoundingClientRect();
      const x = box.left + box.width / 2, y = box.top + box.height / 2;
      if (!box.width || !box.height || !item.contains(document.elementFromPoint(x, y))) return null;
      window.extraChatHit = false;
      item.addEventListener("click", event => {
        window.extraChatHit = event.isTrusted && !item.matches(":disabled");
      }, { capture: true, once: true });
      return { x, y };
    }, selector), "visible enabled target " + selector);
    await page.send("Input.dispatchMouseEvent", { type: "mouseMoved", ...point });
    for (const type of ["mousePressed", "mouseReleased"]) {
      await page.send("Input.dispatchMouseEvent", { type, ...point, button: "left", clickCount: 1,
        buttons: type === "mousePressed" ? 1 : 0 });
    }
    assert.equal(await evalPage("window.extraChatHit"), true, "missed trusted click " + selector);
    console.log("CLICK", scenario, selector);
  }

  async function fill(selector, text) {
    await click(selector);
    await inPage(selector => document.querySelector(selector).select(), selector);
    await page.send("Input.insertText", { text });
    assert.equal(await evalPage($(selector) + ".value"), text, selector);
  }

  async function select(selector, value) {
    await inPage((selector, value) => {
      const field = document.querySelector(selector);
      if (!field.checkVisibility() || field.matches(":disabled")) throw new Error(selector);
      field.value = value;
      if (field.value !== value) throw new Error("No option " + value);
      field.dispatchEvent(new Event("change", { bubbles: true }));
    }, selector, value);
  }

  // The first status response and web fonts can reflow the navigation.
  // Wait for the fixture's vision model before measuring the click target.
  await check('document.readyState === "complete" && document.querySelector("#attach-files")?.hidden === false',
    "vision model ready");
  await evalPage("document.fonts.ready.then(() => true)");
  await click('a.nav-item[href="#chat"]');
  await check('!document.querySelector("#chat").hidden', "Chat opened");
  assert.equal(await evalPage($("#chat-mode") + ".value"), "chat");
  assert(await evalPage($("#agent-workspace") + ".hidden"));
  assert(await evalPage($("#send") + ".disabled"));

  // Only observed servers can fall back to another resident chat model.
  assert.deepEqual(await inPage(() => {
    function status(observe) {
      const detail = { ready: true, observe, stage: "ready", active: { model: "generator", chat_model: "" },
        chat_models: ["tiny"], attachment_models: { tiny: ["image"] } };
      document.dispatchEvent(new CustomEvent("brilliance:status", { detail }));
      return document.querySelector("#attach-files").hidden;
    }
    return [status(false), status(true)];
  }), [true, false]);

  // Paste and drop both go through the same local image validator.
  async function attach(kind, type, truncated = false) {
    await inPage((kind, type, truncated) => {
      const data = new DataTransfer();
      const bytes = Uint8Array.from(atob("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="),
        ch => ch.charCodeAt(0));
      data.items.add(new File([truncated ? bytes.slice(0, 8) : bytes], "test.png", { type }));
      const event = kind === "paste" ? new ClipboardEvent(kind, { clipboardData: data }) :
        new DragEvent(kind, { dataTransfer: data });
      document.querySelector("#chat-form").dispatchEvent(event);
    }, kind, type, truncated);
  }
  await attach("drop", "text/plain");
  await contains("#attachment-status", "PNG");
  assert(await evalPage($("#attachment-previews") + ".hidden"));
  await attach("paste", "image/png");
  await check('document.querySelector("#attachment-previews img")?.alt === "test.png"');
  await click("#attachment-previews button");
  assert(await evalPage($("#attachment-previews") + ".hidden"));
  await fill("#prompt", "Describe this");
  await attach("drop", "image/png", true);
  await click("#send");
  await contains("#chat-error", "Could not decode test.png");
  assert.equal(await evalPage($("#prompt") + ".value"), "Describe this");
  assert.equal((await chat()).messages.length, 0);
  await click("#attachment-previews button");
  await attach("drop", "image/png");
  await click("#send");
  await contains('#conversation [data-role="assistant"]', "Local <b>answer</b>");
  assert.equal(await evalPage("document.querySelector('#conversation b') !== null"), false);
  assert.deepEqual((await chat()).messages.map(message => message.role), ["user", "assistant"]);
  assert(await evalPage($("#attachment-previews") + ".hidden"));
  assert.equal(await evalPage("document.querySelector('#conversation [data-role=\"user\"] .attachment-badge')?.textContent"), "1 image");
  assert.equal(await evalPage("document.querySelector('#chat-title small')?.textContent"), "µPi · generator");
  assert.equal(await evalPage("document.querySelector('#conversation [data-role=\"assistant\"] header strong')?.textContent"), "µPi · generator");
  assert.equal(await evalPage("document.querySelector('#composer-hint')?.textContent"), "Enter to send · Shift+Enter for new line");
  assert(await evalPage($("#chat-mode") + ".disabled"));
  await fill("#prompt", "Keep this draft");
  await click("#cancel-chat");
  await check("!" + $("#chat-mode") + ".disabled");
  assert.equal((await chat()).running, false);
  assert.equal(await evalPage($("#prompt") + ".value"), "Keep this draft");
  assert.equal(await evalPage($("#conversation") + '.getAttribute("aria-live")'), "polite");

  await click("#clear-chat");
  await opened("#new-chat-dialog");
  await click('#new-chat-dialog button[value="cancel"]');
  await closed("#new-chat-dialog");
  assert.equal((await chat()).messages.length, 2);
  await click("#clear-chat");
  await click('#new-chat-dialog button[value="start"]');
  await check($("#conversation") + ".childElementCount === 0", "reset");
  assert.deepEqual(await chat(), { messages: [], running: false, error: "" });
  assert.equal(await evalPage($("#prompt") + ".value"), "");

  await fill("#prompt", "Format this");
  await click("#send");
  await contains('#conversation [data-role="assistant"] .chat-body', "**Bold**");
  await click("#cancel-chat");
  await check("!" + $("#chat-mode") + ".disabled");
  await contains('#conversation [data-role="assistant"] .chat-body strong', "Bold");
  await contains('#conversation [data-role="assistant"] em', "italic");
  await contains('#conversation [data-role="assistant"] pre code', "print(1)");
  await contains('#conversation [data-role="assistant"] blockquote', "quoted");
  await contains('#conversation [data-role="assistant"] table', "1");
  assert.equal(await evalPage("document.querySelector('#conversation [data-role=\"assistant\"] hr') !== null"), true);
  assert.equal(await evalPage("document.querySelectorAll('#conversation a[href]').length"), 0);
  assert.equal(await evalPage("document.querySelector('#conversation [data-role=\"assistant\"] b') !== null"), false);
  assert.equal(await evalPage("document.querySelector('#conversation [data-role=\"assistant\"] header button')?.textContent"), "Copy");
  await click('#conversation [data-role="assistant"] header button');

  await select("#chat-mode", "agent");
  assert.equal(await evalPage($("#scope-warning") + ".hidden"), false);
  assert(await evalPage($("#scope-warning") + '.textContent.includes("Agent mode")'));
  await fill("#prompt", "Summarize this folder");
  assert(await evalPage($("#send") + ".disabled"));
  await inPage(ws => {
    const input = document.querySelector("#workspace-path");
    const data = new DataTransfer();
    data.setData("text/plain", '"' + ws + '"');
    input.dispatchEvent(new ClipboardEvent("paste", { clipboardData: data, bubbles: true, cancelable: true }));
  }, workspace);
  assert.equal(await evalPage($("#workspace-path") + ".value"), workspace);
  await click("#send");
  await opened("#new-chat-dialog");
  assert.equal(await evalPage("document.querySelector('#new-chat-dialog button[value=\"start\"]')?.textContent"),
    "Send in Agent mode with a new Working folder");
  await click('#new-chat-dialog button[value="cancel"]');
  await closed("#new-chat-dialog");
  assert.equal(await evalPage($("#prompt") + ".value"), "Summarize this folder");
  assert.deepEqual((await chat()).messages.map(m => m.role), ["user", "assistant"]);
  // A rejected send must not save a folder for the next visit.
  await inPage(() => {
    const real = window.fetch;
    window.workspaceWrites = 0;
    window.fetch = async (path, options) => {
      if (path === "/api/preferences/workspace") ++window.workspaceWrites;
      if (path === "/api/chat/send") {
        window.fetch = real;
        return Response.json({ error: "Workspace rejected" }, { status: 400 });
      }
      return real(path, options);
    };
  });
  await click("#send");
  await opened("#new-chat-dialog");
  await click('#new-chat-dialog button[value="start"]');
  await contains("#chat-error", "Workspace rejected");
  assert.equal(await evalPage("window.workspaceWrites"), 0);
  assert.equal((await get("/api/preferences")).workspaces.selected, "");
  await click("#send");
  await opened("#new-chat-dialog");
  await click('#new-chat-dialog button[value="start"]');
  await closed("#new-chat-dialog");
  await contains('#conversation [data-role="user"]', "Summarize this folder");
  assert.equal(await evalPage($("#conversation") + '.getAttribute("aria-live")'), "off");
  assert(await evalPage($("#chat-state") + '.textContent.includes("µPi is replying")'));
  await click("#cancel-chat");
  await check("!" + $("#chat-mode") + ".disabled");
  assert.equal(await evalPage($("#conversation") + '.getAttribute("aria-live")'), "polite");
  await wait(async () => (await get("/api/preferences")).workspaces.selected === workspace,
    "workspace preference");
  // A reload of a populated conversation must keep the scope confirmation guard.
  await page.send("Page.reload", { ignoreCache: false });
  await check('document.readyState === "complete" && !document.querySelector("#chat").hidden && ' +
    'document.querySelector("#conversation article") !== null', "reloaded chat");
  await select("#chat-mode", "chat");
  assert.equal(await evalPage($("#scope-warning") + ".hidden"), false);
  assert(await evalPage($("#scope-warning") + '.textContent.includes("Chat mode")'));
  console.log("COMPLETE", scenario);
} catch (error) {
  if (page) {
    const { result } = await page.send("Runtime.evaluate", {
      expression: "Array.from(document.querySelectorAll('dialog[open], [role=status], #chat-error'))" +
        ".filter(el => el.checkVisibility()).map(el => [el.id, el.matches('dialog') ? 'open' : el.textContent.slice(0,240)])",
      returnByValue: true,
    }).catch(() => ({}));
    console.error("Visible status", scenario, result?.value);
  }
  throw error;
} finally {
  page?.close();
  if (control) await Promise.race([control.send("Browser.close").catch(() => {}), exited, delay(3000, undefined, { ref: false })]);
  control?.close();
  if (browser.exitCode === null && browser.signalCode === null) {
    await Promise.race([exited, delay(3000, undefined, { ref: false })]);
    if (browser.exitCode === null && browser.signalCode === null) browser.kill();
  }
  await exited;
}
