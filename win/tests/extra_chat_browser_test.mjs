import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const [chrome, url, profile, scenario, workspace, downloads] = process.argv.slice(2);
const browser = spawn(chrome, [
  "--headless", "--disable-gpu", "--disable-gpu-compositing", "--disable-software-rasterizer",
  "--disable-crash-reporter", "--disable-background-networking", "--disable-component-update",
  "--disable-sync", "--no-first-run", "--no-default-browser-check", "--remote-debugging-port=0",
  "--no-proxy-server", "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1", "--window-size=1500,1080",
  "--user-data-dir=" + profile, url,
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

  await page.send("Page.enable");
  await page.send("Emulation.setFocusEmulationEnabled", { enabled: true });
  await page.send("Page.setInterceptFileChooserDialog", { enabled: true });
  page.listen("Page.fileChooserOpened");
  await control.send("Browser.setDownloadBehavior", { behavior: "allow", downloadPath: downloads });

  // Pass values as JSON arguments. Only the page function runs in the renderer.
  const inPage = (fn, ...args) => evalPage("(" + fn.toString() + ")(..." + JSON.stringify(args) + ")");
  const get = path => inPage(async path => {
    const response = await fetch(path, { headers: { "X-Brilliance-Dashboard": "1" } });
    if (!response.ok) throw new Error(path + " returned " + response.status);
    return response.json();
  }, path);
  const chat = () => get("/api/chat");
  const history = async () => (await get("/api/goose/history")).sessions;
  const detail = id => get("/api/goose/history/detail?id=" + encodeURIComponent(id));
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

  async function choose(button, picker, file) {
    page.events.length = 0;
    await click(button);
    const { backendNodeId } = await wait(() => page.events.shift(), "chooser from " + button);
    const { node } = await page.send("DOM.describeNode", { backendNodeId });
    assert.equal(node.attributes[node.attributes.indexOf("id") + 1], picker);
    await page.send("DOM.setFileInputFiles", { backendNodeId, files: [file] });
  }

  async function send(text) {
    const before = await chat();
    await fill("#prompt", text);
    await click("#send");
    const after = await wait(async () => {
      const data = await chat();
      return data.session === before.session && !data.busy && !data.operating && data.state === "ready" &&
        data.messages.length === before.messages.length + 2 && data;
    }, "completed mock turn " + text);
    assert.equal(after.messages.at(-2).text, text);
    assert.equal(after.messages.at(-1).text, "Fixture answer");
    await contains("#conversation", text);
    await check("document.querySelectorAll('#conversation .message.goose').length === " +
      (after.messages.length / 2) + " && !document.querySelector('#send').disabled");
    return after;
  }

  async function workspaceCase() {
    await click("#workspace-summary");
    await click("#workspace-browse");
    await opened("#picker");
    await check("!document.querySelector('#use-picker-folder').disabled");
    assert.equal(await evalPage($("#folder") + ".value"), workspace);
    await contains("#folder-list", "Second folder");
    await click("#use-picker-folder");
    await closed("#picker");
    const second = join(workspace, "Second folder");
    const initial = (await chat()).session;
    await fill("#prompt", "Discard only after confirmation");
    await fill("#workspace-path", second);
    await click("#workspace-apply");
    await opened("#new-chat-dialog");
    await click('#new-chat-dialog button[value="start"]');
    await closed("#new-chat-dialog");
    await wait(async () => {
      const data = await chat();
      return data.state === "ready" && data.session !== initial && data.workspace === second &&
        (await get("/api/preferences")).workspaces.selected === second;
    }, "new working folder in active session and preferences");
    await contains("#workspace-summary", "Second folder");
    await check("!" + $("#workspace-apply") + ".disabled && !" + $("#prompt") + ".value");
  }

  async function composerCase() {
    await click("#chat-extensions-button");
    await opened("#chat-extensions");
    await contains("#chat-extension-inventory", "No extensions selected.");
    await click('#chat-extensions form[method="dialog"] button');
    await closed("#chat-extensions");
    await check("document.activeElement.id === 'chat-extensions-button'");
    await choose("#attach-files", "attachment-picker", join(workspace, "note.txt"));
    await contains("#attachment-previews", "note.txt");
    await send("Read the local fixture");
    await contains("#conversation .message-attachments", "Attachment: note.txt");
    await check($("#attachment-previews") + ".hidden && !" + $("#prompt") + ".value");
  }

  const settingsClose = '#goose-settings form[method="dialog"] button';
  const settingsReady = async () => {
    await opened("#goose-settings");
    await check("!" + $("#goose-settings-fields") + ".hidden");
    assert.equal(await evalPage($("#goose-provider") + ".value"), "fixture");
  };

  async function settingsCase() {
    await click("#open-goose-settings");
    await settingsReady();
    const settings = () => get("/api/goose/settings?provider=fixture");
    const saved = () => check($("#goose-settings-status") + ".textContent === 'Saved.'");
    assert.equal(await evalPage($("#goose-auto-naming") + ".checked"), false);
    await select("#goose-mode", "smart_approve");
    await click("#goose-auto-naming");
    await click('#goose-mode-form button[type="submit"]');
    await saved();
    const first = await settings();
    assert.equal(first.mode, "smart_approve");
    assert.equal(first.disable_naming, false);
    await closed("#goose-provider-setup");
    await click("#goose-provider-setup > summary");
    await fill("#goose-default-model", "fixture-next");
    await click('#goose-defaults-form button[type="submit"]');
    await wait(async () => (await get("/api/goose/defaults")).model === "fixture-next", "new mock default");
    await saved();
    assert.equal((await chat()).model, "fixture");
    await click("#goose-hints-settings > summary");
    await fill("#goose-hints", "Fixture hint only");
    await click('#goose-hints-form button[type="submit"]');
    await wait(async () => (await settings()).hints === "Fixture hint only", "persisted hints");
    await saved();
    await click(settingsClose);
    await closed("#goose-settings");
    await click("#open-goose-settings");
    await settingsReady();
    assert.deepEqual(await evalPage("[document.querySelector('#goose-mode').value," +
      "document.querySelector('#goose-default-model').value, document.querySelector('#goose-hints').value]"),
      ["smart_approve", "fixture-next", "Fixture hint only"]);
    await click(settingsClose);
    await closed("#goose-settings");
  }


  async function historyCase() {
    const text = "History round trip";
    const original = (await send(text)).session;
    const row = '#history-list [data-chat="' + original + '"]';
    const openOriginal = async () => {
      await click("#open-history");
      await opened("#history");
      await click(row);
      await contains("#saved-messages", text);
      await check($(row) + ".getAttribute('aria-pressed') === 'true'");
    };

    // New chat prompts only if a draft would be discarded.
    await fill("#prompt", "Keep this until Start");
    await click("#clear-chat");
    await opened("#new-chat-dialog");
    await click('#new-chat-dialog button[value="cancel"]');
    await closed("#new-chat-dialog");
    await check("document.activeElement.id === 'clear-chat'");
    assert.equal((await chat()).session, original);
    assert.equal(await evalPage($("#prompt") + ".value"), "Keep this until Start");
    await click("#clear-chat");
    await click('#new-chat-dialog button[value="start"]');
    await closed("#new-chat-dialog");
    await wait(async () => {
      const value = await chat();
      return value.session && value.session !== original && value.state === "ready" && !value.messages.length;
    }, "fresh empty session");
    await check("document.activeElement.id === 'prompt' && !" + $("#prompt") + ".value");
    await openOriginal();
    await click("#resume-chat");
    await closed("#history");
    await wait(async () => {
      const value = await chat();
      return value.session === original && value.state === "ready" && !value.context_reset;
    }, "resumed original mock session");
    await contains("#conversation", text);
    await contains("#conversation", "Fixture answer");

    await openOriginal();
    const priorTitle = (await detail(original)).title;
    await click("#rename-saved-chat");
    await opened("#history-rename");
    await fill("#history-rename-value", "Discard me");
    await click("#history-rename-close");
    await closed("#history-rename");
    assert.equal((await detail(original)).title, priorTitle);
    const name = "Renamed local chat";
    await click("#rename-saved-chat");
    await opened("#history-rename");
    assert.equal(await evalPage($("#history-rename-value") + ".value"), priorTitle);
    await fill("#history-rename-value", name);
    await click("#history-rename-save");
    await closed("#history-rename");
    await contains("#saved-title", name);
    await contains(row, name);
    assert.equal((await detail(original)).title, name);

    await click("#export-saved-chat");
    await opened("#history-transfer");
    await check($("#history-transfer-confirm") + ".hidden");
    await click("#history-transfer-close");
    await closed("#history-transfer");
    await check($("#history") + ".open && !" + $("#history-detail") + ".hidden");
    await click("#export-saved-chat");
    await opened("#history-transfer");
    await select("#history-export-format", "markdown");
    await click("#history-transfer-review");
    await contains("#history-transfer-preview", name);
    await contains("#history-transfer-preview", text);
    await contains("#history-transfer-confirm", "Save file");
    await click("#history-transfer-confirm");
    await closed("#history-transfer");
    const file = join(downloads, "brilliance-transcript.md");
    const body = await wait(() => readFile(file, "utf8").catch(() => ""), "completed Markdown download");
    for (const expected of ["# " + name, text, "Fixture answer"]) assert(body.includes(expected), expected);

    // Import that very download. Only the imported copy should require a provider.
    const ids = new Set((await history()).map(item => item.id));
    await choose("#history-transfer-actions button", "history-import-file", file);
    await opened("#history-transfer");
    await contains("#history-transfer-title", "Import transcript");
    await click("#history-transfer-review");
    await contains("#history-transfer-preview", text);
    await contains("#history-transfer-confirm", "Import chat");
    await click("#history-transfer-confirm");
    await closed("#history-transfer");
    await check("!" + $("#history-choose-provider") + ".hidden");
    const selected = await evalPage($('#history-list [aria-pressed="true"]') + ".dataset.chat");
    assert(!ids.has(selected));
    const imported = await detail(selected);
    assert.equal(imported.needs_provider, true);
    assert.equal(imported.resumable, false);
    assert.equal(imported.title, name);
    assert.equal(imported.messages[0].text, text);
    await click("#history-choose-provider");
    await closed("#history");
    await settingsReady();
    await opened("#goose-provider-setup");
    await click(settingsClose);
    await closed("#goose-settings");
    assert.equal((await chat()).session, original);
    assert.equal((await detail(selected)).needs_provider, true);
  }

  async function conversationCase() {
    const first = "Retain this turn";
    const second = "Leave this on the source";
    await send(first);
    const source = (await send(second)).session;
    const existing = new Set((await history()).map(item => item.id));
    const inspect = async () => {
      await click('#conversation .message.goose button[aria-label="Fork through this reply"]');
      await opened("#conversation-review");
      await contains("#conversation-review-prefix", first);
      await contains("#conversation-review-prefix", "Fixture answer");
      assert.equal(await evalPage($("#conversation-review-prefix") + ".children.length"), 2);
      await contains("#conversation-confirm", "Create fork");
    };
    await inspect();
    await click("#conversation-review-close");
    await closed("#conversation-review");
    assert.deepEqual(new Set((await history()).map(item => item.id)), existing);
    await inspect();
    await click("#conversation-confirm");
    await contains("#conversation-review-status", "verified fork is saved in History");
    await contains("#conversation-result", "Open fork");
    const branches = (await history()).filter(item => !existing.has(item.id));
    assert.equal(branches.length, 1);
    const fork = await detail(branches[0].id);
    assert.equal(fork.resumable, true);
    assert.deepEqual(fork.messages.map(row => row.text), [first, "Fixture answer"]);
    assert.deepEqual((await detail(source)).messages.map(row => row.text),
      [first, "Fixture answer", second, "Fixture answer"]);
    await click("#conversation-review-close");
    await closed("#conversation-review");
    assert.equal((await chat()).session, source);
  }

  async function recipesCase() {
    await click('nav a[href="#recipes"]');
    await check("!" + $("#recipes") + ".hidden");
    await click("#recipes-import");
    await opened("#recipes-import-dialog");
    assert.equal(await evalPage($("#recipe-import-format") + ".value"), "yaml");
    // Exact YAML specimen understood by the archive's Recipes ACP fixture.
    await fill("#recipe-import-content", "title: Imported YAML\ndescription: Fixture document\ninstructions: Sort the list.\n");
    await click('#recipe-import-form button[type="submit"]');
    await closed("#recipes-import-dialog");
    await opened("#recipes-editor");
    await contains("#recipe-editor-title", "Review imported recipe");
    assert.equal(await evalPage($("#recipe-title") + ".value"), "Imported YAML");
    await opened("#recipe-extras");
    await click("#recipes-editor [data-close]");
    await closed("#recipes-editor");
    assert.deepEqual((await get("/api/goose/recipes")).recipes, []);
    await click("#recipes-new");
    await opened("#recipes-editor");
    await contains("#recipe-editor-title", "New recipe");
    await closed("#recipe-extras");
    for (const field of ["#recipe-title", "#recipe-description", "#recipe-instructions"]) {
      assert.equal(await evalPage($(field) + ".value"), "", field);
    }
    await click("#recipes-editor [data-close]");
    await closed("#recipes-editor");
  }

  await check("document.readyState === 'complete' && document.querySelector('#prompt')?.disabled === false && " +
    "!document.querySelector('#clear-chat').disabled && !!document.querySelector('.sandbox-model-button')",
    "ready mock Sandbox");
  const cases = { workspace: workspaceCase, composer: composerCase, settings: settingsCase,
    history: historyCase, conversation: conversationCase, recipes: recipesCase };
  await check($("#workspace-summary") + ".title === " + JSON.stringify(workspace), "initial session rendered");
  await cases[scenario]();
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
