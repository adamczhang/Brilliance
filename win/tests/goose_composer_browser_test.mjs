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
      const enter = type === "rawKeyDown" && key === "Enter";
      await page.send("Input.dispatchKeyEvent", {
        type: enter ? "keyDown" : type, key, code: key, windowsVirtualKeyCode, ...(enter ? { text: "\r" } : {}),
      });
    }
  };
  const type = async (text) => {
    await page.send("Emulation.setFocusEmulationEnabled", { enabled: true });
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
  const get = (path) => evalPage(`fetch(${JSON.stringify(path)}, {headers: {'X-Brilliance-Dashboard':'1'}})
    .then(response => { if (!response.ok) throw new Error(response.status); return response.json(); })`);

  await wait(() => evalPage($("#prompt") + "?.disabled === false"), "active Sandbox composer");
  await evalPage($("#open-welcome") + ".click();" + $("#welcome-start") + ".click()");
  await wait(() => evalPage("!" + $("#welcome") + ".open && !" + $("#chat") + ".hidden && " +
    "document.activeElement.id === 'chat-title'"), "Welcome keeps the default Sandbox active");
  assert.equal(await evalPage("location.hash"), "", "already in Sandbox without a workspace change");
  await evalPage($('nav a[href="#models"]') + ".click()");
  await wait(() => evalPage("!" + $("#models") + ".hidden"), "Local Models before Welcome");
  await evalPage($("#open-welcome") + ".click()");
  assert.equal(await evalPage($("#welcome-start") + ".textContent"), "Get started");
  await wait(() => evalPage("!" + $("#welcome-hide") + ".disabled"), "Welcome preference available");
  await evalPage($("#welcome-hide") + ".click()");
  await wait(async () => (await get("/api/preferences")).preferences.welcome_hidden, "persisted Welcome preference");
  await press("Escape");
  await wait(() => evalPage("!" + $("#welcome") + ".open && document.activeElement.id === 'open-welcome'"), "Welcome dismissal");
  assert(await evalPage("!" + $("#models") + ".hidden"));
  await evalPage($("#open-welcome") + ".click();" + $("#welcome-start") + ".click()");
  await wait(() => evalPage("location.hash === '#chat' && !" + $("#chat") + ".hidden && " +
    "document.activeElement.id === 'chat-title'"), "Welcome landing and focus in Sandbox");

  await evalPage($("#open-goose-settings") + ".click()");
  await wait(() => evalPage("!" + $("#goose-settings-fields") + ".hidden"), "Goose settings");
  assert.deepEqual(await evalPage("Array.from(" + $("#goose-mode") + ".options, ({value, text}) => [value, text])"), [
    ["auto", "Allow tools without asking"], ["approve", "Ask before using tools"],
    ["smart_approve", "Ask before sensitive tool use"],
  ]);
  assert(await evalPage($("#goose-save-hints") + ".disabled && " + $("#goose-hints") + ".disabled"));
  assert.match(await evalPage($("#goose-hints-error") + ".textContent"), /64,000/);
  await evalPage($("#goose-save-hints") + ".click();" + $("#goose-hints-form") + ".requestSubmit()");
  assert.equal(await evalPage($("#goose-mode") + ".value"), "approve");
  assert.equal(await evalPage($("#goose-auto-naming") + ".checked"), false);
  assert.equal(await evalPage($("#goose-provider") + ".selectedOptions[0].label"), "Fixture");
  assert.equal(await evalPage($("#goose-default-model") + ".value"), "fixture");
  await evalPage(`(() => {
    const providers = document.querySelector("#goose-custom-providers");
    providers.open = true;
    providers.querySelector(":scope > button").click();
    const form = providers.querySelector("form");
    const toggle = form.querySelector("input[type=checkbox]");
    if (toggle.checked) toggle.click();
    for (const input of form.querySelectorAll("input:required")) {
      input.value = input.type === "url" ? "http://127.0.0.1:8080" : "fixture";
    }
    form.querySelector("button[type=submit]").click();
  })()`);
  assert(await evalPage($(".goose-provider-review") + ".open && document.activeElement.textContent === 'Cancel'"));
  await press("Escape");
  await wait(() => evalPage("!" + $(".goose-provider-review") + " && document.activeElement === " +
    $("#goose-custom-providers form button[type=submit]")), "cancel returns to provider Save");
  await evalPage($("#goose-auto-naming") + ".click();" + $("#goose-mode") + ".value = 'smart_approve';" +
    $("#goose-mode-form") + ".requestSubmit()");
  await wait(() => evalPage($("#goose-settings-status") + ".textContent === 'Saved.'"), "saved Goose settings")
    .catch(async error => { throw new Error(error.message + ": " + await evalPage($("#goose-settings-status") + ".textContent")); });
  assert.equal(await evalPage($("#goose-auto-naming") + ".checked"), true);
  await press("Escape");
  await wait(() => evalPage("!" + $("#goose-settings") + ".open"), "closed Goose settings");

  const focusAfterClose = await evalPage(`new Promise(resolve => {
    const dialog = ${$("#goose-settings")};
    dialog.showModal();
    dialog.addEventListener('close', () => resolve(document.activeElement.id), { once: true });
    dialog.close();
    ${$("#prompt")}.focus();
  })`);
  assert.equal(focusAfterClose, "prompt", "settings close stole composer focus");
  await type("/");
  await wait(() => evalPage($(".composer-options") + ".textContent.includes('/daily')"), "native slash commands")
    .catch(async error => {
      const state = await evalPage(`[${$("#prompt")}.value, ${$("#prompt")}.disabled,
        document.activeElement.id, ${$(".composer-options")}.textContent]`);
      throw new Error(error.message + ": " + JSON.stringify(state));
    });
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
  await wait(() => evalPage($("#cancel-chat") + ".hidden"), "queued draft completed");

  await type("hold diagnostics");
  await press("Enter");
  await wait(() => evalPage("!" + $("#cancel-chat") + ".hidden"), "streaming diagnostic fixture");
  assert(await fixture("diagnostics"));
  assert(await fixture("release"));
  const details = $("#conversation .message.goose:last-child .context-message-details");
  await wait(() => evalPage(details + "?.querySelector('dl')?.textContent.includes('Cache-write tokens')"), "reply details");
  assert.equal(await evalPage(details + ".open"), false);
  assert.equal(await evalPage(details + ".querySelector('dl').checkVisibility()"), false);
  assert.equal(await evalPage("document.querySelectorAll('#chat meter').length"), 1);
  const budget = await evalPage("(4096).toLocaleString()");
  const indicator = await evalPage($(".sandbox-context button") + ".getAttribute('aria-label')");
  assert(indicator.includes(budget) && indicator.endsWith("Details"));
  await evalPage(details + ".querySelector('summary').focus()");
  await press("Enter");
  await wait(() => evalPage(details + ".open"), "keyboard expansion of reply details");
  const stats = await evalPage(`Object.fromEntries(Array.from(${details}.querySelectorAll('dt'),
    term => [term.textContent, term.nextElementSibling.textContent]))`);
  assert.deepEqual(stats, { "Generation rate": "21.5 tok/s", "Prompt tokens": "15",
    "Prompt budget": budget + " tokens", "Generated tokens": "3", "Input tokens": "15",
    "Output tokens": "3", "Total tokens": "18", "Cache-read tokens": "4", "Cache-write tokens": "0" });
  await press("Enter");
  await evalPage($(".sandbox-context button") + ".focus()");
  await press("Enter");
  await wait(() => evalPage($(".context-xray") + ".open"), "keyboard access to Context X-Ray");
  await press("Escape");
  await wait(() => evalPage("!" + $(".context-xray") + ".open"), "closed Context X-Ray");

  const attach = name => evalPage(`(() => {
    const picker = document.querySelector("#attachment-picker");
    const data = new DataTransfer();
    data.items.add(new File(["fixture"], ${JSON.stringify(name)}, { type: "text/plain" }));
    picker.files = data.files;
    picker.dispatchEvent(new Event("change"));
  })()`);
  await type("hold for cancellation");
  await attach("original.txt");
  await press("Enter");
  await wait(() => evalPage("!" + $("#cancel-chat") + ".hidden && !" + $("#stop-context-note") + ".hidden"),
    "context warning before Stop");
  assert.equal(await evalPage($("#cancel-chat") + ".getAttribute('aria-describedby')"), "stop-context-note");
  assert.match(await evalPage($("#stop-context-note") + ".textContent"), /fresh context.*stay in the transcript/);
  await evalPage($("#cancel-chat") + ".click()");
  await wait(() => evalPage($("#chat-state") + ".textContent.includes('next turn starts with fresh context') && " +
    $(".edit-prompt") + "?.disabled === false"), "cancelled turn and ready editor");
  assert(await evalPage($("#stop-context-note") + ".hidden && " +
    "Array.from(document.querySelectorAll('.message.display-only')).some(row => row.textContent.includes('queued follow-up'))"));
  assert.equal(await evalPage($(".edit-prompt") + ".textContent"), "Edit cancelled prompt");
  await type("pending draft");
  await attach("pending.txt");
  await evalPage($(".edit-prompt") + ".click()");
  assert(await evalPage($("#replace-draft-dialog") + ".open && document.activeElement.value === 'cancel'"));
  await press("Escape");
  await wait(() => evalPage("!" + $("#replace-draft-dialog") + ".dataset.pending"), "keep original draft");
  assert.equal(await evalPage($("#prompt") + ".value"), "pending draft");
  assert.equal(await evalPage($("#attachment-previews .filename") + ".textContent"), "pending.txt");
  await evalPage($(".edit-prompt") + ".click()");
  assert(await evalPage($("#replace-draft-dialog") + ".open"));
  await evalPage($("#replace-draft-dialog button[value=replace]") + ".click()");
  await wait(() => evalPage($("#prompt") + ".value === 'hold for cancellation' && document.activeElement.id === 'prompt'"),
    "restored draft and focus after the dialog closes");
  assert.equal(await evalPage($("#prompt") + ".value"), "hold for cancellation");
  assert.equal(await evalPage("document.activeElement.id"), "prompt");
  assert.equal(await evalPage($("#attachment-previews") + ".childElementCount"), 0);
  assert.match(await evalPage($(".composer-notice") + ".textContent"), /Reattach.*original\.txt/);
  await evalPage(`(() => {
    const fetch = window.fetch;
    window.fetch = (path, init) => {
      if (path === "/api/goose/composer") {
        window.sentFiles = JSON.parse(init.body).attachments.map(file => file.name);
        window.fetch = fetch;
      }
      return fetch(path, init);
    };
  })()`);
  await attach("chosen.txt");
  await type("edited cancellation");
  await press("Enter");
  await wait(() => evalPage("window.sentFiles && !" + $("#prompt") + ".value && !" +
    $("#clear-chat") + ".disabled"), "edited send complete");
  assert.deepEqual(await evalPage("window.sentFiles"), ["chosen.txt"]);
  await type("hold for cancellation");

  const prior = (await get("/api/chat")).session;
  const newChat = $("#new-chat-dialog");
  const openNewChat = () => evalPage($("#clear-chat") + ".click()");
  const cancelFocused = () => evalPage(newChat + ".open && document.activeElement.value === 'cancel'");
  const waitReturned = () => wait(() => evalPage("!" + newChat + ".open && document.activeElement.id === 'clear-chat'"),
    "New chat dismissal and restored focus");
  await openNewChat();
  assert(await cancelFocused());
  assert.match(await evalPage($("#new-chat-title") + ".textContent"), /^Start a new chat\?$/);
  assert.match(await evalPage($("#new-chat-description") + ".textContent"), /History/);
  await press("Tab");
  assert.equal(await evalPage("document.activeElement.value"), "start");
  await press("Escape");
  await waitReturned();
  assert.equal((await get("/api/chat")).session, prior);
  await openNewChat();
  assert(await cancelFocused());
  await press("Enter");
  await waitReturned();
  assert.equal((await get("/api/chat")).session, prior);
  assert.equal(await evalPage($("#prompt") + ".value"), "hold for cancellation");
  await openNewChat();
  await press("Tab");
  await press("Enter");
  await wait(async () => {
    const chat = await get("/api/chat");
    return chat.session && chat.session !== prior && chat.state === "ready" &&
      await evalPage("document.activeElement.id === 'prompt'");
  }, "confirmed new chat with composer focus");
  const saved = await get("/api/goose/history/detail?id=" + prior);
  assert(saved.messages.some(message => message.text === "hold for cancellation" && message.status === "cancelled"));

  const historyRow = $(`#history-list [data-chat=${JSON.stringify(prior)}]`);
  const historyDetailCleared = `${$("#history-detail")}.hidden && ${$("#saved-messages")}.childNodes.length === 0 &&
    ${$("#history-page")}.childNodes.length === 0 && !${$("#saved-title")}.textContent &&
    !${$("#saved-model")}.textContent && ${$("#resume-chat")}.disabled && ${$("#delete-chat")}.disabled`;
  const openHistoryList = async () => {
    await evalPage(`${$("#open-history")}.click()`);
    await wait(() => evalPage(`${$("#history")}.open && !!${historyRow}`), "saved chat in History");
  };
  const selectHistoryChat = async () => {
    await evalPage(`${historyRow}.click()`);
    await wait(() => evalPage(`!${$("#history-detail")}.hidden && document.activeElement.id === 'saved-title' &&
      ${$("#saved-messages")}.textContent.includes('hold for cancellation')`), "saved transcript and title focus");
  };
  const waitForHistoryClose = () => wait(() => evalPage(`!${$("#history")}.open &&
    document.activeElement.id === 'open-history' && ${$("#history-list")}.childNodes.length === 0 &&
    ${historyDetailCleared}`), "closed History with cleared content and restored focus");

  const activeSession = (await get("/api/chat")).session;
  await attach("unsent.txt");
  await openHistoryList();
  await selectHistoryChat();
  await evalPage("window.confirm = message => { window.switchQuestion = message; return false; }");
  await evalPage(`${$("#resume-chat")}.click()`);
  assert.match(await evalPage("window.switchQuestion"), /Discard.*unsent/);
  assert.equal((await get("/api/chat")).session, activeSession);
  assert.equal(await evalPage($("#attachment-previews .filename") + ".textContent"), "unsent.txt");
  await evalPage(`${$("#close-history")}.click()`);
  await waitForHistoryClose();
  await openHistoryList();
  await selectHistoryChat();

  // Hold the next detail body until History closes and reopens without a selection.
  await evalPage(`(() => {
    const fetch = window.fetch;
    window.fetch = async (...args) => {
      if (!args[0].startsWith('/api/goose/history/detail?')) return fetch(...args);
      window.fetch = fetch;
      const response = await fetch(...args);
      const detail = await response.json();
      response.json = () => new Promise(resolve => {
        window.releaseHistoryDetail = () => {
          delete window.releaseHistoryDetail;
          resolve(detail);
          return new Promise(done => setTimeout(done, 0));
        };
      });
      return response;
    };
  })()`);
  await evalPage(`${historyRow}.click()`);
  await wait(() => evalPage("typeof window.releaseHistoryDetail === 'function'"), "held History detail response");
  await press("Escape");
  await waitForHistoryClose();
  await openHistoryList();
  await evalPage("window.releaseHistoryDetail()");
  assert(await evalPage(`${historyDetailCleared} && ${historyRow}.getAttribute('aria-pressed') === 'false'`),
    "a detail response from the closed History must not select a chat in the reopened dialog");
  await selectHistoryChat();

  // Re-enter with delayed provider defaults, then simulate a same-ID provider collision.
  await page.send("Page.enable");
  await page.send("Page.addScriptToEvaluateOnNewDocument", { source: `(() => {
    const original = window.fetch;
    const local = "brilliance-radiance";
    const id = "c".repeat(32);
    let chat = { revision: 100000, state: "idle", busy: false, messages: [], tools: [] };
    window.approval = (title, input = "{}") => {
      chat = { ...chat, revision: chat.revision + 1, busy: true,
        tools: [{ id: "test", title, input, permission: { id: "ask", workspace: "fixture",
          options: [{ id: "allow", label: "Allow once" }, { id: "deny", label: "Deny" }] } }] };
    };
    const calls = window.policyCalls = { prompts: 0, changes: 0, binds: [] };
    document.addEventListener("brilliance:status", event => { event.detail.models = ["fixture"]; });
    window.fetch = async (path, options = {}) => {
      if (path === "/api/goose/defaults") {
        await new Promise(resolve => { window.releaseDefaults = resolve; });
        return Response.json({ provider: local, model: "", local: true });
      }
      if (path === "/api/chat" || path.startsWith("/api/chat?")) return Response.json(chat);
      if (path === "/api/chat/session") {
        calls.binds.push(JSON.parse(options.body));
        chat = { ...chat, revision: chat.revision + 1, session: id, state: "ready", provider: "fixture",
          local: false, model: "fixture", mode: "chat", generation: 0, attachment_types: ["text"] };
        return Response.json({ ok: true, session: id });
      }
      if (path === "/api/chat/prompt" || path === "/api/goose/composer") {
        calls.prompts++;
        return Response.json({ ok: true });
      }
      if (path === "/api/goose/chat-models" && !options.body) {
        return Response.json({ providers: [{ id: "fixture", label: "Fixture", models: [] }] });
      }
      if (path === "/api/goose/chat-models" || path === "/api/chat/mode") {
        const body = JSON.parse(options.body);
        calls.changes++;
        chat = { ...chat, operating: true, revision: chat.revision + 1 };
        await new Promise(resolve => { window.finishChange = resolve; });
        delete window.finishChange;
        chat = { ...chat, operating: false, revision: chat.revision + 1,
          ...(body.mode ? { mode: body.mode } : { model: body.model, effort: "high" }) };
        options.signal?.throwIfAborted();
        return Response.json(chat);
      }
      return original(path, options);
    };
  })()` });
  await page.send("Page.reload");
  await wait(() => evalPage("!!window.releaseDefaults && !!document.getElementById('send')")
    .catch(() => false), "delayed defaults");
  await evalPage("document.dispatchEvent(new CustomEvent('brilliance:status', {detail:{models:['fixture']}}))");
  assert(await evalPage($("#send") + ".disabled"));
  await evalPage("window.releaseDefaults()");
  await wait(() => evalPage("!" + $("#send") + ".disabled"), "confirmed local default");
  await type("private draft");
  await evalPage(`(() => {
    const data = new DataTransfer();
    data.items.add(new File(["private"], "draft.txt", { type: "text/plain" }));
    const picker = ${$("#attachment-picker")};
    picker.files = data.files;
    picker.dispatchEvent(new Event("change"));
    ${$("#send")}.click();
  })()`);
  await wait(() => evalPage($("#chat-error") + ".textContent.includes('could not confirm')"), "rejected collision");
  assert.equal(await evalPage($("#prompt") + ".value"), "private draft");
  assert.match(await evalPage($("#attachment-previews") + ".textContent"), /draft\.txt/);
  assert.equal(await evalPage("policyCalls.prompts"), 0);
  assert.deepEqual(await evalPage("policyCalls.binds.map(({provider,model,local}) => [provider,model,local])"),
    [["brilliance-radiance", "fixture", true]]);

  await evalPage(`(() => { const mode = ${$("#chat-mode")}; mode.value = "agent";
    mode.dispatchEvent(new Event("change")); })()`);
  await wait(() => evalPage("!!window.finishChange"), "pending mode");
  await delay(12_200);
  assert(await evalPage($("#chat-mode") + ".disabled && " + $("#send") + ".disabled"));
  await evalPage("window.finishChange()");
  await wait(() => evalPage(`!${$("#chat-mode")}.disabled && ${$("#chat-mode")}.value === 'agent'`), "applied mode");
  await evalPage($(".sandbox-model-button") + ".click()");
  const apply = $(".sandbox-model-dialog button[type=submit]");
  await wait(() => evalPage("!" + apply + ".disabled"), "loaded provider inventory");
  await evalPage(`(() => { const m = ${$(".sandbox-model-dialog input[name=model]")};
    m.value = "changed"; m.dispatchEvent(new Event("input")); ${apply}.click(); })()`);
  await wait(() => evalPage("!!window.finishChange"), "pending model");
  await delay(12_200);
  assert(await evalPage(apply + ".disabled"));
  await evalPage("window.finishChange()");
  await wait(() => evalPage("!" + $(".sandbox-model-dialog") + ".open"), "reconciled model");
  assert.equal(await evalPage($(".sandbox-model-button") + ".textContent"), "fixture · changed · high");
  assert.equal(await evalPage("policyCalls.changes"), 2);
  assert.equal(await evalPage("policyCalls.prompts"), 0);
  await evalPage("window.approval('first tool')");
  const actions = $(".permission .composer-actions");
  await wait(() => evalPage(actions + "?.textContent.includes('Tool: first tool')"), "approval names the tool");
  assert.equal(await evalPage(actions + ".querySelector('button').textContent"), "Deny");
  assert(await evalPage($("#send") + ".classList.contains('secondary')"));
  await evalPage("window.approval('changed title')");
  await wait(() => evalPage(actions + "?.textContent.includes('Tool: changed title')"), "updated approval identity");
  await evalPage(`(() => {
    const view = document.querySelector(".conversation");
    view.style.maxHeight = "150px";
    window.approval("large arguments", "value\\n".repeat(100));
  })()`);
  await wait(() => evalPage(actions + "?.textContent.includes('Tool: large arguments')"), "tall approval");
  await evalPage($(".conversation") + ".scrollTop = 0");
  await wait(() => evalPage("!" + $("#tool-permissions") + ".hidden"), "offscreen approval shortcut");
  await evalPage($("#tool-permissions button") + ".click()");
  await wait(() => evalPage($("#tool-permissions") + ".hidden"), "hide redundant approval shortcut");
  assert(await evalPage(`(() => {
    const view = ${$(".conversation")}.getBoundingClientRect();
    const buttons = ${actions}.getBoundingClientRect();
    return buttons.top >= view.top && buttons.bottom <= view.bottom && document.activeElement === ${actions}.querySelector("button");
  })()`), "Deny should have focus and the full approval row should be visible");
} finally {
  page?.close();
  if (control) await Promise.race([control.send("Browser.close").catch(() => {}), exited]);
  control?.close();
  if (control) await exited;
}
