// Click races from the 0.4.4 Desktop review, driven in headless Chromium (dashboard_races_test.py).
// The page's fetch is wrapped so a chosen API reply can be held, failed or replaced.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const [chrome, url, profile, firstChat, secondChat, only] = process.argv.slice(2);
// Every step starts from its own page state, so one can run alone (dashboard_races_test.py's
// DASHBOARD_RACE_STEPS), for example to show each one fails on the code before the fix.
const steps = new Set((only || "scan,estimate,history,sandbox,view").split(","));
const browser = spawn(chrome, [
  "--headless", "--disable-gpu", "--disable-gpu-compositing", "--disable-software-rasterizer",
  "--disable-crash-reporter", "--disable-background-networking", "--disable-component-update",
  "--disable-sync", "--no-first-run", "--no-default-browser-check", "--remote-debugging-port=0",
  "--window-size=1220,900", "--user-data-dir=" + profile, url,
], { windowsHide: true, stdio: "ignore" });
const exited = once(browser, "exit");

async function wait(check, label, timeout = 9_000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    const value = await check();
    if (value) return value;
    await delay(40);
  }
  throw new Error("Timed out waiting for " + label);
}

async function connect(address) {
  const socket = new WebSocket(address);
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
  const go = async (hash, view) => {
    await evalPage("location.hash = " + JSON.stringify(hash));
    await wait(() => evalPage("!" + $("#" + view) + ".hidden"), view + " page");
  };
  const held = (pattern) => evalPage("window.__waiting(" + JSON.stringify(pattern) + ")");
  const hold = (pattern) => evalPage("window.__hold(" + JSON.stringify(pattern) + ")");
  const release = (pattern, fail = false) =>
    evalPage("window.__release(" + JSON.stringify(pattern) + ", " + fail + ")");

  await page.send("Emulation.setFocusEmulationEnabled", { enabled: true });
  await wait(() => evalPage("document.readyState === 'complete' && Boolean(" + $("#scan-settings-open") + ")"),
    "Dashboard");
  await evalPage(`(() => {
    const real = window.fetch.bind(window);
    const holds = new Map();
    window.__log = [];
    window.__chat = null;
    window.__hold = (pattern) => holds.set(pattern, []);
    window.__waiting = (pattern) => holds.get(pattern)?.length || 0;
    window.__release = (pattern, fail) => {
      const waiting = holds.get(pattern) || [];
      holds.delete(pattern);
      for (const resume of waiting) resume(fail);
      return waiting.length;
    };
    window.fetch = async (input, init = {}) => {
      const address = typeof input === "string" ? input : input.url;
      window.__log.push({ address, method: init.method || "GET", body: init.body || null, at: performance.now() });
      for (const [pattern, waiting] of holds) {
        if (new RegExp(pattern).test(address)) {
          if (await new Promise((resume) => waiting.push(resume))) throw new TypeError("Failed to fetch");
          break;
        }
      }
      if (window.__chat && address.startsWith("/api/chat?")) return window.__chat(await real(input, init));
      return real(input, init);
    };
  })()`);

  if (steps.has("scan")) {
    // 1. Detect local models, then Sandbox, before the preference and catalog reads return.
    //    Live defect: the scan dialog opened over #chat 29 ms after the click.
    await go("#models", "models");
    await hold("^/api/preferences$");
    await evalPage($("#scan-settings-open") + ".click()");
    await wait(async () => await held("^/api/preferences$") === 1, "held scan preference read");
    await go("#chat", "chat");
    await release("^/api/preferences$");
    await wait(() => evalPage("!" + $("#scan-settings-open") + ".disabled"), "scan opener settles");
    await delay(150);
    assert.equal(await evalPage($("#scan-settings") + ".open"), false, "Scan settings opened over Sandbox");
    assert.equal(await evalPage("location.hash"), "#chat");
    // Staying on Local Models still opens it, and closing returns focus to the opener.
    await go("#models", "models");
    await evalPage($("#scan-settings-open") + ".click()");
    await wait(() => evalPage($("#scan-settings") + ".open"), "Scan settings on Local Models");
    await evalPage($("#scan-settings") + ".close()");
    await wait(() => evalPage("document.activeElement.id === 'scan-settings-open'"), "focus back on the opener");
  }

  if (steps.has("estimate")) {
    // 2. A finished, then a pending, memory estimate survives engine-port and API-mode edits.
    await evalPage($('[data-filter="all"]') + ".click()");
    await wait(() => evalPage("Boolean(" + $('#model-list [data-profile="tiny"]') + ")"), "tiny profile row");
    await evalPage($('#model-list [data-profile="tiny"]') + ".click()");
    await evalPage(`(() => { const buses = ${$("#buses")}; buses.value = "3";
      buses.dispatchEvent(new Event("input", { bubbles: true })); })()`);
    const estimateShown = "!" + $("#estimate-figures") + ".hidden && " +
      $("#estimate-summary") + ".textContent.includes('weights pool')";
    const edit = (selector, value) => evalPage(`(() => { const field = ${$(selector)};
      if (field.type === "checkbox") field.checked = ${JSON.stringify(Boolean(value))}; else field.value = ${JSON.stringify(String(value))};
      field.dispatchEvent(new Event("input", { bubbles: true }));
      field.dispatchEvent(new Event("change", { bubbles: true })); })()`);
    await wait(() => evalPage("!" + $("#estimate-memory") + ".disabled"), "estimate available",
    ).catch(async (error) => { throw new Error(error.message + ": " + await evalPage($("#estimate-status") + ".textContent")); });
    await evalPage($("#estimate-memory") + ".click()");
    await wait(() => evalPage(estimateShown), "first estimate")
      .catch(async (error) => { throw new Error(error.message + ": " + await evalPage($("#estimate-status") + ".textContent")); });
    await edit("#engine-port", "");
    await edit("#engine-port", "8011");
    await edit("#api-mode", true);
    await edit("#api-mode", false);
    await delay(100);
    assert(await evalPage(estimateShown), "a launch-only edit discarded the finished estimate");
    await edit("#context", "16384");
    await wait(() => evalPage($("#estimate-figures") + ".hidden"), "a context edit still clears the estimate");
    await wait(() => evalPage("!" + $("#estimate-memory") + ".disabled"), "estimate available again");
    await hold("^/api/model-memory-estimate$");
    await evalPage($("#estimate-memory") + ".click()");
    await wait(async () => await held("^/api/model-memory-estimate$") === 1, "held estimate request");
    await edit("#engine-port", "");
    await edit("#api-mode", true);
    await release("^/api/model-memory-estimate$");
    await wait(() => evalPage(estimateShown), "pending estimate kept across launch-only edits");
    assert.match(await evalPage($("#estimate-status") + ".textContent"), /16,384 context tokens/);
    await edit("#api-mode", false);
  }

  if (steps.has("history")) {
    // 3. History: while the second chat's detail loads (and after it fails), nothing targets the first.
    await go("#chat", "chat");
    await evalPage($("#open-history") + ".click()");
    const row = (chat) => $(`#history-list [data-chat="${chat}"]`);
    await wait(() => evalPage(`Boolean(${row(firstChat)} && ${row(secondChat)})`), "saved chat rows");
    await evalPage(row(firstChat) + ".click()");
    await wait(() => evalPage("!" + $("#history-detail") + ".hidden && " + $("#saved-title") +
      ".textContent === 'Race chat 1'"), "first chat detail");
    assert.equal(await evalPage($("#rename-saved-chat") + ".disabled"), false);
    await evalPage($("#delete-chat") + ".click()");
    assert.equal(await evalPage($("#delete-chat") + ".textContent"), "Confirm delete");
    const detail = "^/api/goose/history/detail\\?id=" + secondChat;
    await hold(detail);
    await evalPage(row(secondChat) + ".click()");
    await wait(async () => await held(detail) === 1, "held second detail");
    const inert = async (label) => {
      const state = await evalPage(`({
        hidden: ${$("#history-detail")}.hidden, title: ${$("#saved-title")}.textContent,
        resume: ${$("#resume-chat")}.disabled, remove: ${$("#delete-chat")}.disabled,
        removeText: ${$("#delete-chat")}.textContent, rename: ${$("#rename-saved-chat")}.disabled,
        exported: ${$("#export-saved-chat")}.disabled, first: ${row(firstChat)}.getAttribute("aria-pressed"),
        second: ${row(secondChat)}.getAttribute("aria-pressed") })`);
      assert.deepEqual(state, { hidden: true, title: "", resume: true, remove: true, removeText: "Delete chat",
        rename: true, exported: true, first: "false", second: "true" }, label);
    };
    await inert("the first chat stayed actionable while the second loaded");
    // A click that lands now must not send the first chat's ID anywhere.
    const before = await evalPage("window.__log.length");
    await evalPage($("#resume-chat") + ".click();" + $("#delete-chat") + ".click();" +
      $("#export-saved-chat") + ".click();" + $("#rename-saved-chat") + ".click()");
    await delay(150);
    const sent = await evalPage(`window.__log.slice(${before}).filter(({ address, body }) =>
      (address + (body || "")).includes(${JSON.stringify(firstChat)})).map(({ address }) => address)`);
    assert.deepEqual(sent, [], "an action reached the previously shown chat");
    assert.equal(await evalPage($("#history-transfer") + ".open || " + $("#history-rename") + ".open"), false);
    await release(detail, true);
    await wait(() => evalPage($("#history-status") + ".classList.contains('error')"), "failed detail reported");
    await inert("the first chat became actionable again after the second failed to load");
    await evalPage(row(secondChat) + ".click()");
    await wait(() => evalPage($("#saved-title") + ".textContent === 'Race chat 2'"), "second chat detail");
    assert.equal(await evalPage($("#rename-saved-chat") + ".disabled"), false);
    await evalPage($("#close-history") + ".click()");
    await wait(() => evalPage("!" + $("#history") + ".open"), "History closed");
  }

  if (steps.has("sandbox")) {
    // 4. A reply streaming while Sandbox is hidden: state stays current, painting waits, polling slows.
    await evalPage(`(() => {
      let tick = 0;
      window.__chat = async (response) => {
        const real = response.status === 204 ? null : await response.json().catch(() => null);
        tick += 1;
        const chat = { ...(real || {}), revision: "race-" + tick, session: "race-session", state: "ready",
          busy: true, model: real?.model || "", generation: 0, error: "",
          messages: [{ id: "race-u", role: "user", text: "Stream please" },
                     { id: "race-g", role: "goose", text: "Streaming token " + tick, literal: true }] };
        window.__chatTick = tick;
        return new Response(JSON.stringify(chat), { headers: { "Content-Type": "application/json" } });
      };
    })()`);
    const streamed = `${$('#chat [data-sandbox-message="race-g"]')}?.closest("article")
      ?.querySelector(".message-text")?.textContent || ""`;
    await wait(async () => (await evalPage(streamed)).startsWith("Streaming token"), "streamed reply on Sandbox");
    await go("#models", "models");
    await delay(300);
    const hidden = await evalPage(`({ text: ${streamed}, tick: window.__chatTick, stop: ${$("#cancel-chat")}?.hidden,
      log: window.__log.length })`);
    await delay(2_300);
    const later = await evalPage(`({ text: ${streamed}, tick: window.__chatTick, stop: ${$("#cancel-chat")}?.hidden,
      polls: window.__log.slice(${hidden.log}).filter(({ address }) => address.startsWith("/api/chat?")).length })`);
    assert(later.tick > hidden.tick, "hidden Sandbox stopped refreshing chat state");
    assert(later.polls <= 4, `hidden Sandbox polled ${later.polls} times in 2.3 s`);
    assert.equal(later.text, hidden.text, "hidden Sandbox repainted the transcript");
    assert.equal(later.stop, false, "Stop must stay current while Sandbox is hidden");
    await go("#chat", "chat");
    await wait(async () => (await evalPage(streamed)) === "Streaming token " + await evalPage("window.__chatTick") ||
      (await evalPage(streamed)) !== later.text, "transcript catches up on return");
    await evalPage("window.__chat = null");
  }

  if (steps.has("view")) {
    // 5. A navigation burst writes the view once, after it settles. Runs last: it sets the saved view.
    await delay(600);
    const start = await evalPage("window.__log.length");
    await evalPage(`(async () => {
      for (const hash of ["#models", "#recipes", "#chat", "#models", "#chat", "#recipes", "#models", "#recipes"]) {
        location.hash = hash;
        await new Promise((resolve) => setTimeout(resolve, 25));
      }
    })()`);
    await delay(1_000);
    const writes = await evalPage(`window.__log.slice(${start})
      .filter(({ address, method }) => address === "/api/preferences/view" && method === "POST")
      .map(({ body }) => { const { view, sequence, client } = JSON.parse(body);
        return { view, sequence, client: typeof client === "string" && client.length > 0 }; })`);
    for (const write of writes) {
      assert.equal(write.client, true);
      delete write.client;
    }
    console.log(JSON.stringify({ view_writes: writes.map(({ view, sequence }) => ({ view, sequence })) }));
  }
  if (!steps.has("view")) console.log(JSON.stringify({ view_writes: null }));
} finally {
  page?.close();
  if (control) await Promise.race([control.send("Browser.close").catch(() => {}), exited]);
  control?.close();
  if (control) await exited;
}
