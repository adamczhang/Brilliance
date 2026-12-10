import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const [chrome, url, profile, mode] = process.argv.slice(2);
const browser = spawn(chrome, [
  "--headless", "--disable-gpu", "--disable-background-networking",
  "--disable-component-update", "--disable-sync", "--no-first-run",
  "--remote-debugging-port=0", "--user-data-dir=" + profile, url,
], { windowsHide: true, stdio: "ignore" });
const exited = once(browser, "exit");

async function wait(check, label) {
  const deadline = Date.now() + 12_000;
  while (Date.now() < deadline) {
    const value = await check();
    if (value) return value;
    await delay(50);
  }
  throw new Error("Timed out waiting for " + label);
}

async function connect(url) {
  const socket = new WebSocket(url);
  await once(socket, "open");
  let serial = 0;
  const events = [];
  socket.addEventListener("message", ({ data }) => {
    const event = JSON.parse(data);
    if (event.method) events.push(event);
  });
  return {
    events,
    close: () => socket.close(),
    send(method, params = {}) {
      const id = ++serial;
      return new Promise((resolve, reject) => {
        const expiry = setTimeout(() => {
          socket.removeEventListener("message", receive);
          reject(new Error("CDP timed out on " + method));
        }, 5000);
        const receive = ({ data }) => {
          const reply = JSON.parse(data);
          if (reply.id !== id) return;
          clearTimeout(expiry);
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
  const active = await wait(() => readFile(join(profile, "DevToolsActivePort"), "utf8").catch(() => ""), "Chromium");
  const [port, browserPath] = active.trim().split(/\r?\n/);
  const host = "127.0.0.1:" + port;
  control = await connect("ws://" + host + browserPath);
  const target = await wait(async () =>
    (await (await fetch("http://" + host + "/json/list")).json()).find((item) => item.url === url), url);
  page = await connect(target.webSocketDebuggerUrl);
  await page.send("Page.enable");

  async function evaluate(expression) {
    const { result, exceptionDetails } = await page.send("Runtime.evaluate", {
      expression, returnByValue: true, awaitPromise: true,
    });
    assert.equal(exceptionDetails, undefined, exceptionDetails?.exception?.description || exceptionDetails?.text);
    return result.value;
  }

  const panel = "#goose-default-extensions";
  const form = panel + " form";
  const dialog = ".goose-extension-review";
  const open = () => evaluate("Boolean(document.querySelector('.goose-extension-review[open]'))");
  const click = (selector) => evaluate("document.querySelector(" + JSON.stringify(selector) + ").click()");
  const button = (name, region = panel) => evaluate(
    "Array.from(document.querySelectorAll(" + JSON.stringify(region + " button") + ")).find(" +
    "b => b.textContent === " + JSON.stringify(name) + ").click()");
  const fill = (label, value) => evaluate(
    "Array.from(document.querySelectorAll(" + JSON.stringify(form + " label") + ")).find(" +
    "l => l.firstChild.textContent === " + JSON.stringify(label) + ").querySelector('input').value = " +
    JSON.stringify(value) + ", true");
  const password = form + ' input[type="password"]';
  await wait(() => evaluate(`(() => {
    const settings = document.querySelector("#goose-settings");
    if (!settings?.open) document.querySelector("#open-goose-settings")?.click();
    return settings?.open;
  })()`), "dashboard settings dialog");
  try {
    await wait(() => evaluate("Boolean(document.querySelector('#goose-default-extensions summary'))"), "Goose settings");
  } catch (error) {
    const status = await evaluate("document.querySelector('#goose-settings-status').textContent");
    throw new Error(error.message + ": " + status);
  }
  await click(panel + " summary");
  await button("Add an MCP extension");
  await fill("Extension name", "Browser extension fixture");
  await fill("Executable", "fixture-python.exe");
  await button("Add argument");
  await fill("Argument", "mcp_fixture.py");

  const nativeDialog = () => page.events.find(({ method }) => method === "Page.javascriptDialogOpening");
  if (mode === "baseline") {
    await evaluate("setTimeout(() => document.querySelector(" + JSON.stringify(form) + ").requestSubmit(), 0), true");
    const confirmation = await wait(nativeDialog, "blocking native confirmation before submit");
    assert.equal(confirmation.params.type, "confirm");
    assert.match(confirmation.params.message, /Runs fixture-python\.exe/);
    await page.send("Page.handleJavaScriptDialog", { accept: false });
    await wait(() => evaluate("!document.querySelector('#goose-structured-settings').inert"), "dismissed confirmation");
    console.log("RESULT extension-save-baseline-headless pass JavaScript confirmation blocks until dismissed");
  } else {
    await button("Add environment key");
    await fill("Key name", "FIXTURE_EXTENSION_INPUT");
    const sample = "synthetic-extension-field";
    await fill("New secret value", sample);
    await click(form + " [type=submit]");
    await wait(open, "in-page review");
    const review = await evaluate("document.querySelector('.goose-extension-review').textContent");
    assert.match(review, /Runs fixture-python\.exe/);
    assert.match(review, /FIXTURE_EXTENSION_INPUT/);
    assert(!review.includes(sample));
    assert.equal(await evaluate("document.querySelector('.goose-extension-review').contains(document.activeElement)"), true);
    await button("Back", dialog);
    await wait(async () => !await open(), "return to form");
    assert.equal(await evaluate("Boolean(document.querySelector(" + JSON.stringify(password) + ").value)"), true);
    // The mock ACP fixture accepts the synthetic value. Check that the
    // password is cleared at dispatch and omitted from the rendered inventory.
    await evaluate(`(() => {
      const original = window.fetch;
      window.fetch = (...args) => {
        if (args[0] === "/api/goose/settings" && args[1]?.method === "POST") {
          window.extensionProof = { dispatched: JSON.parse(args[1].body).env[0].value.length > 0,
            cleared: !document.querySelector(${JSON.stringify(password)}).value };
        }
        return original(...args);
      };
    })()`);
    await click(form + " [type=submit]");
    await wait(open, "second review");
    await button("Confirm save", dialog);
    await wait(() => evaluate("Array.from(document.querySelectorAll('#goose-default-extensions article')).some(" +
      "row => row.textContent.includes('Browser extension fixture'))"), "persisted extension");
    assert.deepEqual(await evaluate("window.extensionProof"), { dispatched: true, cleared: true });
    assert.equal(await evaluate("document.body.innerText.includes(" + JSON.stringify(sample) + ")"), false);
    assert.equal(nativeDialog(), undefined);
    await evaluate("Array.from(document.querySelectorAll('#goose-default-extensions article')).find(" +
      "row => row.textContent.includes('Browser extension fixture')).querySelector('button').click()");
    assert.equal(await evaluate("document.querySelector(" + JSON.stringify(password) + ").value.length"), 0);
    console.log("RESULT extension-save-headless pass review, persistence and write-only secret field");

    const providers = "#goose-custom-providers";
    await click(providers + " summary");
    await button("Add a custom provider", providers);
    const newPassword = providers + ' form input[type="password"]';
    assert.deepEqual(await evaluate(`(() => {
      const field = document.querySelector(${JSON.stringify(newPassword)});
      return { required: field?.required, blank: field?.value === "" };
    })()`), { required: true, blank: true });
    console.log("RESULT custom-provider-setup-headless pass manual fields and empty masked key input");
  }
} finally {
  page?.close();
  if (control) await Promise.race([control.send("Browser.close").catch(() => {}), exited]);
  control?.close();
  if (control) await exited;
}
