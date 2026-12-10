import assert from "node:assert/strict";
import { once } from "node:events";
import { readFile, rename, unlink, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

export async function wait(read, label, timeout = 20_000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    const value = await read();
    if (value) return value;
    await delay(100);
  }
  throw new Error("Timed out waiting for " + label);
}

export async function connect(debugPort, appPort) {
  const state = process.env.BRILLIANCE_D4_TEST_STATE;
  if (state) {
    const request = join(state, "uat-devtools-request");
    const response = join(state, "uat-devtools-result");
    const temp = join(state, "uat-devtools-node-temp");
    const controller = {
      close() {},
      async send(method, params = {}) {
        const json = JSON.stringify(params).replace(/[^\x00-\x7f]/g, unit =>
          "\\u" + unit.charCodeAt(0).toString(16).padStart(4, "0"));
        await writeFile(temp, method + "\n" + json + "\n", "ascii");
        await rename(temp, request);
        const raw = await wait(() => readFile(response, "utf8").catch(() => ""), method, 120_000);
        await unlink(response);
        const reply = JSON.parse(raw);
        if (reply.uatError) throw new Error(method + " failed in WebView2: " + reply.uatError);
        return reply;
      },
    };
    return controls(controller);
  }
  const origin = "http://127.0.0.1:" + appPort + "/";
  let targets = [];
  const target = await wait(async () => {
    const response = await fetch("http://127.0.0.1:" + debugPort + "/json/list").catch(() => null);
    if (!response?.ok) return null;
    targets = (await response.json()).map(page => ({ type: page.type, url: page.url,
      webSocketDebuggerUrl: page.webSocketDebuggerUrl }));
    return targets.find(page => page.type === "page" && page.url.startsWith(origin));
  }, "packaged WebView2 target").catch(error => {
    throw new Error(error.message + " on CDP port " + debugPort + ", expected " + origin
      + ", targets " + JSON.stringify(targets.map(({ type, url }) => ({ type, url }))));
  });

  const wire = new WebSocket(target.webSocketDebuggerUrl);
  const pending = new Map();
  let next = 0;
  wire.addEventListener("message", ({ data }) => {
    const { id, result, error } = JSON.parse(data);
    const reply = pending.get(id);
    if (!reply) return;
    pending.delete(id);
    if (error) reply.reject(new Error(error.message));
    else reply.resolve(result);
  });
  wire.addEventListener("close", () => {
    for (const reply of pending.values()) reply.reject(new Error("WebView2 CDP disconnected"));
    pending.clear();
  });
  await once(wire, "open");

  function send(method, params = {}) {
    const id = ++next;
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      wire.send(JSON.stringify({ id, method, params }));
    });
  }

  return controls({ send, close: () => wire.close() });
}

function controls({ send, close }) {
  async function run(fn, ...args) {
    const expression = "(" + fn.toString() + ")(..." + JSON.stringify(args) + ")";
    const reply = await send("Runtime.evaluate", {
      expression, returnByValue: true, awaitPromise: true, userGesture: true,
    });
    if (reply.exceptionDetails) {
      throw new Error(reply.exceptionDetails.exception?.description || reply.exceptionDetails.text);
    }
    return reply.result.value;
  }

  return {
    send, run, close,
    click: selector => run(s => document.querySelector(s).click(), selector),
    visible: selector => run(s => !!document.querySelector(s)?.getClientRects().length, selector),
    ready: selector => run(s => {
      const node = document.querySelector(s);
      return !!node?.getClientRects().length && !node.disabled;
    }, selector),
    text: selector => run(s => document.querySelector(s)?.innerText, selector),
    fill: (selector, value) => run((s, v) => {
      const element = document.querySelector(s);
      element.value = v;
      element.dispatchEvent(new Event("input", { bubbles: true }));
      element.dispatchEvent(new Event("change", { bubbles: true }));
    }, selector, value),
    api: (path, data) => run(async (p, body) => {
      const response = await fetch("/api/" + p, {
        headers: { "X-Brilliance-Dashboard": "1", "Content-Type": "application/json" },
        ...(body === null ? {} : { method: "POST", body: JSON.stringify(body) }),
      });
      return { status: response.status, body: await response.json() };
    }, path, data ?? null),
    key: async key => {
      await send("Emulation.setFocusEmulationEnabled", { enabled: true });
      const windowsVirtualKeyCode = { Enter: 13, Tab: 9, Escape: 27, ArrowDown: 40 }[key];
      for (const type of ["rawKeyDown", "keyUp"]) {
        await send("Input.dispatchKeyEvent", { type, key, code: key, windowsVirtualKeyCode });
      }
    },
    screenshot: async path => {
      const { data } = await send("Page.captureScreenshot", { format: "png" });
      await writeFile(path, Buffer.from(data, "base64"));
    },
    fit: async selector => {
      const dimensions = await run(s => {
        const node = document.querySelector(s);
        const rect = node.getBoundingClientRect();
        return { viewport: innerWidth, left: rect.left, right: rect.right,
          top: rect.top, bottom: rect.bottom, height: innerHeight,
          client: node.clientWidth, scroll: node.scrollWidth };
      }, selector);
      assert.ok(dimensions.left >= -1 && dimensions.right <= dimensions.viewport + 1
        && dimensions.top >= -1 && dimensions.bottom <= dimensions.height + 1
        && dimensions.scroll <= dimensions.client + 1, JSON.stringify(dimensions));
      return dimensions;
    },
  };
}

export async function arm(label, exercise) {
  try {
    const evidence = await exercise();
    console.log("RESULT " + label + " pass " + JSON.stringify(evidence ?? {}));
  } catch (error) {
    console.log("RESULT " + label + " fail");
    throw error;
  }
}
