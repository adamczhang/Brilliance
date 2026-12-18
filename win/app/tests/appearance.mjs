import assert from "node:assert/strict";
import { mkdir, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const [debugPort, appPort, output] = process.argv.slice(2);
await mkdir(output, { recursive: true });

async function wait(check) {
  const deadline = Date.now() + 20_000;
  do {
    try {
      const result = await check();
      if (result) return result;
    } catch (error) {
      if (Date.now() >= deadline) throw error;
    }
    await delay(100);
  } while (Date.now() < deadline);
  throw new Error("Timed out waiting for the Desktop renderer.");
}

const page = await wait(async () => {
  const tabs = await fetch(`http://127.0.0.1:${debugPort}/json/list`).then((r) => r.json());
  return tabs.find((tab) => tab.type === "page" && tab.url.startsWith(`http://127.0.0.1:${appPort}/`));
});
const wire = new WebSocket(page.webSocketDebuggerUrl);
const pending = new Map();
let next = 0;
await new Promise((resolve, reject) => {
  wire.addEventListener("open", resolve, { once: true });
  wire.addEventListener("error", reject, { once: true });
});
wire.addEventListener("message", (event) => {
  const { id, result, error } = JSON.parse(event.data);
  const entry = pending.get(id);
  if (!entry) return;
  pending.delete(id);
  if (error) entry.reject(new Error(error.message));
  else entry.resolve(result);
});

function call(method, params = {}) {
  const id = ++next;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    wire.send(JSON.stringify({ id, method, params }));
  });
}

async function evaluate(expression) {
  const { result, exceptionDetails } = await call("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
  if (exceptionDetails) throw new Error(exceptionDetails.exception?.description || exceptionDetails.text);
  return result.value;
}

function checkContrast(selector) {
  function rgb(css) {
    const numbers = css.match(/[\d.]+/g)?.map(Number);
    if (!numbers || numbers.length < 3) throw new Error(`Unsupported computed color ${css}`);
    return [numbers[0], numbers[1], numbers[2], numbers[3] ?? 1];
  }
  function over([r, g, b, a], background) {
    return [r, g, b].map((x, i) => x * a + background[i] * (1 - a));
  }
  function luminance(c) {
    return c.map((x) => x / 255).map((x) => x <= .04045 ? x / 12.92 : ((x + .055) / 1.055) ** 2.4)
      .reduce((value, x, i) => value + x * [.2126, .7152, .0722][i], 0);
  }
  const failures = [];
  let tested = 0;
  const root = document.querySelector(selector);
  for (const element of [root, ...root.querySelectorAll("*")]) {
    if (!element.checkVisibility({ visibilityProperty: true }) || element.closest(":disabled, [aria-hidden=true]")) continue;
    const isInput = element.matches("input:not([type=checkbox]):not([type=radio]), textarea");
    const directText = [...element.childNodes].some((node) => node.nodeType === Node.TEXT_NODE && node.textContent.trim());
    const value = isInput && (element.value || element.placeholder);
    if (!directText && !value && !element.matches("select")) continue;
    const style = getComputedStyle(element, isInput && !element.value ? "::placeholder" : null);
    const ancestors = [];
    for (let node = element; node; node = node.parentElement) {
      ancestors.unshift(getComputedStyle(node).backgroundColor);
    }
    const background = ancestors.reduce((bg, css) => over(rgb(css), bg), [255, 255, 255]);
    const foreground = over(rgb(style.color), background);
    const [light, dark] = [luminance(foreground), luminance(background)].sort((a, b) => b - a);
    const ratio = (light + .05) / (dark + .05);
    const large = parseFloat(style.fontSize) >= 24 ||
      (parseFloat(style.fontSize) >= 18.667 && parseInt(style.fontWeight, 10) >= 700);
    tested++;
    if (ratio < (large ? 3 : 4.5)) failures.push(`${element.id || element.localName} "${(value || element.textContent).trim().slice(0, 45)}": ${ratio.toFixed(2)}`);
  }
  return { failures, tested };
}

async function audit(label, selector) {
  const { failures, tested } = await evaluate(`(${checkContrast.toString()})(${JSON.stringify(selector)})`);
  assert.ok(tested > 0, `${label} had no text to check`);
  assert.deepEqual(failures, [], label);
}

async function auditWordmarks(selector) {
  const auditScope = JSON.stringify(selector);
  const results = await evaluate(`(() => {
    const scope = document.querySelector(${auditScope});
    const titles = [...scope.querySelectorAll('.brand, h1, h2, h3, h4, h5, h6')]
      .filter(node => node.checkVisibility() && /\\bBrilliance\\b/.test(node.textContent));
    return titles.map(node => ({
      text: node.textContent.trim(),
      expected: node.textContent.match(/\\bBrilliance\\b/g).length,
      styles: [...node.querySelectorAll('.brand-word')].map(word => {
        const style = getComputedStyle(word);
        const mark = word.querySelector('[aria-hidden="true"]');
        return word.textContent === 'Brilliance!' && mark?.textContent === '!' &&
          getComputedStyle(mark).color === style.color && style.fontWeight === '700' &&
          parseFloat(style.letterSpacing) < 0 && style.color !== getComputedStyle(word.parentElement).color;
      })
    }));
  })()`);
  for (const { text, expected, styles } of results) {
    assert.deepEqual(styles, Array(expected).fill(true), text);
  }
  return results.length;
}

const click = (selector) => evaluate(`document.querySelector(${JSON.stringify(selector)}).click()`);
const open = (id) => evaluate(`document.getElementById(${JSON.stringify(id)}).showModal()`);
const close = (id) => evaluate(`document.getElementById(${JSON.stringify(id)}).close()`);
const view = (id) => evaluate(`location.hash = ${JSON.stringify(id)}`);

async function changeTheme(value) {
  await close("welcome");
  await click("#open-settings");
  await evaluate(`(() => {const theme = document.querySelector('#theme');
    theme.value = ${JSON.stringify(value)}; theme.dispatchEvent(new Event('change'));})()`);
  await wait(() => evaluate("!document.querySelector('#theme').disabled"));
  assert.equal(await evaluate("(async () => (await (await import('/dashboard.js')).json('/api/preferences')).preferences.theme)()"), value);
  await audit(`${value} settings`, "#settings");
  await close("settings");
}

async function capture(label, selector) {
  const options = { format: "png" };
  if (selector) {
    const rect = await evaluate(`document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect().toJSON()`);
    options.clip = { x: rect.x, y: rect.y, width: rect.width, height: rect.height, scale: 1 };
  }
  const { data } = await call("Page.captureScreenshot", options);
  await writeFile(join(output, `${label}.png`), Buffer.from(data, "base64"));
}

async function auditComposer(theme, width) {
  // The actual companion keeps polling an idle engine during the fixture.
  // Keep those status events from replacing the model while a file decodes.
  await evaluate("(" + (() => {
    window.attachmentStatusFixture = new AbortController();
    document.addEventListener("brilliance:status", (event) => {
      if (!event.detail?.attachmentFixture) event.stopImmediatePropagation();
    }, { capture: true, signal: window.attachmentStatusFixture.signal });
  }).toString() + ")()");
  try {
    await auditAttachmentControls(theme, width);
  } finally {
    await evaluate("window.attachmentStatusFixture.abort(); delete window.attachmentStatusFixture;");
  }
}

async function auditAttachmentControls(theme, width) {
  await view("chat");
  await wait(() => evaluate("!document.querySelector('#chat').hidden"));
  const setModel = (vision) => evaluate("document.dispatchEvent(new CustomEvent('brilliance:status', { detail: " +
    JSON.stringify({ attachmentFixture: true, models: ["appearance-fixture"], attachment_models: {
      "appearance-fixture": vision ? ["image", "video", "audio"] : [],
    } }) + " }))");
  await setModel(false);
  assert.equal(await evaluate("document.querySelector('#attachment-picker').accept.includes('image/png')"), false);
  await audit(theme + " attachment availability", "#attachment-status");
  await setModel(true);
  assert.equal(await evaluate("document.querySelector('#attach-files').disabled"), false);
  assert.equal(await evaluate("document.querySelector('#attachment-picker').accept.includes('video/mp4')"), true);
  await evaluate("(" + (async () => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 32;
    canvas.getContext("2d").fillRect(0, 0, 32, 32);
    const blob = await new Promise(resolve => canvas.toBlob(resolve));
    const file = new File([blob], "attachment-with-a-long-filename-for-narrow-screens.png", { type: "image/png" });
    const transfer = new DataTransfer();
    transfer.items.add(file);
    document.querySelector("#prompt").dispatchEvent(new ClipboardEvent("paste", { clipboardData: transfer, bubbles: true }));
    document.querySelector(".composer-field").dispatchEvent(new DragEvent("drop", { dataTransfer: transfer, bubbles: true }));
  }).toString() + ")()");
  await wait(() => evaluate("(" + (() => {
    const thumbs = [...document.querySelectorAll("#attachment-previews img")];
    return thumbs.length === 2 && thumbs.every(img => img.complete && img.naturalWidth === 32);
  }).toString() + ")()"));
  await audit(theme + " attachment composer", "#chat-form");
  assert.equal(await evaluate("(" + (() => {
    const field = document.querySelector(".composer-field");
    return field.scrollWidth <= field.clientWidth + 1 && document.documentElement.scrollWidth <= innerWidth;
  }).toString() + ")()"), true);
  assert.equal(await evaluate("(" + (() => {
    const remove = document.querySelector("#attachment-previews button");
    remove.focus();
    return document.activeElement === remove && remove.getAttribute("aria-label").startsWith("Remove attachment");
  }).toString() + ")()"), true);
  await capture(theme + "-" + width + "-attachments");
  await call("Input.dispatchKeyEvent", { type: "rawKeyDown", key: " ", code: "Space", windowsVirtualKeyCode: 32 });
  await call("Input.dispatchKeyEvent", { type: "keyUp", key: " ", code: "Space", windowsVirtualKeyCode: 32 });
  await wait(() => evaluate("document.querySelectorAll('#attachment-previews li').length === 1"));
  await click("#attachment-previews button");
  assert.equal(await evaluate("document.querySelector('#attachment-previews').hidden"), true);
}

try {
  await call("Emulation.setFocusEmulationEnabled", { enabled: true });
  assert.equal(await wait(() => evaluate("document.title === 'Brilliance Desktop' && document.querySelector('#welcome').open")), true);
  assert.equal(await evaluate("document.documentElement.dataset.theme"), "dark");
  assert.equal(await evaluate("document.querySelector('.brand').getAttribute('aria-label')"), "Brilliance Desktop");
  assert.equal(await evaluate("document.querySelector('#welcome-title').textContent"), "Welcome to Brilliance!");
  assert.deepEqual(await evaluate("[...document.querySelectorAll('.welcome-cards h2')].map(node => node.textContent)"),
    ["Brilliance! Desktop App", "Agent-driven", "Brilliance! Server"]);
  assert.equal(await evaluate("document.querySelector('.welcome-cards > section:first-child p').textContent"),
    "Chat with an AI model that runs on your own Radeon card. Nothing leaves this PC.");
  assert.equal(await evaluate("document.querySelector('#welcome-developer').open"), false);
  await click("#welcome-developer > summary");
  const promptCopy = await evaluate("(" + (async () => {
    const prompt = document.querySelector("#welcome-prompt");
    let copied;
    const ownClipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: {
      writeText: async (text) => { copied = text; },
    } });
    try {
      document.querySelector("#welcome-copy").click();
      const preferences = await (await import("/dashboard.js")).preferences;
      return { copied, visible: prompt.checkVisibility(), readonly: prompt.readOnly,
        value: prompt.value, path: preferences.install_path, guide: preferences.agent_instructions };
    } finally {
      if (ownClipboard) Object.defineProperty(navigator, "clipboard", ownClipboard);
      else delete navigator.clipboard;
    }
  }).toString() + ")()");
  assert.equal(promptCopy.visible && promptCopy.readonly, true);
  assert.equal(promptCopy.copied, promptCopy.value);
  assert.ok(promptCopy.value.includes(promptCopy.path) && promptCopy.value.includes(promptCopy.guide));
  assert.equal(await evaluate("document.querySelector('.nav-item[href=\"#models\"]').textContent"), "Local Models");
  assert.equal(await evaluate("document.querySelector('#models-title').textContent"), "Local Models");
  assert.equal(await evaluate("Boolean(document.querySelector('.nav-item[href=\"#monitor\"], #monitor'))"), false);
  const catalog = await evaluate("(async () => {const {json}=await import('/dashboard.js'); return json('/api/catalog');})()");
  assert.ok(catalog.profiles.some((profile) => profile.profile === "minicpm5-2b-1card" && profile.recommended), "Shipped MiniCPM profile missing");
  await wait(() => evaluate("Boolean(document.querySelector('#model-list [data-profile]'))"));
  for (const theme of ["dark", "light"]) {
    await changeTheme(theme);
    await view("monitor");
    await wait(() => evaluate("location.hash === '#models' && !document.querySelector('#models').hidden"));
    assert.equal(await evaluate("document.querySelector('#observed-resources').hidden"), true);
    await view("chat");
    for (const [width, height] of [[390, 844], [1120, 760]]) {
      await call("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
      assert.equal(await auditWordmarks(".rail"), 1);
      await capture(`${theme}-${width}-rail`, ".rail");
      for (const id of ["chat", "models", "benchmarks", "updates"]) {
        await view(id);
        await wait(() => evaluate(`!document.getElementById(${JSON.stringify(id)}).hidden`));
        await audit(`${theme} ${id}`, `#${id}`);
        if (id === "updates") {
          await wait(() => evaluate("document.querySelector('#app-version').textContent.startsWith('Brilliance! ')"));
          assert.equal(await auditWordmarks("#updates"), 1);
          await audit(`${theme} package version`, "#app-version");
        }
        await audit(`${theme} navigation`, ".rail");
        assert.equal(await evaluate("[...document.querySelectorAll('.nav-item')].every(x => x.querySelector('.nav-icon'))"), true);
        await capture(`${theme}-${width}-${id}`);
      }
      await click("#open-welcome");
      if (!await evaluate("document.querySelector('#welcome-developer').open")) await click("#welcome-developer > summary");
      assert.equal(await auditWordmarks("#welcome"), 3);
      assert.deepEqual(await evaluate(`(() => {
        const readme = document.querySelector('#welcome-readme');
        const mark = readme.querySelector('.welcome-help-mark');
        const brand = document.querySelector('#welcome-title .brand-word');
        return [readme.textContent, readme.getAttribute('aria-label'), mark.textContent,
          getComputedStyle(mark).color === getComputedStyle(brand).color];
      })()`), ["?: README", "Read the README", "?", true]);
      await audit(`${theme} Welcome`, "#welcome");
      assert.equal(await evaluate("(() => {const w=document.querySelector('#welcome');return w.scrollWidth > w.clientWidth;})()"), false);
      await capture(`${theme}-${width}-welcome`);
      for (const doc of ["server", "readme"]) {
        await click(`[data-welcome-doc="${doc}"]`);
        await wait(() => evaluate("!document.querySelector('#welcome-document').hidden"));
        await audit(`${theme} Welcome ${doc}`, "#welcome-document");
        if (doc !== "readme") assert.ok(await auditWordmarks("#welcome-document"), `${doc} guide heading`);
      }
      await click("#welcome-close");
      await view("chat");
      await click("#open-goose-settings");
      await wait(() => evaluate("!document.querySelector('#goose-settings-fields').hidden"));
      await audit(`${theme} Goose settings`, "#goose-settings");
      await capture(`${theme}-${width}-goose-settings`);
      await close("goose-settings");
      for (const id of ["settings", "scan-settings", "download", "picker", "history", "update-confirm"]) {
        await open(id);
        await audit(`${theme} ${id} dialog`, `#${id}`);
        await close(id);
      }
      await auditComposer(theme, width);
    }
  }
  await call("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "light" }] });
  await changeTheme("system");
  assert.equal(await evaluate("document.documentElement.dataset.theme"), "light");
  await audit("System light navigation", ".rail");
  await click("#open-welcome");
  await audit("System light Welcome", "#welcome");
  await call("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  await wait(() => evaluate("document.documentElement.dataset.theme === 'dark'"));
  await audit("System dark navigation", ".rail");
  await audit("System dark Welcome", "#welcome");
  await close("welcome");
  for (const scheme of ["light", "dark"]) {
    await call("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: scheme }] });
    await wait(() => evaluate("document.documentElement.dataset.theme === " + JSON.stringify(scheme)));
    for (const [width, height] of [[390, 844], [1120, 760]]) {
      await call("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
      await auditComposer("system-" + scheme, width);
    }
  }
  await changeTheme("light");
  await call("Page.reload");
  await wait(() => evaluate("document.documentElement.dataset.theme === 'light'"));
  console.log("RESULT desktop-appearance pass");
} finally {
  wire.close();
}
