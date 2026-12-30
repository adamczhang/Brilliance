import { connect } from "./packaged_cdp.mjs";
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

const wire = await connect(debugPort, appPort);
const call = wire.send;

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
          getComputedStyle(mark).color === style.color && Number(style.fontWeight) >= 700 &&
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
  await click("#open-settings");
  await evaluate(`(() => {const theme = document.querySelector('#theme');
    theme.value = ${JSON.stringify(value)}; theme.dispatchEvent(new Event('change'));})()`);
  await wait(() => evaluate("!document.querySelector('#theme').disabled"));
  await wait(() => evaluate(`fetch("/api/preferences", { headers: { "X-Brilliance-Dashboard": "1" } })
    .then(r => r.json()).then(data => data.preferences.theme === ${JSON.stringify(value)})`));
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
    JSON.stringify({ attachmentFixture: true, stage: "ready", ready: true,
      models: ["appearance-fixture"], chat_models: ["appearance-fixture"],
      active: { chat_model: "appearance-fixture", model: "appearance-fixture" },
      attachment_models: { "appearance-fixture": vision ? ["image"] : [] },
    }) + " }))");
  await setModel(false);
  assert.equal(await evaluate("document.querySelector('#attach-files').hidden"), true);
  await setModel(true);
  await wait(() => evaluate("document.querySelector('#attach-files').matches(':enabled:not([hidden])')"));
  assert.equal(await evaluate("document.querySelector('#attachment-picker').accept.includes('image/png')"), true);
  assert.equal(await evaluate("document.querySelector('#attachment-picker').accept.includes('video/')"), false);
  await evaluate("(" + (async () => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 32;
    canvas.getContext("2d").fillRect(0, 0, 32, 32);
    const blob = await new Promise(resolve => canvas.toBlob(resolve));
    const file = new File([blob], "attachment-with-a-long-filename-for-narrow-screens.png", { type: "image/png" });
    const transfer = new DataTransfer();
    transfer.items.add(file);
    document.querySelector("#prompt").dispatchEvent(new ClipboardEvent("paste", { clipboardData: transfer, bubbles: true }));
    document.querySelector("#chat-form").dispatchEvent(new DragEvent("drop", { dataTransfer: transfer, bubbles: true }));
  }).toString() + ")()");
  await wait(() => evaluate("(" + (() => {
    const thumbs = [...document.querySelectorAll("#attachment-previews img")];
    return thumbs.length === 2 && thumbs.every(img => img.complete && img.naturalWidth === 32);
  }).toString() + ")()"));
  await audit(theme + " attachment composer", "#chat-form");
  assert.equal(await evaluate("(" + (() => {
    const field = document.querySelector("#chat-form");
    return field.scrollWidth <= field.clientWidth + 1 && document.documentElement.scrollWidth <= innerWidth;
  }).toString() + ")()"), true);
  assert.equal(await evaluate("(" + (() => {
    const remove = document.querySelector("#attachment-previews button");
    remove.focus();
    return document.activeElement === remove && /remove/i.test(remove.getAttribute("aria-label") || remove.textContent);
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
  await wait(() => evaluate("document.readyState === 'complete' && !document.querySelector('#models').hidden"));
  assert.equal(await evaluate("document.title"), "Brilliance Desktop");
  assert.deepEqual(await evaluate("[...document.querySelectorAll('.app-bar nav a')].map(a => a.hash)"),
    ["#models", "#chat", "#benchmarks"]);
  assert.equal(await evaluate("Boolean(document.querySelector('a[href=\"#updates\"], #updates, .update-icon'))"), false,
    "embedded updater UI is absent");
  assert.equal(await evaluate("document.querySelector('#bench-options').open"), false);
  assert.match(await evaluate("document.querySelector('#chat-title').textContent"), /µPi/);
  for (const theme of ["dark", "light"]) {
    await changeTheme(theme);
    for (const [width, height] of [[390, 844], [1120, 760]]) {
      await call("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
      assert.equal(await auditWordmarks(".app-bar"), 1);
      await capture(`${theme}-${width}-navigation`, ".app-bar");
      for (const id of ["models", "chat", "benchmarks"]) {
        await view(id);
        await wait(() => evaluate(`!document.getElementById(${JSON.stringify(id)}).hidden`));
        await audit(`${theme} ${id}`, `#${id}`);
        await audit(`${theme} navigation`, ".app-bar");
        await audit(`${theme} server`, ".server-status");
        assert.equal(await evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), true, id);
        await capture(`${theme}-${width}-${id}`);
      }
      await click("#open-help");
      await wait(() => evaluate("document.querySelector('#help').open"));
      await audit(`${theme} Help`, "#help");
      for (const doc of ["server", "readme"]) {
        const previous = await evaluate("document.querySelector('#guide-text').textContent");
        await click(`[data-guide="${doc}"]`);
        await wait(() => evaluate(`!document.querySelector('#guide-document').hidden &&
          !!document.querySelector('#guide-text').textContent &&
          document.querySelector('#guide-text').textContent !== ${JSON.stringify(previous)}`));
        await audit(`${theme} Help ${doc}`, "#guide-document");
      }
      await capture(`${theme}-${width}-help`);
      await close("help");
      for (const id of ["settings", "scan-settings", "download", "picker", "new-chat-dialog"]) {
        await open(id);
        await audit(`${theme} ${id} dialog`, `#${id}`);
        await close(id);
      }
      await auditComposer(theme, width);
    }
  }
  await changeTheme("system");
  for (const scheme of ["light", "dark"]) {
    await call("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: scheme }] });
    await wait(() => evaluate("document.documentElement.dataset.theme === " + JSON.stringify(scheme)));
    await audit(`System ${scheme} navigation`, ".app-bar");
    await click("#open-help");
    await audit(`System ${scheme} Help`, "#help");
    await close("help");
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
