import assert from "node:assert/strict";
import { connect, wait } from "./packaged_cdp.mjs";

const [appPort, cssWidth, screenshot] = process.argv.slice(2);
const page = await connect(0, appPort);
try {
  await wait(() => page.run(() => document.readyState === "complete" && !!document.querySelector(".app-bar")),
    "first Desktop layout");
  const metrics = await page.run(() => {
    const navigation = document.querySelector(".app-bar").getBoundingClientRect();
    const main = document.querySelector("main").getBoundingClientRect();
    return { width: innerWidth, height: innerHeight, dpiScale: devicePixelRatio,
      navigationAbove: main.top >= navigation.bottom - 1,
      documentWidth: document.documentElement.scrollWidth };
  });
  await page.screenshot(screenshot);
  console.log("WebView2 " + JSON.stringify(metrics));
  assert.ok(Math.abs(metrics.width - Number(cssWidth)) <= 3, "WebView2 viewport differs from the native bounds");
  assert.ok(metrics.navigationAbove, "Navigation overlaps the workspace");
  assert.ok(metrics.documentWidth <= metrics.width + 1, "Desktop page overflows horizontally");
} finally {
  page.close();
}
