import assert from "node:assert/strict";

export async function exerciseModelPath(run, wait, click) {
  await wait(() => run("document.querySelector('#welcome')?.open"), "Welcome");
  await click("#welcome-start");
  await run(`(() => {
    const nativeFetch = window.fetch;
    const oldModel = "C:/test/old.rad";
    const newModel = "C:/test/new.rad";
    const profiles = [
      { profile: "old-test", title: "Old test", recommended: true, downloads: [],
        entries: [{ id: "old", configured: oldModel, detected: null, defaults: { tp: "1" } }] },
      { profile: "new-test", title: "New test", recommended: true, downloads: [],
        entries: [{ id: "new", configured: newModel, detected: newModel, defaults: { tp: "1" } }] },
    ];
    window.fetch = (path, options) => {
      if (path === "/api/catalog") {
        return Promise.resolve(Response.json({ profiles, roots: [], drives: [], default_profile: "old-test" }));
      }
      if (path.startsWith("/api/model-file?")) {
        if (window.deferModelValidation) {
          return new Promise((resolve) => {
            window.finishOldValidation = () => resolve(Response.json({ error: "Stale validation error" }, { status: 400 }));
          });
        }
        return Promise.resolve(Response.json({ path: oldModel }));
      }
      if (path === "/api/launch") {
        window.recordedLaunch = JSON.parse(options.body);
        return Promise.resolve(Response.json({ ok: true }));
      }
      return nativeFetch(path, options);
    };
    location.hash = "models";
  })()`);
  await click("#rescan");
  await wait(() => run("!!document.querySelector('[data-profile=old-test]')"), "fixture profiles");
  await click("[data-profile=old-test]");

  const enterOldPath = () => run(`(() => {
    const input = document.querySelector("#model-path");
    input.value = "C:/test/old.rad";
    input.dispatchEvent(new Event("input"));
  })()`);
  const path = () => run("document.querySelector('#model-path').value");
  await enterOldPath();
  await wait(() => run("!document.querySelector('#start').disabled"), "verified manual path");
  await click("[data-profile=new-test]");
  assert.equal(await path(), "");
  await click("#start");
  const launch = await wait(() => run("window.recordedLaunch"), "captured launch");
  assert.equal(launch.profile, "new-test");
  assert.equal(launch.model_path, "");

  await click("[data-profile=old-test]");
  await run("window.deferModelValidation = true");
  await enterOldPath();
  await wait(() => run("!!window.finishOldValidation"), "old validation in flight");
  await click("[data-profile=new-test]");
  await run("new Promise(resolve => { window.finishOldValidation(); setTimeout(resolve, 50); })");
  await wait(() => run("document.querySelector('#model-info').textContent.includes('new.rad')"), "new model path");
  assert.equal(await path(), "");
  assert.equal(await run("document.querySelector('#model-info').classList.contains('error')"), false);
}
