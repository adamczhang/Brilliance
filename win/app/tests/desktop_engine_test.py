"""Headless stdlib tests for local engine resolution and selection.

Synthetic paths in a temporary directory only: no build, no GPU, no network, no
engine execution, no changes outside RAD_TEST_TMPDIR / tempfile.
"""

import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

DASH = Path(__file__).resolve().parents[2] / "dashboard"
sys.path.insert(0, str(DASH))
import desktop_engine  # noqa: E402
import dashboard  # noqa: E402
import repo_aliases  # noqa: E402

FILES = (
    "bin/radiance.exe",
    "runtime/python/python.exe",
    "engine/manage.py",
    *desktop_engine.MANAGEMENT_FILES,
    "libexec/brilliance/repo-aliases.json",
    "profiles/local.yaml",
)


def manifest(version="2026.12.29"):
    return json.dumps({"package": "Brilliance-test", "brilliance": version,
                       "files": {key: "a" * 64 for key in FILES}})


def make_engine(root, *, flat=True, version="2026.12.29", aliases=None):
    """Create a synthetic local Brilliance installation in root (flat or versions/<version>)."""
    root = Path(root)
    engine = root if flat else root / "versions" / version
    for name in FILES:
        path = engine / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}" if name.endswith(".json") else "synthetic\n", encoding="utf-8")
    (engine / "MANIFEST.json").write_text(manifest(version), encoding="utf-8")
    if aliases is not None:
        (engine / "libexec/brilliance/repo-aliases.json").write_text(
            json.dumps({"renamed": aliases}), encoding="utf-8")
    return root, engine


def link(target, path):
    """Create a directory junction (Windows) or directory symlink."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        result = subprocess.run(["cmd", "/c", "mklink", "/J", str(path), str(target)],
                                capture_output=True, text=True)
        if result.returncode == 0:
            return
    try:
        os.symlink(target, path, target_is_directory=True)
    except (OSError, NotImplementedError) as error:
        raise unittest.SkipTest(f"directory links unavailable: {error}") from error


DESKTOP_ENGINE_JS_STUB = """
const mock = globalThis.__mock;
export const json = (...args) => mock.json(...args);
export const serverStatus = (...args) => mock.serverStatus(...args);
export const setEngineConnected = (...args) => mock.setEngineConnected(...args);
export const chooseWorkingFolder = (...args) => mock.chooseWorkingFolder(...args);
"""

DESKTOP_ENGINE_UI_HARNESS = r"""
import assert from "node:assert/strict";

const cfg = JSON.parse(process.argv[2]);
const nodes = new Map();
const docListeners = new Map();
class Node {
  constructor(tag) {
    this.tagName = tag; this.attributes = {}; this.textContent = "";
    this.hidden = false; this.disabled = false; this.value = "";
    this.children = []; this.listeners = new Map();
    const classes = new Set();
    this.classList = {
      toggle: (name, on) => { const enable = on === undefined ? !classes.has(name) : Boolean(on);
        if (enable) classes.add(name); else classes.delete(name); },
      add: name => classes.add(name), remove: name => classes.delete(name), contains: name => classes.has(name),
    };
  }
  setAttribute(name, value) {
    this.attributes[name] = value;
    if (name === "id") { this.id = value; nodes.set(value, this); }
    if (name === "hidden") this.hidden = true;
  }
  append(...items) { for (const item of items) { this.children.push(item); item.parent = this; } }
  insertBefore(item, ref) {
    const index = ref ? this.children.indexOf(ref) : -1;
    if (index < 0) this.children.push(item); else this.children.splice(index, 0, item);
    item.parent = this;
  }
  prepend(...items) { this.children.unshift(...items); for (const item of items) item.parent = this; }
  addEventListener(type, fn) { const list = this.listeners.get(type) || []; list.push(fn); this.listeners.set(type, list); }
  emit(type) { for (const fn of this.listeners.get(type) || []) fn({ type }); }
  focus() { globalThis.__focused = this; }
}
function node(id, tag = "div") { const n = new Node(tag); n.id = id; nodes.set(id, n); return n; }
node("settings", "dialog");
node("settings-status", "p");
node("open-settings", "button");
const main = node("main", "main");
globalThis.document = {
  createElement: tag => new Node(tag),
  getElementById: id => nodes.get(id) || null,
  querySelector: sel => sel === "main" ? main : null,
  addEventListener: (type, fn) => { const list = docListeners.get(type) || []; list.push(fn); docListeners.set(type, list); },
};
const $ = id => nodes.get(id);
const flush = () => new Promise(resolve => setTimeout(resolve, 0));
const statusEvent = engine => { for (const fn of docListeners.get("brilliance:status") || []) fn({ detail: { engine } }); };
const posts = [];
const responses = [];
let pickerStart = null;
globalThis.__mock = {
  json: async (path, body) => { if (body) posts.push({ path, body });
    return responses.length ? responses.shift() : {}; },
  serverStatus: () => ({}),
  setEngineConnected: () => {},
  chooseWorkingFolder: (folder, onChoose) => { pickerStart = folder;
    if (cfg.pick !== undefined) onChoose(cfg.pick); },
};

responses.push({ engine: cfg.startup });
await import("./desktop_engine.js");
await flush();  // initial GET /api/engine/selection

assert.equal($("engine-root-input").value, cfg.savedRoot, "prefill current selection");
assert.equal($("engine-clear").disabled, false, "clear enabled with saved selection");
assert.equal($("engine-version").hidden, false, "installed version shown");
assert.equal($("engine-version").textContent, "Installed engine " + cfg.startup.version);
assert.equal($("engine-feedback").textContent, "");
statusEvent(cfg.startup);
assert.equal(posts.length, 0, "status refresh never posts");
assert.equal($("engine-root-input").value, cfg.savedRoot);

// Blank or quotes-only Select must not touch the saved root.
for (const blank of ["   ", '""']) {
  $("engine-root-input").value = blank;
  $("engine-select").emit("click");
  await flush();
  assert.equal(posts.length, 0, "blank Select does not post");
  assert.equal($("engine-feedback").textContent.includes("Enter or browse"), true);
  assert.equal($("engine-feedback").classList.contains("error"), true);
  assert.equal($("engine-clear").disabled, false, "saved selection intact");
}

// Explorer "Copy as path" quotes are stripped once before validation.
$("engine-root-input").value = cfg.quotedRoot;
responses.push({ selection: cfg.chosenRoot, engine: cfg.startup });
$("engine-select").emit("click");
await flush();
assert.equal(posts.at(-1).body.root, cfg.chosenRoot, "quoted path unquoted before POST");
assert.equal($("engine-root-input").value, cfg.chosenRoot);
assert.equal($("engine-feedback").textContent.includes("Selection saved"), true);
assert.equal($("engine-feedback").classList.contains("error"), false);
const savedFeedback = $("engine-feedback").textContent;
statusEvent(cfg.startup);
assert.equal($("engine-root-input").value, cfg.chosenRoot, "pending choice survives status refresh");
assert.equal($("engine-feedback").textContent, savedFeedback, "feedback survives status refresh");
assert.equal(posts.length, 1);

// Internal quotes remain for backend strict validation.
const invalidTyped = '"' + cfg.chosenRoot + '" "' + cfg.browseRoot + '"';
$("engine-root-input").value = invalidTyped;
responses.push({ error: "invalid" });
$("engine-select").emit("click");
await flush();
assert.equal(posts.at(-1).body.root.includes('" "'), true, "internal quotes preserved");
assert.equal($("engine-feedback").textContent, "invalid");
statusEvent(cfg.startup);
assert.equal($("engine-root-input").value, invalidTyped, "failed save leaves user's edit intact");
assert.equal($("engine-feedback").textContent, "invalid", "error survives status refresh");
assert.equal($("engine-clear").disabled, false, "pending saved choice intact");
$("settings").emit("close");
$("open-settings").emit("click");
assert.equal($("engine-root-input").value, cfg.chosenRoot);
assert.equal($("engine-feedback").textContent, savedFeedback, "pending restart replaces abandoned error");
assert.equal($("engine-feedback").classList.contains("error"), false);

// Browsing only edits the field. Saving a trusted installation requires Select.
const postsBeforeBrowse = posts.length;
$("engine-root-input").value = cfg.quotedRoot;
responses.push({ selection: cfg.browseRoot, engine: cfg.startup });
$("engine-browse").emit("click");
await flush();
assert.equal(pickerStart, cfg.chosenRoot, "Browse starts from cleaned input");
assert.equal(posts.length, postsBeforeBrowse);
assert.equal($("engine-root-input").value, cfg.browseRoot);
$("engine-select").emit("click");
await flush();
assert.equal(posts.at(-1).body.root, cfg.browseRoot);
assert.equal($("engine-root-input").value, cfg.browseRoot);
assert.equal($("engine-feedback").textContent.includes("Selection saved"), true);

// Only explicit Clear removes a saved selection.
responses.push({ selection: null, engine: cfg.startup });
$("engine-clear").emit("click");
await flush();
assert.equal(posts.at(-1).body.root, "");
assert.equal($("engine-root-input").value, "");
assert.equal($("engine-clear").disabled, true, "clear disabled without saved selection");
assert.equal($("engine-feedback").textContent.includes("Selection cleared"), true);

// Reopening Settings drops stale input edits but preserves a pending clear.
const clearedFeedback = $("engine-feedback").textContent;
$("settings-status").textContent = "stale error";
$("settings-status").classList.add("error");
$("engine-root-input").value = "abandoned";
$("engine-root-input").emit("input");
$("settings").emit("close");
$("open-settings").emit("click");
assert.equal($("engine-feedback").textContent, clearedFeedback);
assert.equal($("settings-status").textContent, "");
assert.equal($("settings-status").classList.contains("error"), false);
assert.equal($("engine-root-input").value, "");

// Restoring the running selection cancels the pending change.
$("engine-root-input").value = cfg.savedRoot;
responses.push({ selection: cfg.savedRoot, engine: cfg.startup });
$("engine-select").emit("click");
await flush();
$("open-settings").emit("click");
assert.equal($("engine-feedback").textContent, "");

// Once Desktop reopens with a different selection active, Clear is enabled again.
statusEvent({ ...cfg.startup, selection: cfg.browseRoot });
assert.equal($("engine-root-input").value, cfg.browseRoot);
assert.equal($("engine-clear").disabled, false);
assert.equal($("engine-feedback").textContent, "");
console.log("OK");
"""


def _is_link(path):
    attrs = os.lstat(path)
    return stat.S_ISLNK(attrs.st_mode) or bool(getattr(attrs, "st_file_attributes", 0) & 0x400)


def unlink_dir(path):
    """Remove a directory junction or symlink without descending into its target."""
    if os.name == "nt":
        os.rmdir(path)  # Windows junctions and directory symlinks
    else:
        os.unlink(path)


class SafeTemp:
    """TemporaryDirectory that prunes junctions/symlinks before cleanup."""

    def __init__(self, **kwargs):
        self._tmp = tempfile.TemporaryDirectory(**kwargs)
        self.name = Path(self._tmp.name)

    def cleanup(self):
        for parent, dirs, _files in os.walk(self.name, topdown=True, followlinks=False):
            keep = []
            for name in dirs:
                item = Path(parent) / name
                try:
                    if _is_link(item):
                        unlink_dir(item)
                    else:
                        keep.append(name)
                except OSError:
                    keep.append(name)
            dirs[:] = keep
        self._tmp.cleanup()


def detach_aliases():
    """Restore repo_aliases' unbound state for other tests in the same process."""
    repo_aliases.bind(DASH.parent)


class DesktopEngineTest(unittest.TestCase):
    def setUp(self):
        tmp = SafeTemp(prefix="desktop-engine-", dir=os.environ.get("RAD_TEST_TMPDIR"))
        self.tmp = tmp.name
        self.addCleanup(tmp.cleanup)
        self.addCleanup(detach_aliases)

    def test_flat_installation_and_exe_path(self):
        root, engine = make_engine(self.tmp / "install")
        stable, resolved = desktop_engine.validate_installation(root)
        self.assertEqual(stable, root)
        self.assertEqual(resolved, engine)
        exe = desktop_engine.engine_executable(resolved)
        self.assertIsInstance(exe, Path)
        self.assertTrue(exe.is_file())  # Catalog calls self.exe.is_file()

    def selected_dashboard(self, engine):
        user = self.tmp / "user"
        desktop_engine.write_selection(user, str(engine))
        options = SimpleNamespace(desktop=True, user_dir=user, state_dir=user / "dashboard", model_dir=[],
                                  observe=None, engine_port=8000, exe=None)
        env = {"BRILLIANCE_HF_CACHE": "", "BRILLIANCE_REPO_ALIASES_TEST": "",
               "LOCALAPPDATA": str(self.tmp / "local"), "XDG_CACHE_HOME": ""}
        self.enterContext(mock.patch.dict(os.environ, env))
        app = dashboard.Dashboard(options)
        app.catalog.budget = None  # No machine probe for the inert executable.
        return app

    def test_management_uses_selected_physical_version_without_a_shell(self):
        stable, engine = make_engine(self.tmp / "Brilliance & test", flat=False)
        link(engine, stable / "current")
        app = self.selected_dashboard(stable)
        args = ["-Profile", str(self.tmp / "a & b.yaml"), "-ApiKey", "env:KEY"]
        for command in ("serve", "hfget", "stop"):
            self.assertEqual(app.manage_command(command, args), [
                str(engine / "runtime/python/python.exe"), "-I", "-B", str(engine / "engine/manage.py"),
                command, *args])
        with mock.patch.dict(os.environ, {dashboard.KEY_NAME: "synthetic", "BRILLIANCE_FETCH_GATE": "stale"}):
            self.assertNotIn(dashboard.KEY_NAME, app.management_environment())
            self.assertNotIn("BRILLIANCE_FETCH_GATE", app.management_environment())
        # A damaged selected installation never borrows Desktop's interpreter or checkout.
        (engine / "runtime/python/python.exe").unlink()
        with self.assertRaises(ValueError):
            app.serve_command(args)

    def test_selected_server_owns_engine_settings_but_not_desktop_state(self):
        stable, engine = make_engine(self.tmp / "server", flat=False)
        link(engine, stable / "current")
        desktop, server = self.tmp / "user", stable / "user"
        for user, label in ((desktop, "desktop"), (server, "server")):
            (user / "profiles").mkdir(parents=True)
            (user / "profiles" / f"{label}.yaml").write_text(
                "models:\n  test:\n    model: test.rad\n", encoding="utf-8")
            (user / "settings.json").write_text(json.dumps({
                "profile_default": label, "model_dir": str(user / "store"),
                "api_key": f"env:{label.upper()}_TEST_KEY",
            }), encoding="utf-8")
        app = self.selected_dashboard(stable)
        self.assertEqual(app.engine_user, server)
        self.assertEqual(app.catalog.default_profile, "server")
        self.assertEqual(app.catalog.download_root, str(server / "store"))
        profiles = app.catalog.profiles({}, budget=None)
        self.assertEqual(profiles["custom/server"].path, server / "profiles/server.yaml")
        self.assertNotIn("custom/desktop", profiles)
        view = app.catalog.list(budget=None, reading="unavailable")
        self.assertEqual(view["default_profile"], "custom/server")
        self.assertNotIn("SERVER_TEST_KEY", json.dumps(view))
        self.assertEqual(app.user, desktop)
        self.assertEqual(app.data.folder, desktop / "dashboard")
        self.assertEqual(app.stores_file.parent, desktop / "dashboard")
        self.assertEqual(desktop_engine.read_selection(desktop), str(stable))
        self.assertFalse((server / "dashboard").exists())
        with mock.patch.dict(os.environ, {"SERVER_TEST_KEY": "synthetic-server", "DESKTOP_TEST_KEY": "synthetic-app"}):
            self.assertEqual(app._client_api_key(""), "synthetic-server")
            self.assertEqual(app._client_api_key("env:DESKTOP_TEST_KEY"), "synthetic-app")
            (server / "settings.json").write_text('{"api_key":"file:sample.txt"}', encoding="utf-8")
            (engine / "sample.txt").write_text("synthetic-file", encoding="utf-8")
            self.assertEqual(app._client_api_key(""), "synthetic-file")
            (server / "settings.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "user-managed key"):
                app._client_api_key("")

    def test_selected_flat_server_keeps_desktop_portable_download_default(self):
        _, engine = make_engine(self.tmp / "selected")
        desktop = self.tmp / "user"
        desktop.mkdir()
        (desktop / "settings.json").write_text('{"profile_default":"private","model_dir":"unused"}', encoding="utf-8")
        app = self.selected_dashboard(engine)
        self.assertEqual(app.engine_user, engine / "user")
        self.assertIsNone(app.catalog.default_profile)
        self.assertEqual(app.catalog.download_root, str(desktop / "models"))

    def test_selected_installation_supplies_data_only_to_desktop(self):
        _, engine = make_engine(self.tmp / "selected")
        tool = engine / "tools/recommended_quants.py"
        tool.parent.mkdir()
        tool.write_text("raise AssertionError('imported from selected installation')\n", encoding="utf-8")
        app = self.selected_dashboard(engine)
        self.assertEqual(app.catalog.recommendations(), {})
        self.assertEqual(Path(repo_aliases.model_files.__file__).resolve(), DASH.parent / "engine/model_files.py")

    def test_size_query_uses_reviewed_destination_and_literal_file_arguments(self):
        _, engine = make_engine(self.tmp / "selected")
        app = self.selected_dashboard(engine)
        store = self.tmp / "custom store"
        dest = str(store / "org/old")
        source = {"repo": "org/new", "revision": "-rev", "file": "-plan", "dest": dest}
        with mock.patch.object(dashboard, "os", wraps=os) as platform, \
                mock.patch.object(subprocess, "CREATE_NO_WINDOW", 0, create=True), \
                mock.patch.object(subprocess, "run") as query:
            platform.name = "nt"
            query.return_value.stdout = b'hfget-json: {"files":[{"path":"-plan","bytes":12}]}\n'
            sizes = app.download_sizes([source], store)
        self.assertEqual(sizes["known_bytes"], 12)
        self.assertEqual(query.call_args.args[0], app.manage_command(
            "hfget", ["org/new", dest, "-Rev", "-rev", "-Only", "-plan", "-PlanJson"]))

    def test_manager_errors_reach_the_estimate_and_load_explanations(self):
        message = "Brilliance: the selected profile needs the kernel plugin ktqi"
        (self.tmp / "launcher.log").write_text(message + "\n", encoding="utf-8")
        self.assertIn("needs the kernel plugin ktqi", str(dashboard.plan_refused(self.tmp, None, 1)))
        self.assertEqual(dashboard.explain_failure(message)["cause"], "plugin")

    def test_review_binds_renamed_destinations_and_their_sibling_files(self):
        _, engine = make_engine(self.tmp / "selected", aliases=[{"from": "org/old", "to": "org/current"}])
        (engine / "profiles/local.yaml").write_text(
            "# brilliance-fetch: org/old main tiny.rad\n# brilliance-fetch-template: org/templates main t.jinja\n"
            "models:\n  tiny:\n    model: nowhere/tiny.rad\n    override-chat-template: nowhere/t.jinja\n",
            encoding="utf-8")
        app = self.selected_dashboard(engine)
        store = self.tmp / "custom store"
        old, current = store / "org/old", store / "org/current"
        options = app.launch_options({"profile": "local"})
        new = app.review_download(options, str(store))
        self.assertEqual(Path(new["files"][0]["dest"]), current)
        self.assertFalse(store.exists())
        old.mkdir(parents=True)
        (old / ".hfget-manifest-tiny.rad").touch()
        renamed = app.review_download(options, str(store))
        self.assertEqual(Path(renamed["files"][0]["dest"]), old)
        self.assertNotEqual(new["confirmation"], renamed["confirmation"])
        (old / "t.jinja").touch()
        beside = app.review_download(options, str(store))
        self.assertEqual([item["kind"] for item in beside["files"]], ["model"])
        self.assertEqual(Path(beside["plan"]["local"]["template"]["path"]), old / "t.jinja")
        current.mkdir()
        (current / ".hfget-manifest-tiny.rad").touch()
        both = app.review_download(options, str(store))
        self.assertEqual(both["files"], new["files"])

    def test_review_of_companion_only_binds_custom_store_and_honors_draft_off(self):
        _, engine = make_engine(self.tmp / "selected", aliases=[{"from": "org/old", "to": "org/current"}])
        (engine / "profiles/local.yaml").write_text(
            "# brilliance-fetch: org/base main tiny.rad\n# brilliance-fetch-draft: org/current main d.rad\n"
            "models:\n  tiny:\n    model: tiny.rad\n    draft-model: nowhere/d.rad\n", encoding="utf-8")
        (engine / "tiny.rad").touch()
        app = self.selected_dashboard(engine)
        store = self.tmp / "custom store"
        old = store / "org/old"
        old.mkdir(parents=True)
        (old / ".hfget-manifest-d.rad").touch()
        body = {"profile": "local"}
        review = app.review_download(app.launch_options(body), str(store))
        self.assertTrue(review["companions_only"])
        self.assertEqual([(d["kind"], Path(d["dest"])) for d in review["files"]], [("draft", old)])
        off = app.review_download(app.launch_options(dict(body, drafting="off")), str(store))
        self.assertEqual(off["files"], [])

    def test_scan_cannot_substitute_an_earlier_release_by_filename(self):
        _, engine = make_engine(self.tmp / "selected")
        metadata = {"schema": 1, "version": "1.0.0", "variants": {}, "downloads": [
            {"repo": "org/dual", "file": "same.rad", "revision": "v1", "bytes": 1},
            {"repo": "org/dual", "file": "same.rad", "revision": "v2", "bytes": 2, "local_dir": "release2"}]}
        (engine / "libexec/brilliance/model-catalog.json").write_text(json.dumps(metadata), encoding="utf-8")
        (engine / "profiles/local.yaml").write_text(
            "# brilliance-fetch: org/dual v2 same.rad\nmodels:\n  tiny:\n    model: nowhere/same.rad\n",
            encoding="utf-8")
        app = self.selected_dashboard(engine)
        earlier = self.tmp / "same.rad"
        earlier.write_bytes(b"1")
        with mock.patch.object(app.model_scan, "catalog", return_value=[
                {"name": earlier.name, "path": str(earlier), "bytes": 1}]):
            options = app.launch_options({"profile": "local"})
        self.assertIsNone(options[3]["entries"][0]["detected"])
        review = app.review_download(options, str(self.tmp))
        self.assertEqual(Path(review["files"][0]["dest"]), self.tmp / "org/dual/release2")

    def test_select_server_with_desktops_own_contract_checker(self):
        with mock.patch.object(sys, "path", [str(DASH.parent / "tests"), *sys.path]):
            from plugin_families_test import server_fixture, write_stage

        server = self.tmp / "Server"
        user = self.tmp / "user"
        desktop, _ = make_engine(self.tmp / "Full")
        data = server_fixture((*FILES, *desktop_engine.COMPONENT_FILES))
        write_stage(server, data)
        for path in ("dashboard", "tools/upi", "runtime/python/Lib/site-packages/betterbench",
                     "share/radiance/quantizers"):
            self.assertFalse((server / path).exists())
        desktop_engine.write_selection(user, str(server))
        options = SimpleNamespace(desktop=True)
        info = desktop_engine.resolve_engine(options, desktop, user)
        self.assertTrue(info["connected"], info["detail"])
        self.assertEqual(info["source"], "selected")
        self.assertEqual(Path(info["exe"]), server / "bin/radiance.exe")

        # A damaged Server cannot pass as a legacy installation or silently fall back to Full.
        del data["components"]
        (server / "MANIFEST.json").write_text(json.dumps(data), encoding="utf-8")
        info = desktop_engine.resolve_engine(options, desktop, user)
        self.assertFalse(info["connected"])
        self.assertEqual(info["reason"], "incompatible-selection")

    def test_side_by_side_prefers_current_and_saves_stable_root(self):
        root, new = make_engine(self.tmp / "side", flat=False, version="2026.12.29")
        _, old = make_engine(root, flat=False, version="2026.12.27")
        link(new, root / "current")
        link(old, root / "current.old")
        stable, resolved = desktop_engine.validate_installation(root)
        self.assertEqual(stable, root)
        self.assertEqual(resolved, new)
        user = self.tmp / "user"
        self.assertEqual(desktop_engine.write_selection(user, str(root)), str(root))
        self.assertEqual(desktop_engine.read_selection(user), str(root))
        info = desktop_engine.resolve_engine(SimpleNamespace(desktop=True), self.tmp / "desktop", user)
        self.assertTrue(info["connected"])
        self.assertEqual(info["source"], "selected")
        self.assertEqual(info["installation"], str(root))
        self.assertEqual(info["root"], str(new))  # stable root saved, physical version used

    def test_current_absent_uses_current_old(self):
        root, old = make_engine(self.tmp / "side-old", flat=False, version="2026.12.27")
        link(old, root / "current.old")
        self.assertEqual(desktop_engine.validate_installation(root)[1], old)

    def test_invalid_current_fails_closed(self):
        root, old = make_engine(self.tmp / "bad-current", flat=False, version="2026.12.27")
        outside = self.tmp / "outside"
        make_engine(outside)
        link(outside, root / "current")  # escapes root/versions
        link(old, root / "current.old")
        with self.assertRaises(ValueError):
            desktop_engine.validate_installation(root)
        unlink_dir(root / "current")
        (root / "versions" / "broken").mkdir()
        link(root / "versions" / "broken", root / "current")  # present but incomplete
        with self.assertRaises(ValueError):
            desktop_engine.validate_installation(root)

    def test_rejects_unc_relative_links_and_incomplete(self):
        with self.assertRaises(ValueError):
            desktop_engine.validate_installation("\\\\server\\share\\Brilliance")
        with self.assertRaises(ValueError):
            desktop_engine.validate_installation("Brilliance")
        root, engine = make_engine(self.tmp / "complete")
        (engine / "MANIFEST.json").unlink()
        with self.assertRaises(ValueError):
            desktop_engine.validate_installation(root)
        (engine / "MANIFEST.json").write_text(manifest(), encoding="utf-8")
        for name in ("runtime/python/python.exe", "engine/manage.py", "engine/hfget.py", "engine/model_files.py"):
            with self.subTest(name=name):
                (engine / name).unlink()
                with self.assertRaises(ValueError):
                    desktop_engine.validate_installation(root)
                (engine / name).write_text("synthetic\n", encoding="utf-8")
        link(engine, self.tmp / "linked-root")
        with self.assertRaises(ValueError):
            desktop_engine.validate_installation(self.tmp / "linked-root")

    def test_selection_clear_and_schema(self):
        root, _ = make_engine(self.tmp / "chosen")
        user = self.tmp / "user"
        self.assertEqual(desktop_engine.write_selection(user, str(root)), str(root))
        path = desktop_engine.selection_path(user)
        self.assertEqual(path.parent.name, "dashboard")
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["schema"], 1)
        self.assertIsNone(desktop_engine.write_selection(user, ""))
        self.assertIsNone(desktop_engine.read_selection(user))
        path.write_text('{"root": null}\n', encoding="utf-8")  # missing schema
        with self.assertRaises(ValueError):
            desktop_engine.read_selection(user)
        path.write_text("{not json", encoding="utf-8")
        with self.assertRaises(ValueError):
            desktop_engine.read_selection(user)

    def test_default_packaged_explicit_and_disconnected(self):
        packaged, _ = make_engine(self.tmp / "Brilliance")
        chosen, _ = make_engine(self.tmp / "Other")
        user = self.tmp / "user"
        options = SimpleNamespace(desktop=False, user_dir=user)
        info = desktop_engine.resolve_engine(options, packaged, user)
        self.assertTrue(info["connected"])
        self.assertEqual(info["source"], "packaged")
        self.assertEqual(Path(info["exe"]), packaged / "bin/radiance.exe")
        desktop_engine.write_selection(user, str(chosen))
        info = desktop_engine.resolve_engine(options, packaged, user)
        self.assertEqual(info["source"], "selected")
        self.assertEqual(info["installation"], str(chosen))
        # Invalid explicit selection fails closed: no packaged fallback.
        (chosen / "MANIFEST.json").unlink()
        info = desktop_engine.resolve_engine(options, packaged, user)
        self.assertFalse(info["connected"])
        self.assertEqual(info["reason"], "invalid-selection")
        desktop_engine.write_selection(user, "")
        # Native --desktop copy without an engine stays disconnected.
        app = self.tmp / "Desktop-only"
        app.mkdir()
        info = desktop_engine.resolve_engine(SimpleNamespace(desktop=True, user_dir=user), app, user)
        self.assertFalse(info["connected"])
        self.assertEqual(info["reason"], "no-engine")
        self.assertIn("Settings", info["detail"])

    def test_source_tree_and_worker_validation(self):
        source = self.tmp / "win"
        (source.parent / "CMakeLists.txt").write_text("", encoding="utf-8")
        (source / "dashboard").mkdir(parents=True)
        (source / "dashboard/dashboard.py").write_text("", encoding="utf-8")
        (source / "engine").mkdir()
        (source / "engine/manage.py").write_text("", encoding="utf-8")
        self.assertFalse(desktop_engine.is_source_tree(source))
        (source / "cmake").mkdir()
        (source / "cmake/RadWindows.cmake").touch()
        self.assertTrue(desktop_engine.is_source_tree(source))
        info = desktop_engine.resolve_engine(SimpleNamespace(desktop=False), source, self.tmp / "user")
        self.assertTrue(info["connected"])
        self.assertEqual(info["source"], "source")
        self.assertIsNone(info["exe"])
        built = source.parent / "build-win/hip/bin/radiance.exe"
        built.parent.mkdir(parents=True)
        built.touch()
        self.assertEqual(desktop_engine.source_executable(source), str(built))
        (source / "bin").mkdir()
        (source / "bin/radiance.exe").touch()
        self.assertEqual(desktop_engine.source_executable(source), str(source / "bin/radiance.exe"))
        command = desktop_engine.management_command(source, "serve", [], source=True)
        self.assertEqual(Path(command[0]), Path(sys.executable))
        toolchain = source.parent / ".toolchain/python/python.exe"
        toolchain.parent.mkdir(parents=True)
        toolchain.touch()
        command = desktop_engine.management_command(source, "serve", [], source=True)
        self.assertEqual(Path(command[0]), toolchain)
        self.assertEqual(desktop_engine.engine_for_worker(source, source), source)
        packaged, _ = make_engine(self.tmp / "worker-install")
        self.assertEqual(desktop_engine.engine_for_worker(packaged, source), packaged)
        with self.assertRaises(ValueError):
            desktop_engine.engine_for_worker(None, source)
        broken = self.tmp / "broken-worker"
        broken.mkdir()
        with self.assertRaises(ValueError):
            desktop_engine.engine_for_worker(broken, source)

    def test_alias_bind_uses_selected_engine(self):
        aliases = [{"from": "org/old", "to": "org/new", "verified": []}]
        _, engine = make_engine(self.tmp / "aliased", aliases=aliases)
        repo_aliases.bind(engine)
        self.assertEqual(repo_aliases.names("org/old")[0], "org/new")
        repo_aliases.bind(None)
        self.assertEqual(repo_aliases.names("org/old"), ["org/old"])

    def test_incompatible_component_contract_refused(self):
        packaged, _ = make_engine(self.tmp / "Brilliance")
        chosen, engine = make_engine(self.tmp / "Incompatible")
        user = self.tmp / "user"
        desktop_engine.write_selection(user, str(chosen))
        data = json.loads((engine / "MANIFEST.json").read_text(encoding="utf-8"))
        data["components"] = {"schema": 1, "individual_updates": False,
                              "items": {"engine": {"version": "99.0.0"}}}
        (engine / "MANIFEST.json").write_text(json.dumps(data), encoding="utf-8")

        def reject(manifest):
            raise ValueError("unsupported engine version 99.0.0")

        with mock.patch.object(desktop_engine, "_component_validator", return_value=reject):
            with self.assertRaises(desktop_engine.IncompatibleInstallation) as caught:
                desktop_engine.write_selection(user, str(chosen))
            message = str(caught.exception)
            self.assertIn("incompatible", message.lower())
            self.assertIn("unsupported engine version 99.0.0", message)
            self.assertIn("Settings", message)
            self.assertEqual(desktop_engine.read_selection(user), str(chosen))
            # The stale selection fails closed with the compatibility reason.
            info = desktop_engine.resolve_engine(SimpleNamespace(desktop=False, user_dir=user),
                                                 packaged, user)
            self.assertFalse(info["connected"])
            self.assertEqual(info["reason"], "incompatible-selection")
            self.assertIn("unsupported engine version 99.0.0", info["detail"])
            self.assertIn("Settings", info["detail"])

    def test_component_shared_files_required(self):
        root, engine = make_engine(self.tmp / "Shared")
        data = json.loads((engine / "MANIFEST.json").read_text(encoding="utf-8"))
        data["components"] = {"schema": 1, "individual_updates": False, "items": {}}
        (engine / "MANIFEST.json").write_text(json.dumps(data), encoding="utf-8")
        with mock.patch.object(desktop_engine, "_component_validator", return_value=lambda m: None):
            for name in desktop_engine.COMPONENT_FILES:
                with self.assertRaises(desktop_engine.IncompatibleInstallation) as caught:
                    desktop_engine.validate_installation(root)
                self.assertIn(name, str(caught.exception))
                path = engine / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("synthetic\n", encoding="utf-8")
            self.assertEqual(desktop_engine.validate_installation(root)[1], engine)

    def test_component_helper_comes_from_desktop_only(self):
        helper = Path(desktop_engine.__file__).resolve().parent.parent / "engine" / "components.py"
        if not helper.is_file():
            self.skipTest("Desktop component helper not staged yet")
        validator = desktop_engine._component_validator()
        self.assertTrue(callable(validator))
        self.assertEqual(getattr(validator, "__module__", None), "_desktop_engine_components")
        origin = validator.__globals__.get("__file__")
        if origin:
            self.assertEqual(Path(origin).resolve(), helper.resolve())
        root, engine = make_engine(self.tmp / "Hostile")
        (engine / "components.py").write_text(
            "raise RuntimeError('imported from selected installation')\n", encoding="utf-8")
        data = json.loads((engine / "MANIFEST.json").read_text(encoding="utf-8"))
        data["components"] = {"schema": 1}
        (engine / "MANIFEST.json").write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(desktop_engine.IncompatibleInstallation) as caught:
            desktop_engine.validate_installation(root)
        self.assertNotIn("imported from selected installation", str(caught.exception))

    def test_installed_version_reported_when_available(self):
        packaged, _ = make_engine(self.tmp / "Packaged", version="2026.12.29")
        chosen, engine = make_engine(self.tmp / "Chosen", version="2026.12.28")
        user = self.tmp / "user"
        options = SimpleNamespace(desktop=False, user_dir=user)
        self.assertEqual(desktop_engine.resolve_engine(options, packaged, user)["version"], "2026.12.29")
        desktop_engine.write_selection(user, str(chosen))
        self.assertEqual(desktop_engine.resolve_engine(options, packaged, user)["version"], "2026.12.28")
        data = json.loads((engine / "MANIFEST.json").read_text(encoding="utf-8"))
        data["brilliance"] = ""
        (engine / "MANIFEST.json").write_text(json.dumps(data), encoding="utf-8")
        self.assertIsNone(desktop_engine.resolve_engine(options, packaged, user)["version"])
        desktop_engine.write_selection(user, "")
        app = self.tmp / "Desktop-only"
        app.mkdir()
        info = desktop_engine.resolve_engine(SimpleNamespace(desktop=True, user_dir=user), app, user)
        self.assertIsNone(info["version"])

    def test_write_selection_rejects_quoted_explorer_path(self):
        chosen, _ = make_engine(self.tmp / "Quoted")
        user = self.tmp / "user"
        for raw in ('"' + str(chosen) + '"', str(chosen) + '"', '"' + str(chosen)):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    desktop_engine.write_selection(user, raw)
        self.assertIsNone(desktop_engine.read_selection(user))

    def test_desktop_engine_ui_state(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is unavailable")
        js = self.tmp / "ui"
        js.mkdir()
        (js / "package.json").write_text('{"type": "module"}\n', encoding="utf-8")
        (js / "dashboard.js").write_text(DESKTOP_ENGINE_JS_STUB, encoding="utf-8")
        (js / "desktop_engine.js").write_text(
            (DASH / "desktop_engine.js").read_text(encoding="utf-8"), encoding="utf-8")
        (js / "run.mjs").write_text(DESKTOP_ENGINE_UI_HARNESS, encoding="utf-8")
        saved = "C:\\Saved Brilliance"
        chosen = "C:\\Quoted Brilliance"
        browsed = "C:\\Browsed Brilliance"
        config = {
            "savedRoot": saved,
            "quotedRoot": '"' + chosen + '"',
            "chosenRoot": chosen,
            "browseRoot": browsed,
            "pick": browsed,
            "startup": {"connected": True, "selection": saved, "root": saved + "\\versions\\2026.12.29",
                         "source": "selected", "version": "2026.12.29", "detail": ""},
        }
        result = subprocess.run([node, str(js / "run.mjs"), json.dumps(config)],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
