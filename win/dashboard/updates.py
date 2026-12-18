"""Dashboard state and lifecycle around the Windows release updater."""

import json
import os
import re
import subprocess
import threading
from pathlib import Path

from user_data import disk_lock, load_json, store_json


def manifest_identity(package):
    try:
        manifest = json.loads((package / "MANIFEST.json").read_text(encoding="utf-8-sig"))
        version, commit, dirty = (manifest[key] for key in ("brilliance", "source_commit", "source_dirty"))
        if not isinstance(version, str) or not version or not isinstance(commit, str) or type(dirty) is not bool:
            return None
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return {"version": version, "commit": commit, "dirty": dirty, "kind": "package"}


def manifest_variant(package):
    """MANIFEST.json's "variant" ("" for the normal package): update.ps1 keeps a variant's check cache
    in update-check-<variant>.json, and treats a malformed name as "invalid-variant" as here."""
    try:
        variant = json.loads((package / "MANIFEST.json").read_text(encoding="utf-8-sig")).get("variant", "")
    except (OSError, ValueError, AttributeError):
        return ""
    if not variant:
        return ""
    if not isinstance(variant, str) or not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", variant):
        return "invalid-variant"
    return variant


def app_identity(package):
    checkout = package.parent
    if not (checkout / ".git").exists():
        return manifest_identity(package) or {"kind": "unavailable"}
    version = commit = ""
    try:
        config = (package / "cmake/RadWindows.cmake").read_text(encoding="utf-8")
        match = re.search(r'^set\(BRILLIANCE_VERSION "([^"]+)"', config, re.MULTILINE)
        version = match[1] if match else ""
    except OSError:
        pass
    try:
        result = subprocess.run(["git", "-C", str(checkout), "rev-parse", "--verify", "HEAD"],
                                capture_output=True, text=True, timeout=3,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode == 0:
            commit = result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {"kind": "checkout", "version": version, "commit": commit}


class Updates:
    def __init__(self, app, package, desktop):
        self.app = app
        self.package = package
        self.root = package.parent.parent if package.parent.name.lower() == "versions" else package
        self.desktop = desktop
        self.identity = app_identity(package)
        self.lock = threading.Lock()
        self.status_lock = threading.Lock()
        self.offer = {}
        self.offer_version = 0
        self.phase = "idle"
        self.error = ""
        self.installed = None
        self.updater = package / "libexec/brilliance/update.ps1"
        self.settings_file = self.root / "user/settings.json"
        self.notices_file = app.user / "dashboard/update-notifications.json"
        self.wake = threading.Event()
        self.notice_lock = threading.Lock()
        self.notified = set()
        self.notify = False
        if desktop:
            try:
                self.notify = load_json(self.notices_file, {}).get("enabled") is True
            except (OSError, ValueError):
                pass  # An unreadable opt-in never enables a notification.
        local = app.user / "dashboard/cache" if desktop else os.environ.get("LOCALAPPDATA")
        variant = manifest_variant(package)
        leaf = "update-check-%s.json" % variant if variant else "update-check.json"
        self.cache_file = Path(local) / "Brilliance" / leaf if local else None
        self.offer_stamp = None
        self.install_progress = ""

    def stamp(self):
        parts = []
        for path in (self.settings_file, self.cache_file):
            try:
                info = path.stat() if path else None
                parts.append((info.st_mtime_ns, info.st_size) if info else None)
            except OSError:
                parts.append(None)
        return tuple(parts)

    def preferences(self, body):
        channel, automatic = body.get("channel"), body.get("automatic")
        if "notify" in body and (not self.desktop or type(body["notify"]) is not bool):
            raise ValueError("Choose Windows notifications in Brilliance Desktop.")
        if channel not in ("stable", "prerelease") or type(automatic) is not bool:
            raise ValueError("Choose a release channel and whether to check automatically.")
        with self.lock:
            if self.identity["kind"] != "package" or self.phase != "idle" or self.offer.get("kind") == "scoop":
                raise ValueError("Update preferences are unavailable for this installation.")
            with disk_lock(self.settings_file.parent):
                try:
                    values = json.loads(self.settings_file.read_text(encoding="utf-8-sig"))
                except FileNotFoundError:
                    values = {}
                if not isinstance(values, dict) or type(values.get("schema", 1)) is not int or values.get("schema", 1) > 1:
                    raise ValueError("The existing user settings use an unsupported format.")
                backup = self.settings_file.with_name("settings.json.schema-0.bak")
                if values and "schema" not in values and not backup.exists():
                    backup.write_bytes(self.settings_file.read_bytes())
                values.update(schema=1, update_channel=channel, update_check=automatic)
                store_json(self.settings_file, values)
            if self.desktop and "notify" in body:
                with self.notice_lock:
                    self.notices_file.parent.mkdir(parents=True, exist_ok=True)
                    data = load_json(self.notices_file, {})
                    data["enabled"] = automatic and body["notify"]
                    store_json(self.notices_file, data)
                    self.notify = data["enabled"]
            self.offer_stamp = None
            self.offer_version += 1
            self.wake.set()

    def invoke(self, script, args, timeout=None):
        return subprocess.run(self.app.powershell(script, args), cwd=self.root,
                              stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8",
                              errors="replace", timeout=timeout, env=self.app.child_environment(),
                              creationflags=subprocess.CREATE_NO_WINDOW)

    def read_offer(self, mode):
        result = self.invoke(self.updater, ["-PackageDir", str(self.package), mode], timeout=20)
        if result.returncode:
            raise ValueError(result.stderr.strip() or "The Windows updater could not check for updates.")
        return json.loads(result.stdout)

    def background(self):
        if self.identity["kind"] != "package" or os.name != "nt":
            return
        threading.Thread(target=self._background, daemon=True).start()

    def _background(self):
        self.initial_check()
        # A Desktop left in the tray should also learn of new versions. The
        # updater enforces its daily attempt limit, including failed attempts.
        while self.desktop and not self.app.closing:
            self.wake.wait(3600 if self.notify else None)
            self.wake.clear()
            if not self.notify or self.app.closing:
                continue
            try:
                with self.lock:
                    if self.phase != "idle":
                        continue
                self.refresh_automatic(self.read_offer("-DashboardStatus"))
            except (OSError, ValueError, subprocess.TimeoutExpired):
                continue

    def refresh_automatic(self, initial):
        if not initial.get("automatic"):
            return
        result = self.invoke(self.updater, ["-PackageDir", str(self.package), "-StartRefresh", "-WaitRefresh"], 20)
        if result.returncode or not self.desktop or not self.notify:
            return
        # StartRefresh may have been throttled, or written only an attempt
        # marker. Never turn a previously cached offer into a fresh alert.
        fresh = self.read_offer("-DashboardStatus")
        checked, previous = fresh.get("checked"), initial.get("checked", 0)
        if type(checked) is int and type(previous) is int and checked > previous:
            self.notify_release(fresh)

    def notify_release(self, offer):
        if not self.desktop or not self.notify or self.identity["kind"] != "package":
            return
        candidate = offer.get("candidate")
        if (not isinstance(candidate, dict) or offer.get("kind") not in ("flat", "versioned")
                or offer.get("automatic") is not True or offer.get("outcome") != "available"
                or offer.get("stale") or offer.get("error") or candidate.get("checksum") is not True
                or offer.get("channel") not in ("stable", "prerelease")
                or (candidate.get("prerelease") and offer["channel"] != "prerelease")):
            return
        version = candidate.get("version")
        if (not isinstance(version, str) or len(version) > 64 or
                not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9a-zA-Z.-]+)?", version)):
            return
        try:
            with self.notice_lock:
                if (not self.notify or self.phase != "idle" or self.app.closing
                        or version in self.notified or self.installed):
                    return
                # A background refresh may finish after a channel change or opt-out.
                settings = json.loads(self.settings_file.read_text(encoding="utf-8-sig"))
                if (not isinstance(settings, dict) or settings.get("update_check") is not True
                        or settings.get("update_channel") != offer["channel"]):
                    return
                data = load_json(self.notices_file, {})
                seen = data.get("seen", [])
                if data.get("enabled") is not True or not isinstance(seen, list) or version in seen:
                    return
                if self.app.tray_request(f"UPDATE {version}"):
                    self.notified.add(version)
                    data["seen"] = [*seen, version]
                    store_json(self.notices_file, data)
        except (OSError, ValueError):
            pass  # Native alerts are optional. The in-app offer still works.

    def initial_check(self):
        try:
            if self.desktop and (self.root / "update-state.json").is_file():
                result = self.invoke(self.updater, ["-PackageDir", str(self.package), "-DashboardFinish"], 120)
                if result.returncode:
                    raise ValueError(result.stderr.strip() or "Could not finish removing the old flat package files.")
            with self.lock:
                if self.phase != "idle":
                    return
                self.offer_version += 1
                self.phase = "checking"
            stamp = self.stamp()
            initial = self.read_offer("-DashboardStatus")
            with self.lock:
                self.offer = initial
                self.offer_stamp = stamp
                self.phase = "idle"
            self.refresh_automatic(initial)
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            self.failed(error, only_if_idle=True)

    def failed(self, error, only_if_idle=False):
        with self.lock:
            if only_if_idle and self.phase not in ("idle", "checking"):
                return
            self.error = str(error)
            self.phase = "idle"

    def snapshot(self):
        if self.identity["kind"] == "package" and os.name == "nt":
            with self.status_lock:
                with self.lock:
                    stamp = self.stamp()
                    version = self.offer_version
                    stale = self.phase == "idle" and stamp != self.offer_stamp
                if stale:
                    offer = self.read_offer("-DashboardStatus")
                    with self.lock:
                        if self.phase == "idle" and self.offer_version == version and self.stamp() == stamp:
                            self.offer = offer
                            self.offer_stamp = stamp
        with self.app.lock:
            self.app.refresh()
            owned = bool(self.app.process or self.app.stage in ("launching", "downloading", "stopping"))
        with self.lock:
            return {"app": self.identity, "offer": self.offer, "phase": self.phase, "error": self.error,
                    "owned": owned, "installed": self.installed, "desktop": self.desktop,
                    "install_progress": self.install_progress, "notify": self.notify,
                    "launcher": str(self.root / "Brilliance Desktop.exe")}

    def schedule(self, action, body):
        with self.lock:
            if self.identity["kind"] != "package" or self.phase != "idle":
                raise ValueError("The updater is unavailable or already working.")
            token = body.get("confirmation")
            offer = self.offer.get("candidate") or {}
            if action == "install":
                if (self.offer.get("kind") not in ("flat", "versioned") or
                        self.offer.get("outcome") != "available" or not token or token != offer.get("confirmation")):
                    raise ValueError("Check for updates and confirm the current offer.")
            # An older status read may return after this operation is idle
            # again, even if the on-disk cache stamp did not change.
            self.offer_version += 1
            self.phase = "checking" if action == "check" else "installing"
            self.error = ""
            self.install_progress = ""
        operation = self.check if action == "check" else self.install
        args = () if action == "check" else (offer, body.get("drain") is True)
        threading.Thread(target=operation, args=args, daemon=action == "check").start()

    def check(self):
        try:
            offer = self.read_offer("-DashboardCheck")
            with self.lock:
                self.offer = offer
                self.offer_stamp = self.stamp()
                self.phase = "idle"
            self.notify_release(offer)
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            self.failed(error)

    def install(self, offered, drain):
        gated = False
        with self.app.lifecycle:
            try:
                current = self.read_offer("-DashboardCheck")
                fresh = current.get("candidate") or {}
                with self.lock:
                    self.offer = current
                    self.offer_stamp = self.stamp()
                if current.get("outcome") != "available" or fresh.get("confirmation") != offered["confirmation"]:
                    raise ValueError("The checked offer changed or became unavailable. Review the current result and confirm again.")
                if self.desktop:
                    # Check the new version and the rollback copy before draining or switching.
                    versions = (offered["version"], self.identity["version"])
                    extra = max(len(("/versions/" + v).encode("utf-16-le")) // 2 for v in versions)
                    if len(str(self.root).encode("utf-16-le")) // 2 > 146 - extra:
                        raise ValueError(f"Move the entire portable folder to a path of at most {146 - extra} "
                                         "characters before installing this update.")
                with self.app.lock:
                    if self.app.closing:
                        raise ValueError("Brilliance is closing.")
                    if self.app.benchmarks.active():
                        raise ValueError("Finish or cancel the active BetterBench run before updating.")
                    self.app.refresh()
                    if not drain and (self.app.process or self.app.stage in ("launching", "downloading", "stopping")):
                        raise ValueError("Confirm that Brilliance may stop the running model before installing.")
                    self.app.closing = gated = True
                if not self.app.start_drain():
                    raise ValueError(self.app.message or "A model is still running. Retry after it stops.")
                result = self.install_package(offered["confirmation"])
                if result.returncode == 3:
                    refreshed = self.read_offer("-DashboardCheck")
                    with self.lock:
                        self.offer = refreshed
                        self.offer_stamp = self.stamp()
                    raise ValueError("The checked offer changed. Review and confirm the new offer.")
                if result.returncode:
                    raise ValueError((result.stdout + "\n" + result.stderr).strip()[-3500:]
                                     or "The Windows updater could not install this package.")
                active = self.root / "current"
                installed = manifest_identity(active)
                checks = (active / "tools/dashboard.ps1", active / "bin/BrillianceDashboard.exe",
                          self.root / "Brilliance Desktop.exe", self.root / "Brilliance Server.cmd")
                if active.resolve().parent != (self.root / "versions").resolve():
                    raise ValueError("The updater did not select a version through the current junction.")
                if not installed or installed["version"] != offered["version"] or not all(p.is_file() for p in checks):
                    raise ValueError("Could not verify the active Dashboard and the desktop and server launchers after updating.")
                with self.lock:
                    self.installed = installed
                    self.phase = "installed"
            except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                if gated:
                    self.app.resume_after_failed_update()
                self.failed(error)

    def install_package(self, confirmation):
        args = self.app.powershell(self.package / "serve.ps1", ["-Update", "-ExpectedUpdate", confirmation])
        lines = []
        milestones = {"update: downloading": "Downloading package…", "update: SHA-256 checked": "Checking package files…",
                      "update: unpacked": "Switching versions…", "update: switched": "Checking the installed version…"}
        with subprocess.Popen(args, cwd=self.root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                              env=self.app.child_environment(), creationflags=subprocess.CREATE_NO_WINDOW) as proc:
            for line in proc.stdout:
                lines.append(line)
                for prefix, progress in milestones.items():
                    if line.startswith(prefix):
                        with self.lock:
                            self.install_progress = progress
                        break
            return subprocess.CompletedProcess(args, proc.wait(), "".join(lines), "")

    def reopen(self):
        with self.app.lifecycle, self.lock:
            if not self.desktop or self.phase != "installed":
                raise ValueError("There is no verified desktop update ready to reopen.")
            if manifest_identity(self.root / "current") != self.installed:
                raise ValueError("The active package changed. Open Brilliance Desktop.exe from the install folder.")
            self.phase = "reopening"
