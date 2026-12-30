"""Windows service operations. Dry runs display the same ordered steps we execute.

Keep the historical dry-run labels for callers that inspect the plan. Only native
commands, Win32 calls and Python file operations run, without a shell.
"""
from __future__ import annotations

import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import dataclass
from functools import partial
import ntpath
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import subprocess
import time

from . import profile_index
from .processes import is_source_tree
from .settings import SERVER_VIEW, user_dir

if os.name == "nt":
    import winreg

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    adv = ct.WinDLL("advapi32", use_last_error=True)
    ptr = ct.c_void_p
    kernel.CreateFileW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ptr, wt.DWORD, wt.DWORD, wt.HANDLE]
    kernel.CreateFileW.restype = wt.HANDLE
    kernel.CloseHandle.argtypes = [wt.HANDLE]
    kernel.LocalFree.argtypes = [ptr]
    kernel.LocalFree.restype = ptr
    kernel.GetFileAttributesW.argtypes = [wt.LPCWSTR]
    kernel.GetFileAttributesW.restype = wt.DWORD
    kernel.GetDriveTypeW.argtypes = [wt.LPCWSTR]
    adv.GetSecurityInfo.argtypes = [wt.HANDLE, wt.DWORD, wt.DWORD, ptr, ptr, ptr, ptr, ptr]
    adv.GetSecurityInfo.restype = wt.DWORD
    adv.GetSecurityDescriptorControl.argtypes = [ptr, ptr, ptr]
    adv.GetAce.argtypes = [ptr, wt.DWORD, ptr]
    adv.ConvertSidToStringSidW.argtypes = [ptr, ptr]
    adv.OpenSCManagerW.argtypes = [wt.LPCWSTR, wt.LPCWSTR, wt.DWORD]
    adv.OpenSCManagerW.restype = wt.HANDLE
    adv.OpenServiceW.argtypes = [wt.HANDLE, wt.LPCWSTR, wt.DWORD]
    adv.OpenServiceW.restype = wt.HANDLE
    adv.QueryServiceStatusEx.argtypes = [wt.HANDLE, wt.DWORD, ptr, wt.DWORD, ptr]
    adv.CloseServiceHandle.argtypes = [wt.HANDLE]


SYSTEM = "S-1-5-18"
ADMINS = "S-1-5-32-544"
USERS = "S-1-5-32-545"
TRUSTED = {SYSTEM, ADMINS, "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464"}
SERVICES = "SYSTEM\\CurrentControlSet\\Services\\"
REPARSE = stat.FILE_ATTRIBUTE_REPARSE_POINT
DIRECTORY = stat.FILE_ATTRIBUTE_DIRECTORY


def _attributes(path):
    """Read the link itself. Access denied must never look like a missing folder."""
    attrs = kernel.GetFileAttributesW(str(path))
    if attrs == 0xFFFFFFFF:
        error = ct.get_last_error()
        if error in (2, 3):  # FILE_NOT_FOUND, PATH_NOT_FOUND
            return None
        raise ct.WinError(error)
    return attrs


def _sid(address):
    value = ct.c_wchar_p()
    if not address or not adv.ConvertSidToStringSidW(address, ct.byref(value)):
        raise ct.WinError(ct.get_last_error())
    try:
        return value.value
    finally:
        kernel.LocalFree(value)


@dataclass(frozen=True)
class _Security:
    owner: str
    protected: bool
    grants: tuple  # (SID, rights, inherit-only) for every allow ACE


def _security(path):
    # READ_CONTROL, share read/write/delete, OPEN_EXISTING, BACKUP_SEMANTICS
    # (directories) and OPEN_REPARSE_POINT (a junction's own security).
    handle = kernel.CreateFileW(str(path), 0x20000, 7, None, 3, 0x02200000, None)
    if handle == ct.c_void_p(-1).value:
        raise ct.WinError(ct.get_last_error())
    owner, acl, descriptor = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
    try:
        # SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION
        error = adv.GetSecurityInfo(handle, 1, 5, ct.byref(owner), None, ct.byref(acl),
                                    None, ct.byref(descriptor))
        if error:
            raise ct.WinError(error)
    finally:
        kernel.CloseHandle(handle)
    try:
        if not acl.value:
            raise OSError("no discretionary access control list")
        control, revision = wt.WORD(), wt.DWORD()
        if not adv.GetSecurityDescriptorControl(descriptor, ct.byref(control), ct.byref(revision)):
            raise ct.WinError(ct.get_last_error())
        grants = []
        # ACL.AceCount is the WORD at offset 4. Count every grant even if
        # a deny might cancel it. Never silently ignore an unfamiliar ACE.
        for index in range(wt.WORD.from_address(acl.value + 4).value):
            ace = ct.c_void_p()
            if not adv.GetAce(acl, index, ct.byref(ace)):
                raise ct.WinError(ct.get_last_error())
            kind, flags = (ct.c_ubyte * 2).from_address(ace.value)
            if kind == 1:  # ACCESS_DENIED_ACE
                continue
            if kind != 0:
                raise OSError(f"unsupported ACL entry type {kind}")
            # ACCESS_ALLOWED_ACE: ACE_HEADER, ACCESS_MASK, SidStart
            rights = wt.DWORD.from_address(ace.value + 4).value
            grants.append((_sid(ace.value + 8), rights, bool(flags & 8)))
        return _Security(_sid(owner), bool(control.value & 0x1000), tuple(grants))
    finally:
        kernel.LocalFree(descriptor)


def _unsafe(permissions, content):
    if permissions.owner not in TRUSTED:
        return f"is owned by {permissions.owner}"
    # On ancestors, veto replacing/removing children or changing permissions.
    # Within the package also veto creating files and writing data/attributes.
    mask = 0x100D0040 | (0x40000116 if content else 0)
    for sid, rights, inherit_only in permissions.grants:
        if inherit_only or sid in TRUSTED or sid in ("S-1-3-0", "S-1-3-4"):
            continue  # CREATOR OWNER and OWNER RIGHTS refer to the trusted owner
        if rights & mask:
            return f"can be changed by {sid}"
    return None


def _path_issues(trees, folders):
    """Inspect every ancestor and link, then every file in each code tree."""
    issues = []

    def inspect(path, content):
        attrs = None
        try:
            if path == path.parent and kernel.GetDriveTypeW(str(path)) != 3:
                raise OSError("not a fixed local drive")
            attrs = _attributes(path)
            if attrs is None:
                raise OSError("it is not there")
            why = _unsafe(_security(path), content or attrs & REPARSE)
        except (OSError, ValueError) as exc:
            attrs, why = None, f"cannot be checked: {exc}"
        if why and f"{path} {why}" not in issues:
            issues.append(f"{path} {why}")
        return attrs

    def resolve(path):
        # Path.resolve would silently skip the ACLs on 'current' and its parents.
        for _ in range(32):
            path = PureWindowsPath(ntpath.normpath(path))
            if not re.fullmatch(r"[A-Za-z]:\\", path.anchor):
                issues.append(f"{path} cannot be checked: it is not a full path on a local drive")
                return None
            here = PureWindowsPath(path.anchor)
            for index, part in enumerate(path.parts):
                if index:
                    here /= part
                attrs = inspect(here, False)
                if attrs is None:
                    return None
                if attrs & REPARSE:
                    try:
                        target = os.readlink(here)
                    except OSError as exc:
                        issues.append(f"{here} link target cannot be read: {exc}")
                        return None
                    if target.startswith(("\\\\?\\", "\\??\\")):
                        target = target[4:]
                        if not re.match(r"^[A-Za-z]:[\\/]", target):
                            issues.append(f"{here} link target is not on a lettered local drive")
                            return None
                    if not target:
                        issues.append(f"{here} link target cannot be read")
                        return None
                    path = here.parent.joinpath(target, *path.parts[index + 1:])
                    break
            else:
                return here
        issues.append(f"{path} cannot be checked: too many links")

    for folder in folders:
        real = resolve(folder)
        if real:
            inspect(real, True)
    seen = set()
    for tree in trees:
        real = resolve(tree)
        if not real:
            continue
        if real == real.parent:
            issues.append(f"{real} is a whole drive, not a program folder")
            continue
        todo = [real]
        while todo and len(issues) < 5:
            path = todo.pop()
            if str(path) in seen:
                continue
            seen.add(str(path))
            attrs = inspect(path, True)
            if attrs is None:
                continue
            if attrs & REPARSE:
                issues.append(f"{path} is a link inside the program's folders")
            elif attrs & DIRECTORY:
                try:
                    todo.extend(path / entry for entry in os.listdir(path))
                except OSError as exc:
                    issues.append(f"{path} cannot be checked: {exc}")
    return issues


def machine_home():
    """SCM inherits the machine's plugin path, never the installing user's."""
    if os.name != "nt":
        return ""
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment") as key:
            value, kind = winreg.QueryValueEx(key, "RADIANCE_HOME")
            return winreg.ExpandEnvironmentStrings(value) if kind == winreg.REG_EXPAND_SZ else value
    except FileNotFoundError:
        return ""


def _code_issues(exe, homes, extra):
    if not re.fullmatch(r"[A-Za-z]:\\", exe.anchor):
        return [f"{exe} cannot be checked: it is not a full path on a local drive"]
    top = exe.parent.parent
    # The native fetch hook runs engine/manage.py with runtime/python. The
    # process-per-card supervisor lives under runtime/brt in that same package.
    supervisor = exe.parent.name.lower() == "brt" and top.name.lower() == "runtime"
    if supervisor:
        top = top.parent
    trees = [exe.parent]
    for path in (top / "libexec", top / "share", top / "engine", top / "runtime", top / "bin"):
        if path in trees:
            continue
        try:
            if _attributes(path) is not None:
                trees.append(path)
        except OSError as exc:
            return [f"{path} cannot be checked: {exc}"]
    folders = [top]
    if not supervisor and top / "engine" not in trees and top / "runtime" not in trees:
        # An uninstalled CMake binary can dispatch the fetch hook into a
        # checkout outside the audited program tree. Never follow that pointer
        # on behalf of LocalSystem, or allow its creation by an ordinary user.
        cmake = top / "CMakeFiles"
        locator = cmake / "brilliance-source.txt"
        try:
            if _attributes(top / "CMakeCache.txt") is not None and _attributes(cmake) is not None:
                if _attributes(locator) is not None:
                    return [f"{locator} selects unaudited development code. Use a packaged service binary"]
                folders.append(cmake)
        except OSError as exc:
            return [f"{locator} cannot be checked: {exc}"]
    trees.extend(home for home in homes if home)
    return _path_issues(trees + extra, folders)


def _check_code(exe, env, homes, extra, dry=False):
    home = env.get("RADIANCE_HOME") or machine_home()
    issues = _code_issues(exe, home.split(";") if home else homes, extra)
    if not issues:
        return
    message = ("the service would run as LocalSystem from files another account can change, "
               "or that cannot be checked:\n    " + "\n    ".join(issues) +
               "\n  Install from a package an administrator unpacked under Program Files, "
               "or correct the permissions yourself (the installer does not change them).")
    if dry:
        print("serve: WARNING: -Install would refuse this: " + message)
    else:
        raise RuntimeError("refusing to register the service: " + message)


def _installed_issues(name, directory):
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, SERVICES + name) as key:
            image, kind = winreg.QueryValueEx(key, "ImagePath")
            if kind == winreg.REG_EXPAND_SZ:
                image = winreg.ExpandEnvironmentStrings(image)
            try:
                entries = winreg.QueryValueEx(key, "Environment")[0]
            except FileNotFoundError:
                entries = []
        match = re.match(r'^\s*(?:"([^"]+)"|(.+?\.exe)(?=\s|$))', image, re.I)
        if not match:
            return ["its program path cannot be read from the registry"]
        home = next((s[14:] for s in entries if s.upper().startswith("RADIANCE_HOME=")), "")
        return _code_issues(PureWindowsPath(match[1] or match[2]), (home or machine_home()).split(";"), [directory])
    except (OSError, ValueError, TypeError) as exc:
        return [f"it cannot be checked: {exc}"]


def _write_environment(name, entries):
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, SERVICES + name, 0, winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(key, "Environment", 0, winreg.REG_MULTI_SZ, entries)


def _status(name):
    """Return (state, pid), or None only for ERROR_SERVICE_DOES_NOT_EXIST."""
    manager = adv.OpenSCManagerW(None, None, 1)  # SC_MANAGER_CONNECT
    if not manager:
        raise ct.WinError(ct.get_last_error())
    try:
        service = adv.OpenServiceW(manager, name, 4)  # SERVICE_QUERY_STATUS
        if not service:
            error = ct.get_last_error()
            if error == 1060:
                return None
            raise ct.WinError(error)
        try:
            status = (wt.DWORD * 9)()  # SERVICE_STATUS_PROCESS
            needed = wt.DWORD()
            if not adv.QueryServiceStatusEx(service, 0, status, ct.sizeof(status), ct.byref(needed)):
                raise ct.WinError(ct.get_last_error())
            states = ("Unknown", "Stopped", "StartPending", "StopPending", "Running",
                      "ContinuePending", "PausePending", "Paused")
            return states[status[1]], status[7]
        finally:
            adv.CloseServiceHandle(service)
    finally:
        adv.CloseServiceHandle(manager)


def _name(profile, explicit):
    stem = re.sub(r"\.ya?ml$", "", ntpath.basename(profile), flags=re.I)
    # Both public names and legacy names must manage the same installed service.
    # An explicit file retains its own basename, even after it has been removed.
    if ntpath.dirname(profile) in ("", "custom", "red", "experimental") and not Path(profile).is_file():
        stem = profile_index.resolve(stem)
    name = explicit or "Brilliance-" + re.sub(r"[^A-Za-z0-9._-]", "-", stem)
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,200}", name):
        raise RuntimeError(f"-Name '{name}': a service name here is letters, digits, '.', '_' and '-'")
    # Never grant Users read access to the key directory through a name alias.
    if (name.endswith(".") or name.lower() == "keys" or
            re.fullmatch(r"(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?", name, re.I)):
        raise RuntimeError(f"-Name '{name}' is reserved. Choose a different service name.")
    return name, stem


def _admin(action):
    if not ct.windll.shell32.IsUserAnAdmin():
        raise RuntimeError(f"{action} needs an elevated shell (Run as administrator). "
                           "-WhatIf prints what it would do without one.")


def _system(exe):
    return Path(os.environ["SystemRoot"]) / "System32" / exe


def _run(command, env=None):
    return subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace",
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _native(command, env, ok):
    result = _run(command, env)
    for line in result.stdout.strip().splitlines():
        print("     " + line)
    if result.returncode not in ok:
        raise RuntimeError(f"{Path(command[0]).name} exited with {result.returncode}")


def _quoted(text):
    # PowerShell also recognizes typographic single quotes as delimiters.
    return "'" + re.sub(r"['\u2018-\u201b]", r"\g<0>\g<0>", str(text)) + "'"


def _remove_command(root, profile, custom_name):
    """PowerShell command for the checkout or the install's stable launcher."""
    launcher = root / "serve.cmd" if is_source_tree(root) else user_dir(root).parent / "Brilliance Server.cmd"
    # cmd expands %VAR% even in quotes. Uninstall only needs the service
    # identity, so use the installed YAML's name and pin the original -Name.
    if re.search(r'[%"\r\n<>|]', profile):
        custom_name, _ = _name(profile, custom_name)
        profile = custom_name + ".yaml"
    # A leading dash on a file name would be parsed as a switch.
    if profile.startswith("-"):
        profile = ".\\" + profile
    command = f"& {_quoted(launcher.absolute())}"
    # PowerShell drops the quotes around a space-free native argument. Keep
    # them through cmd.exe as well for paths such as R&D.yaml.
    if " " not in profile and re.search(r"[&()^]", profile):
        command += f' --% "{profile}" -Uninstall'
        if custom_name:
            command += f' -Name "{custom_name}"'
        return command
    command += f" {_quoted(profile)} -Uninstall"
    if custom_name:
        command += f" -Name {_quoted(custom_name)}"
    return command


class _Steps:
    def __init__(self):
        self.items = []

    def note(self, label):
        self.items.append((label, None, ""))

    def add(self, label, fn, *args, body=""):
        self.items.append((label, partial(fn, *args), body))

    def native(self, *command, env=None, ok=(0,)):
        argv = list(map(str, command))
        self.add(subprocess.list2cmdline(argv), _native, argv, env, ok)

    def perform(self, action, dry):
        if dry:
            print(f"serve: {action} -WhatIf: these steps would run, in order, "
                  "from an elevated shell. Nothing was changed.")
        number = 0
        for label, run, body in self.items:
            if run is None:
                if dry:
                    print("     # " + label)
                continue
            number += 1
            print(f"{number:3}  {label}")
            if dry:
                for line in body.splitlines():
                    print("       | " + line)
            else:
                run()


def _safe_dir(path, users_read=None):
    attrs = _attributes(path)
    if attrs is None or attrs & REPARSE or not attrs & DIRECTORY:
        raise RuntimeError(f"refusing: {path} must be a folder, not a junction, symbolic link or file")
    acl = _security(path)
    if acl.owner not in (SYSTEM, ADMINS):
        raise RuntimeError(f"refusing: {path} is owned by {acl.owner}, not Administrators or SYSTEM")
    if users_read is None:
        return
    if not acl.protected:
        raise RuntimeError(f"refusing: {path} still inherits its permissions")
    for sid, rights, _ in acl.grants:
        # FileSystemRights.ReadAndExecute | Synchronize
        if sid in (SYSTEM, ADMINS) or (users_read and sid == USERS and not rights & ~0x1200A9):
            continue
        raise RuntimeError(f"refusing: {path} also grants {sid} rights {rights:#x}")


def _protect(steps, path, users_read):
    icacls = _system("icacls.exe")
    if _attributes(path) is None:
        # No exist_ok. Fail if someone created the directory in the meantime.
        steps.add(f"Create directory {path}", path.mkdir)
        steps.native(icacls, path, "/setowner", "*" + ADMINS)
    else:
        steps.add(f"Check current permissions on {path}", _safe_dir, path)
    grants = [f"*{SYSTEM}:(OI)(CI)F", f"*{ADMINS}:(OI)(CI)F"]
    if users_read:
        grants.append(f"*{USERS}:(OI)(CI)RX")
    steps.native(icacls, path, "/inheritance:r", "/grant:r", *grants)
    # Explicit grants can survive icacls. Read back before writing anything.
    steps.add(f"Verify protected permissions on {path}", _safe_dir, path, users_read)


def _write_new(path, text):
    # Never inherit an existing file's ACEs, follow a link or truncate a hard link.
    with path.open("xb") as stream:
        stream.write(text.encode("utf-8"))


def _replace(steps, path, text, key_var=""):
    attrs = _attributes(path)
    if attrs is not None:
        if attrs & (REPARSE | DIRECTORY):
            raise RuntimeError(f"refusing: {path} is a link or a folder. Remove it and run again")
        steps.add(f"Remove existing file {path}", path.unlink)
    label = f"key from {key_var} (value hidden)" if key_var else "profile"
    steps.add(f"Write {label} to {path}", _write_new, path, text,
              body="" if key_var else text)


def _wait_stopped(name, directory, timeout, remove):
    start, report = time.monotonic(), 10
    while True:
        status = _status(name)
        elapsed = time.monotonic() - start
        if not status or status[0] == "Stopped":
            print(f"     stopped after {elapsed:.0f} s")
            return
        state, pid = status
        if elapsed >= timeout:
            raise RuntimeError(f"{name} is still {state} after {timeout} s. It was NOT deleted and "
                               "NOT killed: a process with work on a GPU is never ended by force. "
                               f"Its log says what the drain waits on ({directory}). brl-stacks {pid} "
                               "shows where it waits. Once stopped, retry in elevated PowerShell:\n"
                               f"  {remove}")
        if elapsed >= report:
            print(f"     {state}, {elapsed:.0f} s after the stop", flush=True)
            report += 10
        time.sleep(0.5)


def _delete(name):
    # Recheck even if the service was stopped when we planned the removal.
    status = _status(name)
    if status and status[0] != "Stopped":
        raise RuntimeError(f"{name} is {status[0]}. It was NOT deleted and NOT killed.")
    _native([str(_system("sc.exe")), "delete", name], None, (0,))


def _remove_key(path):
    _safe_dir(path.parent.parent, True)
    _safe_dir(path.parent, False)
    path.unlink()


def uninstall(root: Path, args) -> int:
    name, _ = _name(args.profile, args.name)
    if not args.whatif:
        _admin("-Uninstall")
    data = Path(os.environ["ProgramData"]) / "Brilliance"
    directory = data / name
    key = data / "keys" / (name + ".key")
    status = _status(name)
    if not status:
        suffix = "; -Uninstall would do nothing" if args.whatif else ""
        print(f"serve: there is no service {name}{suffix}")
        if key.exists():
            print(f"  (its key file {key} is still there. Remove it by hand if the service is gone for good)")
        return 0 if args.whatif else 1
    steps = _Steps()
    if status[0] != "Stopped":
        steps.note("stop it: the engine drains (ends its requests, releases the cards), then exits")
        if status[0] != "StopPending":
            steps.native(_system("sc.exe"), "stop", name, ok=(0, 1062))
        steps.add(f"Wait up to {args.waits} seconds for {name} to stop", _wait_stopped,
                  name, directory, args.waits, _remove_command(root, args.profile, args.name))
    steps.add(subprocess.list2cmdline([_system("sc.exe"), "delete", name]), _delete, name)
    if key.exists():
        steps.add(f"Remove service key file {key}", _remove_key, key)
    steps.note(f"kept: {directory} (the YAML and the logs)")
    if not args.whatif:
        print(f"serve: removing the service {name}")
    steps.perform("-Uninstall", args.whatif)
    if not args.whatif:
        print(f"serve: {name} removed. Its YAML and logs are still in {directory}")
    return 0


def _environment(plan):
    # Match the launcher's precedence, including explicit removals. Never
    # serialize the shell environment or file-backed keys in the registry.
    values = {"HIP_VISIBLE_DEVICES": None}
    if cache := os.environ.get("BRILLIANCE_HF_CACHE"):
        values["BRILLIANCE_HF_CACHE"] = cache
    api = plan["apikey"] or ""
    if api and not re.fullmatch(r"off|env:[A-Za-z_][A-Za-z0-9_]*", api, re.I):
        raise RuntimeError("-ApiKey takes 'off', 'env:NAME' or 'file:PATH' "
                           "(a key itself does not belong on a command line)")
    for name, value in plan["env"].items():
        name = name.upper()
        if value and name != "BRILLIANCE_SERVER_API_KEY" and re.search("KEY|TOKEN|SECRET|PASSWORD", name):
            raise RuntimeError(f"{name} looks like a secret. A key goes through -ApiKey env:NAME")
        values[name] = value
    # Only the validated reference can reach the public registry or step list.
    values["BRILLIANCE_SERVER_API_KEY"] = api
    values["HIP_VISIBLE_DEVICES"] = plan["mask"]
    child = {name.upper(): value for name, value in os.environ.items()}
    child.update(values)
    if not values.get("RADIANCE_HOME"):
        child["RADIANCE_HOME"] = machine_home()
    child.update({name.upper(): value for name, value in plan.get("secret_env", {}).items()})
    entries = [f"{name}={value}" for name, value in values.items() if value not in (None, "")]
    return entries, {k: str(v) for k, v in child.items() if v not in (None, "")}


def _profile_copy(yaml, source):
    # Keep the exact bytes (minus a BOM) and line endings except for routing
    # paths, which must still refer to the original profile's directory.
    original = source.decode("utf-8-sig")
    extra = []

    def absolute(match):
        value = (match[2] or match[3] or match[4]).strip()
        if not value:
            return match[0]
        path = Path(os.path.abspath(yaml.parent / value))
        if not path.is_file():
            raise RuntimeError(f"Missing expert-profile for {yaml} at {path}. "
                               "Restore the file from the matching package.")
        extra.append(path)
        return f'{match[1]}expert-profile: "{path.as_posix()}"'

    pattern = (r'''^([ \t]+)expert-profile:[ \t]*(?:"([^"\r\n]+)"|'([^'\r\n]+)'|([^#'"\r\n]+?))'''
               r"[ \t]*(?:#[^\r\n]*)?(?=\r?$)")
    return re.sub(pattern, absolute, original, flags=re.M | re.I), extra


def _server_view(exe, yaml, env, override):
    child = env.copy()
    if override:
        child["BRILLIANCE_SERVER_API_KEY"] = override
    else:
        child.pop("BRILLIANCE_SERVER_API_KEY", None)
    result = _run([str(exe), "--config", str(yaml), "--check"], child)
    unset = re.search(r"--api-key-env: (\S+) is unset", result.stdout)
    if result.returncode:
        if not override and unset:
            return "", "", "", "", unset[1]
        raise RuntimeError(f"radiance refuses the profile {yaml}:\n{result.stdout.strip()}")
    view = SERVER_VIEW.search(result.stdout)
    if not view:
        raise RuntimeError(f"radiance did not report a server listener and API key source for {yaml}")
    if not override and view[5].startswith("in the file"):
        raise RuntimeError("the profile holds an API key itself (api-key:), and the service's copy "
                           "would be readable by every local user. Remove it and use -ApiKey env:NAME "
                           "or -ApiKey off")
    key = re.match(r"env (\S+)", view[5])
    return view[1], view[2], view[3], view[4], key[1] if key else ""


def _listener(plan, env):
    exe, yaml, api = plan["exe"], plan["yaml"], plan["apikey"] or ""
    key_var = key = ""
    if api.lower().startswith("env:"):
        key_var = api[4:]
        key = env.get(key_var.upper())
        if not key:
            raise RuntimeError(f"-ApiKey env:{key_var}: {key_var} is not set in this shell, "
                               "so there is no key to give the service. Set it and run again")
        if "\n" in key or "\r" in key:
            raise RuntimeError(f"-ApiKey env:{key_var}: the key is more than one line")
    # A literal in the public YAML must be refused even under -ApiKey off.
    file_key = _server_view(exe, yaml, env, "")[4]
    host, host_from, port, port_from, _ = _server_view(exe, yaml, env, api or "off")
    if not api and file_key:
        print(f"serve: the profile names api-key-env: {file_key}. The service (LocalSystem) reads it "
              f"from the SYSTEM environment. -ApiKey env:{file_key} would store this shell's value "
              "in a key file only SYSTEM and Administrators can read instead.")
    source = key_var if api else file_key
    key_info = f"API key from {source}" if source else "no API key"
    print(f"serve: the service will listen on {host} port {port} "
          f"(host from {host_from}, port from {port_from}), {key_info}")
    if not source and host.lower() not in ("127.0.0.1", "localhost", "::1"):
        print(f"serve: the service will listen on {host} with no API key: whatever reaches that port can use it")
    if settings := plan.get("from_settings"):
        print("serve: the service takes these as this start would (settings.json and the environment), "
              "into its own environment: " + "; ".join(settings))
    return host, port, key_var, key


def install(root: Path, args, plan: dict) -> int:
    profile, exe, yaml = plan["profile"], plan["exe"], plan["yaml"]
    name, stem = _name(profile, args.name)
    if not args.whatif:
        _admin("-Install")
    data = Path(os.environ["ProgramData"]) / "Brilliance"
    directory, keys = data / name, data / "keys"
    config, key_file = directory / (name + ".yaml"), keys / (name + ".key")
    remove = _remove_command(root, profile, args.name)
    if _status(name):
        issues = _installed_issues(name, directory)
        if issues:
            print(f"serve: WARNING: the installed service {name} runs as LocalSystem from files another "
                  "account can change, or that cannot be checked:\n    " + "\n    ".join(issues) +
                  f"\n  Remove it in elevated PowerShell:\n    {remove}\n"
                  "  Then install from a package an administrator "
                  "unpacked under Program Files.")
        raise RuntimeError(f"a service {name} is installed already: remove it first in elevated PowerShell:\n"
                           f"  {remove}")

    entries, child = _environment(plan)
    source = yaml.read_bytes()
    text, expert_files = _profile_copy(yaml, source)
    code = (exe, child, plan["homes"], expert_files)
    _check_code(*code, dry=args.whatif)
    host, port, key_var, key = _listener(plan, child)
    if yaml.read_bytes() != source:
        raise RuntimeError(f"The profile {yaml} changed during validation. Run -Install again.")

    log = Path(os.path.abspath(args.log)) if args.log else directory / (name + ".log")
    command = [exe, "--service", name, "--config", config]
    if args.log:
        command.extend(["--log", log])
    if key_var:
        command.extend(["--env-from-file", f"{key_var}={key_file}"])
    if args.stoptimeouts != 180:
        command.extend(["--stop-timeout", str(args.stoptimeouts)])
    image = subprocess.list2cmdline(command)
    if "%" in image:
        print("serve: note: the service's command line has a %. The SCM expands %NAME% at startup.")

    steps = _Steps()
    steps.note(f"the folders: {data} and {directory} (SYSTEM and Administrators full control, local users read)")
    _protect(steps, data, True)
    _protect(steps, directory, True)
    if key_var:
        steps.note(f"the key folder: {keys} (SYSTEM and Administrators only)")
        _protect(steps, keys, False)
    steps.note(f"the YAML the service runs: a copy of the profile {yaml}. Edit this copy and reload "
               "(docs/SERVER.md in the ZIP) to change a model")
    _replace(steps, config, text)
    if key_var:
        steps.note(f"the key: never printed. The service sets {key_var} from this file")
        _replace(steps, key_file, key, key_var)
    steps.note("radiance reads the YAML with the service's BRILLIANCE_SERVER_* values (no card is used)")
    steps.native(exe, "--config", config, "--check", env=child)
    steps.note("checked again just before the service exists: only administrators can change what it runs")
    steps.add(f"Check service code permissions in {exe.parent}", _check_code, *code)

    sc = _system("sc.exe")
    start = "demand" if args.manual else "delayed-auto"
    steps.note(f"the service: LocalSystem, its own process, start type {start}")
    steps.native(sc, "create", name, "binPath=", image, "start=", start, "DisplayName=", f"Brilliance ({stem})")
    steps.native(sc, "description", name, f"Brilliance (radiance) local inference server: {stem}. docs/SERVER.md")
    # sc.exe drops an empty action and SCM repeats the final action forever.
    # Use radiance's ChangeServiceConfig2W helper with an explicit final 'none'.
    steps.note("recovery: none, ever (-NoRestart)" if args.norestart else
               "recovery: the first failure in a day restarts it after 2 minutes, every later one does nothing")
    steps.native(exe, "--service-config", name, "--failure-actions", 86400,
                 "none/0" if args.norestart else "restart/120000,none/0")
    steps.note("a non-zero exit nobody asked for is a failure too (a requested stop never is)")
    steps.native(exe, "--service-config", name, "--failure-actions-flag", 1)
    timeout = max(180, args.stoptimeouts)
    steps.note(f"at shutdown the SCM waits up to {timeout} s (PRESHUTDOWN) for the drain")
    steps.native(exe, "--service-config", name, "--preshutdown-ms", timeout * 1000)
    if entries:
        steps.note("the service's environment (not secret: readable by local users)")
        steps.add(f"Set registry Environment (REG_MULTI_SZ) for {name}: " + ", ".join(entries),
                  _write_environment, name, entries)
    steps.native(sc, "qfailure", name)
    if not args.whatif:
        print(f"serve: installing the service {name}")
    if args.whatif:
        steps.note(f"To remove after installation, run in elevated PowerShell: {remove}")
    steps.perform("-Install", args.whatif)
    if not args.whatif:
        address = "127.0.0.1" if host in ("", "0.0.0.0", "::") else host
        if ":" in address:
            address = f"[{address}]"
        print(f"serve: installed {name}. It is not started yet. Use elevated PowerShell:")
        print(f"  start:   sc.exe start {name}")
        print(f"  ready:   http://{address}:{port}/health   (a model takes minutes to load)")
        print(f"  log:     {log}")
        print(f"  stop:    sc.exe stop {name}    (the drain, never a kill)")
        print(f"  remove:  {remove}")
        if host.lower() not in ("127.0.0.1", "localhost", "::1"):
            print(f"  the LAN: allow TCP port {port} for {exe} on the private network only.")
    return 0
