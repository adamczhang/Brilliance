"""Developer build/check selection for win/build.py. No release gate uses this shortcut.

Use the warm tree's default closure (including PCHs), compiler include records,
link rules and actual CTest commands. Missing evidence means full validation.
Separate runbook jobs are advice for the scheduler, never commands to execute here.
"""

from collections import defaultdict
import json
import os
from pathlib import Path
import re
import subprocess


_INVENTORY = {"upstream_inventory_test", "public_tree_test", "docs_check_reference_test"}
_DOCS = {"docs_check_known_issues_test", "install_tools_test"}
_PROFILES = {"profile_index_test", "profile_cli_test", "sandbox_profile_test", "install_tools_test",
             "dashboard_profile_fit_test", "dashboard_profile_settings_test", "dashboard_density_test",
             "ppc_choose_test", "desktop_dashboard_test", "verified_models_test",
             "serve_sandbox_test", "deprecated_models_test"}
_DESKTOP = {"desktop_engine_test", "desktop_dashboard_test", "dashboard_package_files_test",
            "dashboard_qol_test", "dashboard_profile_fit_test", "dashboard_profile_settings_test",
            "dashboard_benchmarks_test", "dashboard_model_plugins_test", "dashboard_repo_alias_test",
            "dashboard_swa_kv_bf16_test", "dashboard_ktq_packs_test", "dashboard_host_memory_test",
            "dashboard_machine_report_test", "dashboard_density_test", "upi_chat_test", "extra_chat_test"}
_ENGINE = {"components_test", "model_files_test", "engine_settings_test", "serve_decisions_test",
           "serve_processes_test", "hfget_management_test", "service_management_test",
           "update_management_test", "update_feed_test", "update_verify_test", "support_test",
           "profile_cli_test", "profile_index_test", "desktop_engine_test", "desktop_dashboard_test",
           "dashboard_profile_fit_test", "dashboard_model_plugins_test", "dashboard_ktq_packs_test",
           "dashboard_package_files_test"}
_TOOLS = {
    "docs_check": _DOCS, "recommended_quants": _PROFILES, "sandbox_profile": _PROFILES,
    "scoop_manifest": {"install_tools_test"}, "stage_components": {"components_test"},
    "model_catalog": {"model_catalog_test", "dashboard_profile_fit_test"},
    "plugin_families": {"plugin_families_test", "dashboard_model_plugins_test"},
    "verified_models": {"verified_models_test", "desktop_dashboard_test"},
    "upstream_inventory": {"upstream_inventory_test"},
    "gate_check_lib": {"gate_runner_test"}, "update_policy": {"update_feed_test", "update_verify_test"},
}
_TEST_NAMES = {
    "dashboard_test": "desktop_dashboard_test", "hfget_test": "hfget_management_test",
    "serve_service_test": "service_management_test", "rank_timing_test": "rank_timing_log_test",
}
_NATIVE = {".c", ".cc", ".cpp", ".cxx", ".hip", ".h", ".hpp", ".hxx", ".hh", ".inc", ".inl"}


def _output(cwd, *cmd):
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, check=True)
    return result.stdout.decode("utf-8")


def _changes(repo, base):
    # A single tree comparison covers both index and working copy. Disable
    # rename detection so the deleted side can never disappear from the plan.
    commit = _output(repo, "git", "rev-parse", "--verify", "--end-of-options", base + "^{commit}").strip()
    changes = _output(repo, "git", "diff", "--name-status", "-z", "--no-renames",
                      "--no-ext-diff", commit, "--").split("\0")
    others = _output(repo, "git", "ls-files", "--others", "--exclude-standard", "-z").split("\0")
    if changes.pop() or others.pop() or len(changes) % 2:
        raise ValueError("incomplete git output")
    return dict(zip(changes[1::2], changes[::2])) | dict.fromkeys(others, "A")


def _closure(edges, roots):
    seen = set()
    pending = list(roots)
    while pending:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            pending.extend(edges.get(node, ()))
    return seen


def _key(path):
    return os.path.normpath(path.replace("\\", "/")).replace("\\", "/").casefold()


def _manifest(build):
    """Read only CMake's single-config Ninja edges. Reject unfamiliar syntax."""
    inputs, objects, links = defaultdict(set), set(), {}
    with (build / "build.ninja").open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("subninja ") or (line.startswith("include ") and
                                                line.strip() != "include CMakeFiles/rules.ninja"):
                raise ValueError("unsupported split Ninja graph")
            if not line.startswith("build "):
                continue
            # Keep escaped spaces inside one filename. CMake emits an absolute
            # duplicate of generated outputs using cmake_ninja_workdir.
            line = line[6:].replace("${cmake_ninja_workdir}", "").replace("$ ", "\0").replace("$:", ":")
            if "$" in line:
                raise ValueError("unsupported Ninja path or continuation")
            left, right = line.split(": ", 1)
            rule, *deps = right.split()
            outputs = [_key(token.replace("\0", " ")) for token in left.split() if token != "|"]
            if rule in {"RERUN_CMAKE", "VERIFY_GLOBS"}:
                continue
            if not outputs or "|@" in deps:
                raise ValueError("unsupported Ninja edge")
            dependencies = {_key(token.replace("\0", " ")) for token in deps if token not in {"|", "||"}}
            for output in outputs:
                inputs[output].update(dependencies)
            if "_COMPILER__" in rule:
                objects.add(outputs[0])
            elif "_LINKER__" in rule:
                links[outputs[0]] = rule.split("_LINKER__", 1)[1].removesuffix("_RelWithDebInfo")
            elif rule not in {"phony", "CUSTOM_COMMAND", "HELP", "CLEAN"}:
                raise ValueError(f"unrecognized Ninja rule {rule}")
    active = _closure(inputs, ["all"])
    if not objects.intersection(active) or not active.intersection(links):
        raise ValueError("incomplete default Ninja graph")
    return inputs, objects & active, {out: name for out, name in links.items() if out in active}


def _compiler_edges(build, objects, wanted, listing):
    """Find all direct and transitive includes, including files compiled as sources elsewhere."""
    remaining = objects.copy()
    users = defaultdict(set)
    by_leaf = {item.rsplit("/", 1)[-1] for item in wanted}
    current = None
    count = 0
    for line in listing.splitlines():
        if line.startswith("    "):
            count -= 1
            if current:
                path = line[4:].replace("\\", "/").casefold()
                if path.rsplit("/", 1)[-1] in by_leaf:
                    key = _key(os.path.join(str(build), path))
                    if key in wanted:
                        users[key].add(current)
        elif line:
            if count:
                raise ValueError("truncated Ninja dependency record")
            match = re.fullmatch(r"(.+): #deps (\d+), deps mtime \d+ \((VALID|STALE)\)", line)
            if not match:
                raise ValueError("unexpected Ninja dependency record")
            current = _key(match[1])
            count = int(match[2])
            if current not in objects:
                current = None
            elif not count or match[3] != "VALID":
                raise ValueError(f"stale dependencies for {current}")
            else:
                remaining.discard(current)
    if remaining or count:
        raise ValueError(f"incomplete Ninja dependencies ({len(remaining)} missing)")
    return users


def _native(repo, flavor, paths, targets, checks, runbooks, reasons):
    build = repo / "build-win" / flavor
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8")
    values = dict(re.findall(r"^(\w+):\w+=(.*)$", cache, re.M))
    if (values["CMAKE_GENERATOR"] != "Ninja" or values["CMAKE_BUILD_TYPE"] != "RelWithDebInfo"
            or Path(values["CMAKE_HOME_DIRECTORY"]).resolve() != repo
            or Path(values["CMAKE_CACHEFILE_DIR"]).resolve() != build
            or values["RAD_WITH_HIP"] != ("ON" if flavor == "hip" else "OFF")):
        raise ValueError("wrong tree, generator or flavor")
    inputs, objects, links = _manifest(build)
    wanted = {_key(str(repo / path)): path for path in paths}
    tools = repo / ".toolchain"
    users = _compiler_edges(build, objects, wanted, _output(build, tools / "ninja/ninja.exe", "-t", "deps"))
    for out, deps in inputs.items():
        for dep in deps:
            users[dep].add(out)
    affected = set()
    for key, path in wanted.items():
        reached = _closure(users, [key])
        if not reached.intersection(links):
            raise ValueError(f"no linked consumer of {path} in {flavor}")
        reasons.append(f"{path} reaches {len(objects & reached)} compilation outputs and "
                       f"{len(reached.intersection(links))} linked outputs")
        affected.update(reached)
    outputs = affected.intersection(links)
    for out in outputs:
        alias = links[out]
        if not re.fullmatch(r"[\w.+-]+", alias, re.ASCII) or out not in inputs.get(alias.casefold(), ()):
            raise ValueError(f"unknown CMake target for {out}")
        targets.add(alias)
    providers = affected & {"brl-engine", "brl-ktq"}
    targets.update(providers)
    if providers or any(out.endswith(".dll") for out in outputs):
        checks.update({"shipped_plugins_test", "plugin_test", "dashboard_profile_fit_test",
                       "plugin_families_test", "package_inventory_test"})
    if "brl-ktq" in providers or any(p.startswith("plugin/ktq/") for p in paths):
        checks.update({"ktq_bundle_test", "dashboard_ktq_packs_test", "ktqi_moe_host_test"})
    if "brl-engine" in providers:
        checks.update({"engine_quiet_test", "radiance_subcommands_test"})
    # Match every command argument, including executable paths passed to
    # script tests via -DEXE=... and all tests sharing a rad_suite_* binary.
    tests = json.loads(_output(build, tools / "cmake/bin/ctest.exe", "--show-only=json-v1"))["tests"]
    binaries = {_key(str(build / out)) for out in outputs}
    # compat_dl opens the sibling .dll for a missing .so. CTest uses both spellings.
    binaries |= {path.removesuffix(".dll") + ".so" for path in binaries if path.endswith(".dll")}
    matched = set()
    for test in tests:
        if not isinstance(test, dict) or not re.fullmatch(r"[\w.+-]+", test["name"], re.ASCII):
            raise ValueError("invalid CTest entry")
        args = {_key(arg.split("=", 1)[-1]) for arg in test.get("command", [])}
        if not args.intersection(binaries):
            continue
        labels = {p["name"]: p["value"] for p in test.get("properties", [])}.get("LABELS", [])
        if "gpu" in labels:
            runbooks.add("device-test")
        elif test["name"] == "oot_plugins":
            runbooks.add("oot-plugins")
        else:
            matched.add(test["name"])
    if not tests or not (matched or providers or any(out.endswith(".dll") for out in outputs)):
        raise ValueError("no corresponding CTest or provider checks")
    checks.update(matched)


def _hip_source(path, ext):
    return ext == ".hip" or (ext in _NATIVE and path.startswith(("libr4d/", "libr3d/", "kernelcommon/")))


def _required_runbooks(changes, runbooks, reasons):
    # A full host suite cannot replace these jobs. Scan even added or deleted
    # files before any one change can force a fallback.
    for name in changes:
        path = name.replace("\\", "/")
        ext = Path(path).suffix.lower()
        if path.startswith(("plugin/", "arch/")):
            runbooks.add("oot-plugins")
        if path.startswith("win/app/"):
            runbooks.add("desktop-package")
        if _hip_source(path, ext):
            runbooks.update({"hip-build", "device-test"})
        if path.startswith("core/ppc/") and ext in _NATIVE:
            runbooks.add("host-build")
    if "host-build" in runbooks:
        reasons.append("core/ppc also requires the separate brt_ppc_host_regression target on host")


def select(repo: Path, flavor: str, *, base: str = "HEAD", paths: list[str] | None = None,
           release: bool = False) -> dict:
    """Return a JSON-ready plan. full overrides both lists. Explicit paths simulate edits."""
    targets, checks, runbooks = set(), set(), set()
    reasons, names = [], []
    full = False
    try:
        if release:
            runbooks.add("release-kit")
            raise ValueError("release validation always requires every mandatory gate")
        if flavor not in {"host", "hip"}:
            raise ValueError("unknown build flavor")
        repo = Path(repo).resolve()
        changes = _changes(repo, base) if paths is None else dict.fromkeys(paths, "M")
        names = sorted(changes)
        _required_runbooks(changes, runbooks, reasons)
        native = []
        for name, status in changes.items():
            path = name.replace("\\", "/")
            if (not path or ":" in path or any(part in {"", ".", ".."} for part in path.split("/"))
                    or status not in {"M", "A"}):
                raise ValueError(f"unsupported change {status} {name}")
            file = Path(path)
            ext = file.suffix.lower()
            if file.name == "CMakeLists.txt" or ext == ".cmake":
                raise ValueError(f"build graph change {path}")
            if path.startswith("win/app/") and ext in _NATIVE | {".ps1", ".py", ".rc", ".ico", ".manifest",
                                                               ".cmd", ".md", ".txt"}:
                checks.update(_DESKTOP)
            elif path.startswith("win/dashboard/") and ext in {".js", ".py", ".css", ".html"}:
                checks.update(_DESKTOP)
            elif path.startswith("win/profiles/") and ext in {".yaml", ".json"}:
                checks.update(_PROFILES)
                if status == "A":
                    runbooks.add("host-suite")
            elif ext == ".md":
                checks.update(_DOCS)
                if path == "docs/OPS.md":
                    checks.add("ops_doc")
            elif path.startswith("win/engine/") and ext == ".py":
                checks.update(_ENGINE)
            elif file.parent == Path("win/tools") and ext == ".py" and file.stem in _TOOLS:
                checks.update(_TOOLS[file.stem])
            elif file.parent in {Path("win/tools"), Path("win/tests")} and ext == ".py":
                test = file.stem.removesuffix("_test") + "_test"
                if file.parent == Path("win/tests"):
                    test = _TEST_NAMES.get(test, test)
                registration = (repo / "win/tests/CMakeLists.txt").read_text(encoding="utf-8")
                if not re.search(r"\b" + re.escape(test) + r"\b", registration) or (
                        file.parent == Path("win/tests") and not file.stem.endswith("_test")):
                    raise ValueError(f"no known Python check for {path}")
                checks.add(test)
            elif ext in _NATIVE and status == "M":
                native.append(path)
                if _hip_source(path, ext):
                    checks.add("gpu_kernel_audit")
            else:
                raise ValueError(f"unmapped change {path}")
        if names:
            checks.update(_INVENTORY)
            if native:
                _native(repo, flavor, native, targets, checks, runbooks, reasons)
            if len(native) != len(names):
                reasons.append("non-native changes use the corresponding Windows contract checks")
        else:
            reasons.append("no changed paths")
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, TypeError) as error:
        full = True
        targets.clear()
        checks.clear()
        runbooks.add("host-suite")
        reasons.append(f"full validation required ({error})")
    return dict(full=full, paths=names, targets=sorted(targets), checks=sorted(checks),
                runbooks=sorted(runbooks), reasons=reasons)
