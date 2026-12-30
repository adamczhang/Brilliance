"""Read-only profile discovery for Server and Setup. Never infer live cache activity."""
from . import model_files, profile_index, settings


OFFLOAD = {
    "pinned": "pinned host RAM",
    "stream": "RAM streaming through pinned buffers, with file fallback",
    "disk": "file streaming through pinned buffers, no ordinary RAM expert store",
    "vram": "VRAM only",
}
CACHE = {"dynamic": "dynamic", "fixed": "fixed placement"}


def _display(root, path):
    # An arbitrary YAML with the same basename may have completely different settings.
    if path.parent == (root / "profiles").absolute():
        return profile_index.describe(path.stem)
    return None


def recommendation(root, name):
    """Keep the recommendation's identity and order, changing only its presentation."""
    stem = model_files.canonical_profile(name)
    if (root / "profiles" / (stem + ".yaml")).is_file():
        display = profile_index.describe(stem)
        if display:
            folder = settings.user_dir(root) / "profiles"
            for key in (stem, display["canonical"]):
                if (folder / (key + ".yaml")).is_file():
                    return display["canonical"], "Custom override. Review it with -ProfileInfo before use."
            return display["canonical"], display["label"]
    return name, ""


def _policies(display):
    if not display["offload"]:
        return ("No expert offloading options for this preset.",)
    policy = OFFLOAD[display["offload"]]
    if display.get("automatic_fallback"):
        policy += " (automatic file fallback allowed)"
    if not display["cache"]:
        return (f"Expert offloading: {policy}",)
    return (f"Expert offloading: {policy}",
            f"Dynamic expert caching: {CACHE.get(display['cache'], 'unspecified')}")


def _specs(display):
    parts = [display["model"], display["quant"], display["hardware"], *display["features"]]
    for key, unit in (("budget_mib", "MiB GPU budget"), ("context", "tokens"), ("slots", "slots")):
        if display[key] is not None:
            parts.append(f"{display[key]:,} {unit}")
    return " | ".join(part for part in parts if part)


def launch_report(root, path):
    display = _display(root, path)
    if not display:
        return []
    return [f"serve: {display['label']} ({display['canonical']})",
            "serve: Profile policy only, before overrides. " + " | ".join(_policies(display))]


def list_profiles(root, search):
    user = settings.user_dir(root)
    sources = {folder.absolute(): source for folder, _, source in model_files.profile_sources(root, user)}
    terms = search.casefold().split()
    count = 0
    print("Installed profiles (configured policies only). Earlier names still work.")
    for path in model_files.profile_paths(root, user):
        path = path.absolute()
        display = _display(root, path)
        if display:
            name = display["canonical"]
            summary = display["label"] + " | " + " | ".join(_policies(display))
            keywords = _specs(display) + " " + (display.get("credit") or "")
        else:
            name = path.stem
            summary = sources[path.parent]
            keywords = profile_index.resolve(name)
            if summary == "Custom":
                alias = profile_index.describe(keywords)
                if alias:
                    name = alias["canonical"]
                    summary += " override"
        haystack = " ".join((name, path.stem, summary, keywords)).casefold()
        if all(term in haystack for term in terms):
            print(f"  {name}\n    {summary}")
            count += 1
    if not count:
        raise ValueError("No matching profiles. Try -ListProfiles without a filter or check the profiles folder.")
    print(f"Inspect a profile with {settings.CLI} -ProfileInfo <name>.")
    return 0


def info(root, path, *, explicit=False):
    display = _display(root, path)
    print(f"YAML: {path}")
    if display:
        print(display["label"])
        print("Name:", display["canonical"])
        if path.stem != display["canonical"]:
            print("Earlier name:", path.stem)
        print(_specs(display))
        if display.get("credit"):
            print("Credit:", display["credit"])
        print("Profile policy before overrides")
        for policy in _policies(display):
            print("  " + policy)
        print("Actual placement and cache activity depend on the running server and workload.")
    else:
        print("No built-in metadata for this file. Review its YAML for configured policies.")
    # Preserve an explicit choice in the suggested command, even when a
    # same-named user profile would shadow the built-in by name.
    name = display["canonical"] if display and not explicit else f'"{path}"'
    if (path.suffix.lower() in (".yaml", ".yml")
            and model_files.pipeline_required(path.read_text(encoding="utf-8-sig"))):
        print(fr"Use tools\serve-pipe.ps1 -Profile {name} -First <buses> -Last <buses> for this pipeline.")
    else:
        print(f"Check the configuration with {settings.CLI} {name} -Check")
    return 0
