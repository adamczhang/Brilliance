"""Private entry point for the Windows package. Run with python -I -B."""
import json
import sys
from pathlib import Path


def help_text(root):
    from engine import model_files, profile_cli

    print("Brilliance Server runs the production API for local AI models.\n")
    print('  "Brilliance Server.cmd" -ListProfiles [search]     e.g. -ListProfiles qwen')
    print('  "Brilliance Server.cmd" -ProfileInfo <name or YAML path>')
    print('  "Brilliance Server.cmd" <profile> [switches]')
    print('  "Brilliance Server.cmd" -Model <local.rad> [-Check]')
    print('  "Brilliance Server.cmd" -Setup [-Profile <name>]')
    print('  "Brilliance Server.cmd" -Show\n')
    print("Use a listed name, earlier name or explicit YAML path. Your profile copies take priority.")
    print("Discovery runs offline. -Check validates a profile and -Advise compares memory plans.")
    print("Expert offloading sets where experts can live. Dynamic expert caching controls whether")
    print("the cached experts can change. See the running server for actual placement and activity.\n")
    print("Recommended profiles:")
    path = root / "libexec/brilliance/recommended.json"
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = [data.get("first_test") or {}, *data.get("recommended", [])]
        shown = set()
        for row in rows:
            profile = model_files.canonical_profile(row.get("profile"))
            if not profile or profile in shown:
                continue
            name, label = profile_cli.recommendation(root, profile)
            print("  " + name + ("  " + label if label else ""))
            shown.add(profile)
            stream = profile + "-stream"
            if stream not in shown and (root / "profiles" / (stream + ".yaml")).is_file():
                name, _ = profile_cli.recommendation(root, stream)
                print(f"    Optional expert streaming (less pinned memory, may be slower): {name}")
                shown.add(stream)
    else:
        print("  See", root / "profiles")
    print("\nRead README.txt and docs\\SERVER.md for setup and API examples.")
    if (root / "Brilliance Desktop.exe").is_file():
        print("For local chat, double-click Brilliance Desktop.exe.")
    return 0


def main(root, argv):
    cmd, *args = argv or ["help"]
    if cmd == "help" or cmd == "serve" and len(args) == 1 and args[0].lower() in ("-?", "--help", "-help"):
        return help_text(root)
    if cmd == "serve":
        from engine import serve
        return serve.main(root, args)
    if cmd == "hfget":
        from engine import hfget
        return hfget.main(args)
    if cmd == "support":
        from engine import support
        return support.main(root, args)
    if cmd == "update":
        from engine import update
        return update.main(root, args)
    if cmd in ("stop", "reload", "background", "pipeline"):
        from engine import processes
        return processes.main(root, cmd, args)
    raise ValueError("Unknown management command. Run Brilliance Server.cmd for help.")


if __name__ == "__main__":
    # Keep the path through current intact. Settings and updates distinguish the
    # active junction from a detached version. Never import from the caller's cwd.
    package = Path(__file__).absolute().parent.parent
    sys.path.insert(0, str(package))
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.reconfigure(encoding="utf-8", errors="backslashreplace", line_buffering=True)
    try:
        sys.exit(main(package, sys.argv[1:]))
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Brilliance: {error}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
