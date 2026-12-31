"""Plain-language causes for a model load that failed, read from the launcher and server logs.

Only error-looking lines are matched (an engine "E " line, a launcher "stopped:" line, or a line that
says error, failed, cannot or could not), so informational lines that mention memory or files don't
decide the cause. Try CAUSES against errors first, then launcher advisories. When no
pattern matches, the Dashboard keeps "See the server log".
"""
import re

ENGINE_ERROR = re.compile(r"^\s*E(?:\[[^\]]*\])?\s+")
# model_files reports successful substitutions as "serve: the ... is not there; ...".
# The replacement verb can wrap mid-word. Keep genuine stops and fetch failures.
RESOLVED_PATH = re.compile(r"^serve: the .* is not there;|\bis not there;\s*(?:using\b|serving\b|$)", re.I)
ERROR_LINE = re.compile(r"^\s*(?:\[?error\]?|fatal)|\b(?:error|errors|failed|fails|failure|cannot|can't|could not|"
                        r"refus\w*|stopped:|throw|exception|out of memory|no such|not there|is missing|not enough|"
                        r"does not fit|already in use|invalid|no kernel library|plugin home)\b", re.I)

PS_AT = re.compile(r"^At .+:\d+ char:\d+$")
PS_AT_END = re.compile(r"\.ps1:\d+ char:\d+$")
PS_SCRIPT = re.compile(r"^\S+\.ps1 : ")
# The rest of a PowerShell error record after its message: the caret lines and the category lines.
WRAPPED_TAIL = re.compile(r"^(?:\+ |\+$|~+$|CategoryInfo|FullyQualifiedErrorId|[A-Za-z]+Id\s*:)")

# The planner prints unit rows underneath DID NOT FIT without an E prefix.
POOL_FULL = re.compile(r"the host pool is full and no --weights-disk-tier was given", re.I)
COMMIT_PLAN = re.compile(r"planned Windows commit ([\d.]+ GiB) across ranks .*?Available system commit "
                         r"([\d.]+ GiB|unknown)", re.I)
COMMIT_HELP = ("Check Committed under Task Manager > Performance > Memory. Close other programs or reduce "
               "the context. If the limit is too low, allow Windows to grow the page file.")


def pool_refusal(lines):
    failed = False
    for line in lines:
        if line.strip() == "DID NOT FIT":
            failed = True
        elif failed and POOL_FULL.search(line) and re.match(r"^\s*\d+ x ", line):
            return line.strip()
    return None


# (key, pattern, what happened, what to do next)
CAUSES = (
    ("port", re.compile(r"port is already in use|cannot bind [^\s:]+:\d+|only one usage of each socket address|"
                        r"address already in use|WSAEADDRINUSE", re.I),
     "Another program is already using the engine port.",
     "Stop the other server, or choose another Engine port under Advanced."),
    # serve-bg.ps1 refuses a bin, profile or log path with '!' or '%' (cmd /v:on would expand it).
    ("path", re.compile(r"can't start from a folder whose path contains ! or %", re.I),
     "Brilliance can't start from a folder whose path contains ! or %.",
     "Move or rename the folder."),
    ("key", re.compile(r"invalid api key|API mode needs a user-managed key|-ApiKey takes|The API key must be|"
                       r"API key file could not be read|is not set in this shell, so there is no key", re.I),
     "The local API key couldn't be used.",
     "Check the API key reference under Advanced, or turn the local API off."),
    # A plugin the profile needs is not in this Brilliance: the manager's checks before the start (a kernels:
    # name with no DLL, the ERNIE-5.5 or Looper plugin home, the Looper adapter), the engine's warning for a
    # kernels: name that matches no library, and its refusal of a plugin built for another ABI.
    ("plugin", re.compile(r"needs the kernel plugin (?P<plugin>[\w.-]+)|"
                          r"names '(?P<plugin2>[\w.-]+)', which is no kernel library|"
                          r"has no (?P<plugin3>ERNIE-5\.5|Looper) plugin home|"
                          r"(?P<adapter>Looper adapter) .* (?:is (?:not there|missing)\b|has no .*\.json beside it)|"
                          r"plugin '(?P<plugin4>[^']+)' was built against ABI version", re.I),
     "This model needs the {plugin}, which this Brilliance is missing.",
     "Extract the full Brilliance Server ZIP into a new folder. Check the startup log for the missing file "
     "and see whether security software quarantined it."),
    ("architecture", re.compile(r"no architecture plugin claims|architecture plugin '[^']*' is not loaded|"
                                r"no plugin named", re.I),
     "This Brilliance has no architecture plugin for this model.",
     "Choose a model supported by the connected Brilliance Server."),
    ("commit", re.compile(r"\berror\s+1455\b", re.I),
     "Windows could not commit memory for this load (error 1455).", COMMIT_HELP),
    ("commit", re.compile(r"commit is what ran short", re.I),
     "The allocation needed more memory than Windows could still commit.", COMMIT_HELP),
    ("commit", COMMIT_PLAN, "", COMMIT_HELP),
    ("commit", re.compile(r"host memory check \[commit\]", re.I),
     "Brilliance could not verify that the load fits within the Windows commit limit.", COMMIT_HELP),
    ("job-object", re.compile(r"host memory check \[job-object\]", re.I),
     "Brilliance could not verify that the load fits the Windows job's memory limit.",
     "Check the memory limit set by the program that started Brilliance."),
    ("pin-cap", re.compile(r"host memory check \[(?:proc-cap|pin-override|job-limit)\]|"
                           r"process-per-card: (?:rank \d+|the job) would pin ", re.I),
     "The load exceeds the pinned memory limit for this process or job.",
     "Choose a profile with a smaller host pool or a smaller model."),
    ("memory-reading", re.compile(r"host memory check \[(?:unknown-ram|unknown-budget)\]|"
                                  r"process-per-card: the machine's available memory could not be read", re.I),
     "Brilliance could not read the available RAM or the Windows shared memory budget.",
     "Retry the load. If it fails again, save the startup log."),
    ("no-devices", re.compile(r"host memory check \[no-devices\]", re.I),
     "The engine cannot see any GPUs.", "Check your GPU selection and driver."),
    ("staging", re.compile(r"no [\d.]+ [KMGT]iB pinned staging window", re.I),
     "The loader could not pin a temporary buffer in system RAM.",
     "Check both Available and Committed under Task Manager > Performance > Memory. "
     "Save the main and per-card logs before retrying."),
    ("pin", re.compile(r"rad_dev_alloc\([^)]+ pinned\):|hipHost(?:Malloc|Register).*out ?of ?memory", re.I),
     "Windows could not pin system memory for the load.",
     "Check available RAM, Windows commit and any memory limit set by the program that started Brilliance."),
    ("allocation", re.compile(r"though the card had room for it|the card is not what refused it", re.I),
     "Windows refused an allocation even though the card reported enough free memory.",
     "Check Windows commit and any memory limit set by the program that started Brilliance."),
    ("missing-file", re.compile(r"the (?:drafter|weight sidecar|chat template) of .* is missing\b", re.I),
     "Brilliance couldn't find a companion file for this profile.",
     "Restore the file named in the startup log. For a missing drafter, you can also turn off drafting."),
    ("missing-file", re.compile(r"-Model .*: no such|directio: cannot open|tokenizer: cannot open|"
                                r"\bis not there\b|stopped: .* is missing|cannot open as safetensors|"
                                r"no such file", re.I),
     "A model file is missing or can't be opened.",
     "Download the model again or open Models → Installed → Model file and select Replace…"),
    ("host-pool", POOL_FULL,
     "The model weights exceed the GPU and host pool capacity. Disk offload is disabled.",
     "Choose a smaller model or a profile that allows disk offload."),
    ("host-ram", re.compile(r"needs more system memory|host memory check \[(?:host-floor|physical-now)\]|"
                            r"ranks together need [\d.]+ GiB of host memory|"
                            r"pinned host memory|needs the host memory it pins|"
                            r"not enough (?:system |host )?(?:RAM|memory to pin)|host memory .*(?:short|not enough)", re.I),
     "This PC doesn't have enough free system RAM for this model.",
     "Close other programs and try again, or choose a smaller model."),
    ("vram", re.compile(r"(?:hipMalloc|GPU|VRAM|card \d+).*out ?of ?memory|"
                        r"out ?of ?memory.*(?:GPU|VRAM|card \d+)|"
                        r"on card \d+: (?:the driver has .* left to give|this process already uses .*video-memory budget)|"
                        r"does not fit (?:in )?(?:VRAM|GPU memory)|not enough (?:VRAM|GPU memory)|"
                        r"vram alone would not be enough", re.I),
     "The model doesn't fit in the GPU memory of the chosen card.",
     "Choose a smaller model or a profile that uses more GPUs, or lower the token count under Context."),
    ("memory", re.compile(r"out of memory|OutOfMemory|the job does not fit", re.I),
     "The load could not fit in memory. The log does not identify which limit was reached.",
     "Check available RAM, Windows commit and GPU memory. Save the main and per-card logs before retrying."),
    ("incomplete-load", re.compile(r"staged weight\(s\) were never delivered", re.I),
     "The loader stopped before it delivered all model weights.",
     "Check the first error in the main log and save it with the per-card logs before retrying."),
)


def explain(log_text, limit=400, *, rank_errors=()):
    """The likely cause of a failed load: {cause, summary, next, line}, or None when no known pattern
    matches. Reads the last `limit` lines plus the current launch's per-card errors."""
    if not isinstance(log_text, str):
        return None
    lines = [line.strip() for line in log_text.splitlines()[-limit:] if line.strip()]
    # The manager prefixes errors with "Brilliance:". Older logs can contain wrapped script exceptions.
    errors, advisories = [], []
    for n, line in enumerate(lines):
        if line.startswith(("serve: WARNING: the ", "serve: note: model ")):
            # A missing drafter can be optional. A renamed multi-model file is
            # suggested but not selected. Neither should hide a later refusal.
            advisories.append(line)
        elif RESOLVED_PATH.search(line) and "stopped:" not in line.lower():
            continue
        elif (line.startswith("Brilliance: ") or ENGINE_ERROR.match(line) or ERROR_LINE.search(line)
              or PS_SCRIPT.match(line) or (n + 1 < len(lines) and PS_AT.match(lines[n + 1]))):
            errors.append(line)
    # serve.ps1 started by the app (-Background) writes a thrown message wrapped at the console's width,
    # one phrase split over several lines ("... needs" / "the kernel plugin ktqi ..."). Each such message
    # is also read whole: the lines before its "At <script>:..." line back to the launcher's previous line
    # (a "serve:" line), an engine line or the previous exception, joined. Later entries in `errors` are
    # tried first.
    def at_line(i):   # "At <script>:<line> char:<n>", itself wrapped when the path is long
        return i < len(lines) and (PS_AT.match(lines[i]) or (
            lines[i].startswith("At ") and i + 1 < len(lines) and PS_AT_END.search(lines[i + 1])))
    for n in range(1, len(lines)):
        if not at_line(n):
            continue
        k = n - 1
        while k > 0 and n - k < 16 and not lines[k - 1].startswith(("serve:", "+ ", "+CategoryInfo", "I ", "W ", "E ", "radiance:")) \
                and not at_line(k - 1) and not PS_AT_END.search(lines[k - 1]) and not WRAPPED_TAIL.match(lines[k - 1]):
            k -= 1
        if k < n - 1:
            errors.append(" ".join(lines[k:n]))
    pool = pool_refusal(lines)
    if pool:
        errors.append(pool)
    errors.extend(rank_errors)
    return _match_cause(errors) or _match_cause(advisories)


def _match_cause(errors):
    for key, pattern, summary, step in CAUSES:
        for line in reversed(errors):
            match = pattern.search(line)
            if match:
                if pattern is COMMIT_PLAN:
                    if match[2].lower() == "unknown":
                        summary = f"The load needs {match[1]} of Windows commit. The available amount could not be read."
                        step = "Retry the load. If the reading still fails, save the startup log."
                    else:
                        summary = f"The load needs {match[1]} of Windows commit across all cards. Only {match[2]} is available."
                elif key == "plugin":
                    summary, step = plugin_summary(match, summary, step)
                elif key == "host-pool":
                    missing = re.search(r"^(\d+) x .*?\((\d+(?:\.\d+)? [KMGT]iB)\): the host pool", line)
                    if missing:
                        summary = (f"{missing[1]} weight units ({missing[2]}) could not fit in the GPU "
                                   "and host pool. Disk offload is disabled.")
                elif key == "host-ram":
                    room = re.search(r"room for pins: (\d+(?:\.\d+)? [KMGT]iB)\b", line)
                    if room:
                        summary += f" Only {room[1]} is available for pinned memory at startup."
                return {"cause": key, "summary": summary, "next": step, "line": line[:300]}
    return None


def plugin_summary(match, summary, step):
    """The plugin cause names what is missing: a kernel plugin by its file's stem, a plugin home by its
    project, or the Looper's adapter (a model file the user downloads, not part of Brilliance)."""
    found = match.groupdict()
    if found.get("adapter"):
        return ("Brilliance couldn't find the Looper adapter or its configuration.",
                "Check the startup log for the file name. Keep the .safetensors file and matching .json together. "
                "Download missing files or set looper-adapter: to the local .safetensors path (docs\\LOOP.md).")
    if found.get("plugin3"):
        return summary.format(plugin=f"{found['plugin3']} plugin home"), step
    name = found.get("plugin") or found.get("plugin2") or found.get("plugin4") or ""
    name = re.split(r"[\\/]", name)[-1]
    name = re.sub(r"(?i)\.dll$", "", name)
    return summary.format(plugin=f"{name} plugin" if name else "plugin"), step
