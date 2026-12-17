"""Plain-language causes for a model load that failed, read from the launcher and server logs.

Only error-looking lines are matched (an engine "E " line, a launcher "stopped:" line, or a line that
says error, failed, cannot or could not), so informational lines that mention memory or files don't
decide the cause. The first cause in CAUSES that matches wins. Nothing here is a promise: when no
pattern matches, the Dashboard keeps "See the server log".
"""
import re

ERROR_LINE = re.compile(r"^\s*(?:E\s|\[?error\]?|fatal)|\b(?:error|errors|failed|fails|failure|cannot|can't|could not|"
                        r"refus\w*|stopped:|throw|exception|out of memory|no such|not there|is missing|not enough|"
                        r"does not fit|already in use|invalid|no kernel library|plugin home)\b", re.I)

PS_AT = re.compile(r"^At .+:\d+ char:\d+$")
PS_AT_END = re.compile(r"\.ps1:\d+ char:\d+$")
PS_SCRIPT = re.compile(r"^\S+\.ps1 : ")
# The rest of a PowerShell error record after its message: the caret lines and the category lines.
WRAPPED_TAIL = re.compile(r"^(?:\+ |\+$|~+$|CategoryInfo|FullyQualifiedErrorId|[A-Za-z]+Id\s*:)")

# The planner prints unit rows underneath DID NOT FIT without an E prefix.
POOL_FULL = re.compile(r"the host pool is full and no --weights-disk-tier was given", re.I)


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
     "Stop the other server, or choose another Engine port under Advanced load settings."),
    # serve-bg.ps1 refuses a bin, profile or log path with '!' or '%' (cmd /v:on would expand it).
    ("path", re.compile(r"can't start from a folder whose path contains ! or %", re.I),
     "Brilliance can't start from a folder whose path contains ! or %.",
     "Move or rename the folder."),
    ("key", re.compile(r"invalid api key|API mode needs a user-managed key|-ApiKey takes|The API key must be|"
                       r"API key file could not be read|is not set in this shell, so there is no key", re.I),
     "The local API key couldn't be used.",
     "Check the API key reference under Advanced load settings, or turn the local API off."),
    # A plugin the profile needs is not in this Brilliance: serve.ps1's checks before the start (a kernels:
    # name with no DLL, the ERNIE-5.5 or Looper plugin home, the Looper adapter), the engine's warning for a
    # kernels: name that matches no library, and its refusal of a plugin built for another ABI.
    ("plugin", re.compile(r"needs the kernel plugin (?P<plugin>[\w.-]+)|"
                          r"names '(?P<plugin2>[\w.-]+)', which is no kernel library|"
                          r"has no (?P<plugin3>ERNIE-5\.5|Looper) plugin home|"
                          r"(?P<adapter>Looper adapter) .* is not there|"
                          r"plugin '(?P<plugin4>[^']+)' was built against ABI version", re.I),
     "This model needs the {plugin}, which this Brilliance is missing.",
     "Extract the whole Brilliance ZIP again into a new folder (security software can remove a plugin file), "
     "or check Updates. The startup log below names the file."),
    ("architecture", re.compile(r"no architecture plugin claims|architecture plugin '[^']*' is not loaded|"
                                r"no plugin named", re.I),
     "This Brilliance has no architecture plugin for this model.",
     "Choose a model from the Recommended list, or check Updates for a newer Brilliance."),
    ("missing-file", re.compile(r"-Model .*: no such|directio: cannot open|tokenizer: cannot open|"
                                r"\bis not there\b|stopped: .* is missing|cannot open as safetensors|"
                                r"no such file", re.I),
     "A model file is missing or can't be opened.",
     "Download the model again from its review, or choose the file under Choose a different model file."),
    ("host-pool", POOL_FULL,
     "The model weights exceed the GPU and host pool capacity. Disk offload is disabled.",
     "Choose a smaller model or a profile that allows disk offload."),
    ("host-ram", re.compile(r"needs more system memory|host memory check \[host-floor\]|"
                            r"pinned host memory|needs the host memory it pins|"
                            r"not enough (?:system |host )?(?:RAM|memory to pin)|host memory .*(?:short|not enough)", re.I),
     "This PC doesn't have enough free system RAM for this model.",
     "Close other programs and try again, or choose a smaller model."),
    ("vram", re.compile(r"out of memory|OutOfMemory|does not fit|not enough (?:VRAM|GPU memory)|"
                        r"vram alone would not be enough", re.I),
     "The model doesn't fit in the GPU memory of the chosen card.",
     "Choose a smaller model or a profile that uses more GPUs, or lower Context tokens under Advanced load settings."),
)


def explain(log_text, limit=400):
    """The likely cause of a failed load: {cause, summary, next, line}, or None when no known pattern
    matches. Reads only the last `limit` lines."""
    if not isinstance(log_text, str) or not log_text:
        return None
    lines = [line.strip() for line in log_text.splitlines()[-limit:] if line.strip()]
    # A PowerShell exception prints its message, then "At <script>:<line> char:<n>".
    errors = [line for n, line in enumerate(lines) if ERROR_LINE.search(line) or PS_SCRIPT.match(line)
              or (n + 1 < len(lines) and PS_AT.match(lines[n + 1]))]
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
    for key, pattern, summary, step in CAUSES:
        for line in reversed(errors):
            match = pattern.search(line)
            if match:
                if key == "plugin":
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
        return ("This Looper profile's adapter file isn't on this PC.",
                "Download the adapter the profile names and set looper-adapter: to its path (docs\\LOOP.md). "
                "The startup log below names the file.")
    if found.get("plugin3"):
        return summary.format(plugin=f"{found['plugin3']} plugin home"), step
    name = found.get("plugin") or found.get("plugin2") or found.get("plugin4") or ""
    name = re.split(r"[\\/]", name)[-1]
    name = re.sub(r"(?i)\.dll$", "", name)
    return summary.format(plugin=f"{name} plugin" if name else "plugin"), step
