import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
from load_failures import explain

messages = subprocess.check_output([sys.argv[1], "--refusals"], text=True).splitlines()
expected = {
    "proc-cap": "pin-cap", "pin-override": "pin-cap", "job-limit": "pin-cap",
    "host-floor": "host-ram", "physical-now": "host-ram",
    "commit": "commit", "job-object": "job-object",
    "unknown-ram": "memory-reading", "unknown-budget": "memory-reading", "no-devices": "no-devices",
}
for message in messages:
    code = message.partition("[")[2].partition("]")[0]
    result = explain("E host admission (before the pools): refused: " + message)
    if not result or result["cause"] != expected.pop(code, None):
        raise SystemExit(f"misclassified: {message}: {result}")
if expected:
    raise SystemExit(f"missing refusal messages: {list(expected)}")
