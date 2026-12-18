"""Run installed BetterBench and export its report rows for the Dashboard."""

import json
import math
import os
import sys
from pathlib import Path


def main():
    from betterbench.cli import main as betterbench
    from betterbench.report import combined_score, concurrency_rows, prefill_rows, single_rows
    try:
        from betterbench.report import hardware_summary
    except ImportError:  # Absent before 26.12 and removed in 26.12.2.1.
        hardware_summary = None

    # Verify the report API in the same isolated interpreter as the real run.
    if sys.argv[1:] == ["--check"]:
        return
    out = Path(sys.argv[1])
    result = betterbench(sys.argv[2:])
    if type(result) is int and result:
        raise SystemExit(result)
    results = json.loads(out.read_text(encoding="utf-8"))
    single = single_rows(results)
    prefill = prefill_rows(results)
    concurrency = concurrency_rows(results)
    if not (any(row["runs"] for row in single) or any(row.get("pp_n") for row in prefill)
            or any(row["ok"] for row in concurrency)):
        raise SystemExit("BetterBench produced no successful measurements.")
    summary = {
        "schema": 1, "betterbench_version": results["betterbench_version"],
        "decode": single, "prefill": prefill, "concurrency": concurrency,
        "combined": combined_score(results, single),
    }
    if hardware_summary:
        # Only older custom installations provide benchmark client hardware.
        summary["hardware"] = hardware_summary(results.get("env") or {})
    # BetterBench reports an unavailable sample as NaN in some result sets.
    def finite(value):
        if isinstance(value, dict):
            return {key: finite(item) for key, item in value.items()}
        if isinstance(value, list):
            return [finite(item) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    part = out.with_name("summary.json.tmp")
    part.write_text(json.dumps(finite(summary), ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(part, out.with_name("summary.json"))


if __name__ == "__main__":
    main()
