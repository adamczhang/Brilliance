"""Materialize product directories or a fresh headless tools workspace from a verified stage.

This is a packaging operation. No network, installation discovery, in-place changes or
component update path. Read only managed files, never user data or machine settings.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import components  # noqa: E402


def _validation_metadata(manifest):
    """Keep only the Full package facts read by validate-rdna4.ps1."""
    version = manifest["brilliance"]
    commit = manifest.get("source_commit")
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?", version):
        raise ValueError("invalid brilliance version for validation")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("invalid source_commit for validation")
    # Component validation can infer missing targets for older installs. A hardware
    # report must describe the targets actually recorded by the package builder.
    if not isinstance(manifest.get("toolchain", {}).get("gpu_targets"), list):
        raise ValueError("validation requires explicit toolchain.gpu_targets")
    targets = components.package_targets(manifest)
    suffix = "full" if targets else "cpu"
    stem = f"Brilliance-{version}-{commit[:7]}"
    if manifest["package"] not in (f"{stem}-win64-{suffix}", f"{stem}-dirty-win64-{suffix}"):
        raise ValueError("validation package name disagrees with version or source_commit")
    # Windows may return null for a DLL without a FileVersion resource.
    hip = manifest.get("hip_runtime")
    if hip is not None and (not isinstance(hip, str)
                            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._+(),-]{0,127}", hip)):
        raise ValueError("invalid hip_runtime for validation")
    return {"schema": "brilliance.validation.v1", "package": manifest["package"],
            "brilliance": version, "source_commit": commit, "hip_runtime": hip,
            "toolchain": {"gpu_targets": list(targets)}}


def stage_products(source, destination, *, with_tools=False):
    source = source.resolve(strict=True)
    if destination.is_symlink() or destination.exists():
        raise ValueError("choose a new output directory")
    destination = destination.resolve()
    if destination.is_relative_to(source):
        raise ValueError("output must be outside the input package")
    manifest = json.loads((source / "MANIFEST.json").read_bytes())
    components.validate_manifest(manifest)
    if "products" not in manifest.get("components", {}):
        raise ValueError("this package predates product manifests")
    components.check_product_stage(source, manifest)
    products, canonical = components.product_manifests(manifest)
    if with_tools:
        if "diagnostics" not in products:
            raise ValueError("the tools workspace requires a Full package")
        validation = _validation_metadata(manifest)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        out = Path(scratch) / "stage"
        for key, info in products.items():
            if with_tools and key not in ("server", "diagnostics"):
                continue
            root = out if with_tools else out / key
            receipt = info["manifest"]
            paths = json.loads(canonical[receipt])["paths"]
            for path in [receipt, *paths]:
                src = source / path
                target = root / path
                if src.resolve(strict=True) != src or not src.is_file():
                    raise ValueError(f"expected a physical package file: {path}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with src.open("rb") as reader, target.open("xb") as writer:
                    shutil.copyfileobj(reader, writer, 1024 * 1024)
                with target.open("rb") as reader:
                    if hashlib.file_digest(reader, "sha256").hexdigest() != manifest["files"][path]:
                        raise ValueError(f"content mismatch: {path}")
            if key == "server":
                (root / "user").mkdir()
        if with_tools:
            (out / "components/validation.json").write_bytes(
                (json.dumps(validation, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        out.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="freshly staged or extracted package")
    parser.add_argument("output", type=Path, help="new directory outside the installation")
    parser.add_argument("--with-tools", action="store_true",
                        help="combine Server and Diagnostics for local use without Desktop or Updater")
    args = parser.parse_args()
    stage_products(args.source, args.output, with_tools=args.with_tools)
