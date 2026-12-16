#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Install and SHA-256-verify the official GNINA v1.3.3 binary inside the active Pixi env.

Strictly post-hoc diagnostic helper: downloads the official upstream ``gnina v1.3.3`` binary
(dual Apache-2.0 / GPL-2.0 via OpenBabel) directly from GitHub Releases into the gitignored
``$CONDA_PREFIX/bin/gnina`` directory and verifies its exact SHA-256 digest before activation.
Never redistributes or commits the binary into this repository.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import urllib.request

GNINA_VERSION = "1.3.3"
GNINA_ASSET_NAME = "gnina.cuda12.8.static"
GNINA_RELEASE_URL = (
    f"https://github.com/gnina/gnina/releases/download/v{GNINA_VERSION}/{GNINA_ASSET_NAME}"
)
GNINA_EXPECTED_SHA256 = "3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172"


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_version(bin_path: pathlib.Path, lib_dir: pathlib.Path | None) -> str:
    env = os.environ.copy()
    if lib_dir is not None and lib_dir.is_dir():
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev}" if prev else str(lib_dir)
    proc = subprocess.run(
        [str(bin_path), "--version"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        msg = (
            f"gnina --version failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()}"
        )
        raise RuntimeError(msg)
    return (proc.stdout or proc.stderr).strip()


def _default_target_path() -> pathlib.Path:
    prefix = os.environ.get("CONDA_PREFIX") or sys.prefix
    return pathlib.Path(prefix) / "bin" / "gnina"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=pathlib.Path,
        default=_default_target_path(),
        help="Destination path for the gnina executable (default: $CONDA_PREFIX/bin/gnina).",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=GNINA_RELEASE_URL,
        help="Upstream GNINA release binary URL.",
    )
    parser.add_argument(
        "--expected-sha256",
        type=str,
        default=GNINA_EXPECTED_SHA256,
        help="Expected 64-hex SHA-256 digest of the downloaded binary.",
    )
    parser.add_argument(
        "--skip-version-check",
        action="store_true",
        help="Skip executing `gnina --version` after installation.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Download (if needed), SHA-256-verify, and activate gnina v1.3.3."""
    args = parse_args(argv)
    dest: pathlib.Path = args.dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.is_file() and _sha256_file(dest) == args.expected_sha256:
        dest.chmod(dest.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        print(f"[install-gnina] Verified existing gnina v{GNINA_VERSION} at {dest}")
    else:
        print(f"[install-gnina] Downloading gnina v{GNINA_VERSION} from {args.url} ...")
        with tempfile.NamedTemporaryFile(
            dir=dest.parent, prefix=".gnina_dl_", delete=False
        ) as tmp_fh:
            tmp_path = pathlib.Path(tmp_fh.name)
        try:
            urllib.request.urlretrieve(args.url, tmp_path)
            actual_sha = _sha256_file(tmp_path)
            if actual_sha != args.expected_sha256:
                msg = (
                    f"SHA-256 mismatch for downloaded gnina binary: "
                    f"expected {args.expected_sha256}, got {actual_sha}"
                )
                raise RuntimeError(msg)
            tmp_path.chmod(0o755)
            tmp_path.replace(dest)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        print(f"[install-gnina] Installed SHA-256-verified gnina v{GNINA_VERSION} -> {dest}")

    if not args.skip_version_check:
        lib_dir = dest.parents[1] / "lib"
        ver = _verify_version(dest, lib_dir)
        print(f"[install-gnina] Runtime check PASSED: {ver}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
