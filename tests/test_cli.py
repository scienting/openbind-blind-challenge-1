# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""CLI smoke tests for scienting.openbind1."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from scienting.openbind1 import __version__
from scienting.openbind1.cli import app

runner = CliRunner()


def test_cli_version() -> None:
    res = runner.invoke(app, ["version"])
    assert res.exit_code == 0
    assert __version__ in res.stdout


def test_cli_verify_missing_zip(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.zip"
    res = runner.invoke(app, ["verify", str(missing)])
    assert res.exit_code == 1
    payload = json.loads(res.stdout)
    assert payload["ok"] is False
    assert payload["n_errors"] >= 1
