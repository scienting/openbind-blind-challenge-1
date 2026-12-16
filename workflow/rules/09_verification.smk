# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage 09: Independent archive certification, pytest invariant suite, and static code checks."""


rule certify_submission_archive:
    """Verify final submission SHA-256, 400/400 PoseBusters, MDAnalysis, peptide, and symwall gates."""
    input:
        submission_zip=config["anchors"]["submission_zip"],
        submission_tel="results/releases/submission.telemetry.json",
        prov="logs/01_provenance_verified.ok",
    output:
        "logs/09_archive_certified.ok",
    container:
        CORE_CPU_IMG
    params:
        mode=MODE,
        expected_submission_sha256=config["anchors"]["submission_sha256"],
    shell:
        """
        mkdir -p logs
        python -c '
import hashlib, json
from pathlib import Path

zp = Path("{input.submission_zip}")
tel = json.loads(Path("{input.submission_tel}").read_text(encoding="utf-8"))
digest = hashlib.sha256(zp.read_bytes()).hexdigest()
if "{params.mode}" == "replay":
    assert digest == "{params.expected_submission_sha256}", (
        f"Submission SHA-256 mismatch: {{digest}} != {params.expected_submission_sha256}"
    )
audit = tel["final_zip_audit"]
mda = tel["mdanalysis_isolated_audit"]
assert audit["all_pass"] is True
assert audit["n_pb27_pass"] == 400
assert audit["n_stereo_pass"] == 400
assert audit["gates_n_errors"] == 0
assert audit["locked_max_bisy_vs_track1_A"] == 0.0
assert mda["official_ok"] is True and mda["official_val_errors"] == 0
assert tel["zero_banned_receptors"] is True
assert tel["zero_cofold_peptide_gt_015A"] is True
assert tel["zero_symwall_lt_235A"] is True
print(f"Verified submission structural gates: 400/400 PB-27, 0 MDAnalysis errors, sha256={{digest}}")
'
        touch {output}
        """


rule run_pytest_suite:
    """Execute deterministic pytest unit, parity, leakage, and provenance invariant tests."""
    input:
        prov="logs/01_provenance_verified.ok",
    output:
        "logs/09_pytest_passed.ok",
    threads: CPU_WORKERS
    container:
        CORE_CPU_IMG
    shell:
        """
        mkdir -p logs
        pytest -q tests/
        touch {output}
        """


rule run_static_checks:
    """Run Ruff linting, Ruff formatting verification, and strict mypy type checking."""
    input:
        prov="logs/01_provenance_verified.ok",
    output:
        "logs/09_static_checks_passed.ok",
    container:
        CORE_CPU_IMG
    shell:
        """
        mkdir -p logs
        ruff check src/ scripts/ tests/
        ruff format --check src/ scripts/ tests/
        mypy src/
        touch {output}
        """


rule verification_gate:
    """Top-level Stage-09 gate aggregating archive certification, pytest, and static checks."""
    input:
        "logs/09_archive_certified.ok",
        "logs/09_pytest_passed.ok",
        "logs/09_static_checks_passed.ok",
    output:
        "logs/09_verification_passed.ok",
    container:
        CORE_CPU_IMG
    shell:
        """
        mkdir -p logs
        touch {output}
        """
