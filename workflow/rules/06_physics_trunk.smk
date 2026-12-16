# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage 06: Track-1 pure-physics generation (full_gpu) and cryptographic verification."""


if MODE == "full_gpu":

    rule build_track1_physics_trunk:
        """Build 400-target Track-1 pure-physics archive from raw provsnap inputs (zero co-folding)."""
        input:
            prov="logs/01_provenance_verified.ok",
            ldq="data/processed/ligand_density_quality.parquet",
            entries="data/processed/zikv_entries_catalog.parquet",
            ref_29hn="data/holo_library/pdb_000029hn.cif.gz",
        output:
            zip=config["anchors"]["track1_physics_zip"],
            tel="results/releases/track1_physics_trunk.telemetry.json",
        threads: CPU_WORKERS
        container:
            PHYSICS_SOAK_IMG
        shell:
            """
            mkdir -p results/releases data/interim/track1_physics
            python scripts/run_track1_physics.py \
                --ref-29hn-cif {input.ref_29hn} \
                --ldq-parquet {input.ldq} \
                --entries-parquet {input.entries} \
                --out-zip {output.zip} \
                --out-telemetry {output.tel} \
                --workers {threads}
            """


rule verify_track1_physics_trunk:
    """Verify availability and SHA-256 integrity of the Track-1 frozen physics trunk."""
    input:
        track1_zip=config["anchors"]["track1_physics_zip"],
        prov="logs/01_provenance_verified.ok",
    output:
        "logs/06_physics_trunk_verified.ok",
    container:
        CORE_CPU_IMG
    params:
        mode=MODE,
        expected_sha256=config["anchors"]["track1_physics_sha256"],
    shell:
        """
        mkdir -p logs
        python -c '
import hashlib, zipfile
from pathlib import Path

zp = Path("{input.track1_zip}")
assert zp.exists(), f"Missing Track-1 physics trunk zip: {{zp}}"
with zipfile.ZipFile(zp, "r") as zf:
    pdbs = [n for n in zf.namelist() if n.endswith(".pdb")]
    assert len(pdbs) == 400, f"Expected 400 PDBs in Track-1 physics trunk zip, got {{len(pdbs)}}"
digest = hashlib.sha256(zp.read_bytes()).hexdigest()
if "{params.mode}" == "replay":
    assert digest == "{params.expected_sha256}", (
        f"Track-1 physics trunk SHA-256 mismatch: {{digest}} != {params.expected_sha256}"
    )
print(f"Verified Track-1 physics trunk: 400 PDBs, sha256={{digest}}")
'
        touch {output}
        """
