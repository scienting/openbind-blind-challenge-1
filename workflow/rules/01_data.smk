# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage 01: Cryptographic input acquisition (provsnap) and offline 195-aa MSA verification."""

PROVSNAP_DATASETS = [
    "openbind1_inputs",
    "flavivirus_homolog_holo",
    "zikv_ccd",
]

PROVSNAP_ID_LISTS = {
    "openbind1_inputs": ["data/manifests/zikv_pdb_ids.txt"],
    "flavivirus_homolog_holo": ["data/manifests/flavivirus_homolog_pdb_ids.txt"],
    "zikv_ccd": ["data/manifests/zikv_pdb_ids.txt"],
}


if MODE == "full_gpu":

    rule fetch_provsnap_dataset:
        """Sync and materialize one provsnap-locked raw dataset into data/raw/{dataset}/."""
        input:
            toml="data/manifests/{dataset}.toml",
            lock="data/manifests/{dataset}.lock",
            ids=lambda wc: PROVSNAP_ID_LISTS[wc.dataset],
        output:
            "logs/01_raw_{dataset}.ok",
        wildcard_constraints:
            dataset="|".join(PROVSNAP_DATASETS),
        container:
            CORE_CPU_IMG
        shell:
            """
            mkdir -p logs data/raw
            provsnap sync {input.lock}
            provsnap export {input.lock} data/raw/{wildcards.dataset} --format parquet --include-files
            touch {output}
            """

    rule bootstrap_reference_7h2o:
        """Extract canonical 195-aa (1,476 heavy-atom) 7H2O reference PDB directly from raw mmCIF."""
        input:
            raw_ok="logs/01_raw_openbind1_inputs.ok",
        output:
            ref_7h2o="data/holo_library/ref_7h2o_canonical.pdb",
        container:
            CORE_CPU_IMG
        shell:
            """
            python scripts/extract_canonical_7h2o.py \
                --raw-cif data/raw/openbind1_inputs/files/pdb_00007h2o.cif.gz \
                --out-pdb {output.ref_7h2o}
            """


rule verify_msa_cache:
    """Verify all 4 canonical SHA-256-pinned offline 195-aa MSA files and 4 OpenFold3 symlinks."""
    input:
        msa_manifest="data/msa/195aa/manifest.json",
    output:
        "logs/01_msa_verified.ok",
    container:
        CORE_CPU_IMG
    shell:
        """
        mkdir -p logs
        python -c '
import hashlib, json
from pathlib import Path

msa_dir = Path("data/msa/195aa")
manifest = json.loads((msa_dir / "manifest.json").read_text(encoding="utf-8"))
hashes = manifest.get("a3m_sha256", {{}})
assert len(hashes) == 4, f"Expected 4 canonical MSA hashes in manifest, got {{len(hashes)}}"
for rel_path, expected_sha in sorted(hashes.items()):
    p = msa_dir / rel_path
    assert p.exists(), f"Missing MSA file: {{p}}"
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest == expected_sha, f"MSA hash mismatch for {{p}}: {{digest}} != {{expected_sha}}"
a3m_files = sorted(msa_dir.rglob("*.a3m"))
assert len(a3m_files) == 8, f"Expected 8 offline .a3m paths (4 canonical + 4 OF3 symlinks), got {{len(a3m_files)}}"
for p in a3m_files:
    assert p.resolve().exists(), f"Broken MSA symlink: {{p}}"
print(f"Verified {{len(a3m_files)}} offline .a3m paths ({{len(hashes)}}/4 canonical SHA-256 digests matched).")
'
        touch {output}
        """


rule verify_provenance:
    """Aggregate Stage-01 lockfile, raw export (full_gpu), and offline MSA provenance checks."""
    input:
        locks=expand("data/manifests/{dataset}.lock", dataset=PROVSNAP_DATASETS),
        msa_ok="logs/01_msa_verified.ok",
        raw_markers=(
            expand("logs/01_raw_{dataset}.ok", dataset=PROVSNAP_DATASETS)
            if MODE == "full_gpu"
            else []
        ),
    output:
        "logs/01_provenance_verified.ok",
    container:
        CORE_CPU_IMG
    params:
        mode=MODE,
    shell:
        """
        mkdir -p logs
        if [ "{params.mode}" = "full_gpu" ]; then
            python scripts/verify_provenance.py --scope v2-active --no-write > /dev/null
        fi
        touch {output}
        """
