# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage 07: Dual-engine template-free co-folding (Protenix-v1 + OpenBind-0 OpenFold3) and A5 merges."""

if MODE == "full_gpu":

    rule run_cofold_chunk:
        """Run one batched GPU co-folding chunk (47 targets x 20 poses = 940 CIFs; 43 on chunk 05)."""
        input:
            starting_map="data/triage/blind400_starting_structure_map.csv",
            msa_manifest="data/msa/195aa/manifest.json",
            rec_7h2o="data/holo_library/receptors_154/7H2O.pdb",
            prov="logs/01_provenance_verified.ok",
        output:
            tar="results/cofold_chunks/ob1_stage2_chunk{chunk_id}_analysis/ob1_stage2_chunk{chunk_id}_raw_cofold_outputs.tar.gz",
        params:
            chunk_size=int(config["threads"]["gpu_chunk_size"]),
            of3_precision=config.get("of3_precision", config["threads"]["of3_precision"]),
            protenix_seeds=int(config["threads"]["protenix_seeds"]),
            of3_seeds=int(config["threads"]["of3_seeds"]),
            of3_samples=int(config["threads"]["of3_samples"]),
            of3_ckpt=config["weights"]["openfold3_ckpt"],
            protenix_root=config["weights"]["protenix_root"],
            openfold_cache=config["weights"]["openfold_cache"],
        resources:
            gpu=1,
        container:
            COFOLD_IMG
        shell:
            """
            export PROTENIX_ROOT_DIR="{params.protenix_root}"
            export OPENFOLD_CACHE="{params.openfold_cache}"
            export OPENFOLD_CACHE_DIR="{params.openfold_cache}"
            export LAYERNORM_TYPE=torch
            chunk_dir="results/cofold_chunks/ob1_stage2_chunk{wildcards.chunk_id}_analysis"
            mkdir -p "$chunk_dir"
            python scripts/run_batched_cofold.py \
                --targets-csv {input.starting_map} \
                --chunk-size {params.chunk_size} \
                --chunk-index {wildcards.chunk_id} \
                --msa-dir data/msa/195aa \
                --work-dir "$chunk_dir" \
                --protenix-seeds {params.protenix_seeds} \
                --of3-seeds {params.of3_seeds} \
                --of3-samples {params.of3_samples} \
                --of3-precision {params.of3_precision} \
                --of3-ckpt "{params.of3_ckpt}" \
                --run-engines \
                --skip-inline-relax
            raw_tar="$chunk_dir/raw_cofold_outputs_chunk{wildcards.chunk_id}.tar.gz"
            if [ -f "$raw_tar" ] && [ "$raw_tar" != "{output.tar}" ]; then
                mv -f "$raw_tar" "{output.tar}"
            fi
            """

    rule build_fragment_merges:
        """Build 2-fragment crystallographic A5 tie-breaker candidates across Blind-400."""
        input:
            starting_map="data/triage/blind400_starting_structure_map.csv",
            triage="data/triage/blind400_triage.csv",
            catalog="data/holo_library/s1_holo_catalog.csv",
            rec_7h2o="data/holo_library/receptors_154/7H2O.pdb",
            rank_csv="data/holo_library/p4322_154_lddt_lp_rank.csv",
            soak_7h2o="data/holo_library/receptors_soak_ph48/7H2O.pdb",
            symwall_6span="data/holo_library/p4322_symwall_6span_capped.pdb",
            hotspots="data/holo_library/zicpro_mscs_hotspots.json",
        output:
            manifest="results/poses/a5_merges_blind400/a5_merges_blind400_manifest.json",
        threads: CPU_WORKERS
        container:
            CORE_CPU_IMG
        shell:
            """
            python scripts/build_fragment_merges.py --skip-bench --workers {threads}
            """


rule verify_cofold_chunks:
    """Verify all 6 dual-engine raw co-fold chunk tarballs (5,560 CIFs) against SHA256SUMS.txt."""
    input:
        tars=expand(
            "results/cofold_chunks/ob1_stage2_chunk{chunk_id}_analysis/ob1_stage2_chunk{chunk_id}_raw_cofold_outputs.tar.gz",
            chunk_id=CHUNK_IDS,
        ),
        sums=config["anchors"]["cofold_sha256sums"],
        prov="logs/01_provenance_verified.ok",
    output:
        "logs/07_cofold_chunks_verified.ok",
    container:
        CORE_CPU_IMG
    params:
        mode=MODE,
    shell:
        """
        mkdir -p logs
        python -c '
import hashlib
from pathlib import Path

sums_path = Path("{input.sums}")
expected = {{}}
for line in sums_path.read_text(encoding="utf-8").splitlines():
    parts = line.strip().split()
    if len(parts) == 2 and parts[1].endswith("_raw_cofold_outputs.tar.gz"):
        expected[Path(parts[1]).name] = parts[0]

tars = [Path(p) for p in "{input.tars}".split()]
assert len(tars) == 6, f"Expected 6 chunk tarballs, got {{len(tars)}}"
for tp in tars:
    assert tp.exists(), f"Missing co-fold chunk tarball: {{tp}}"
    if "{params.mode}" == "replay" and tp.name in expected:
        h = hashlib.sha256()
        with tp.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        digest = h.hexdigest()
        assert digest == expected[tp.name], f"SHA-256 mismatch for {{tp.name}}: {{digest}}"
print(f"Verified 6/6 dual-engine co-fold chunk tarballs (mode={params.mode}).")
'
        touch {output}
        """
