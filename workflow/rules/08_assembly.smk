# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage 08: CORE v2.2 consensus selection, Hybrid (a)/(b1)/(b2)/(c) assembly, and submission build."""


rule assemble_base:
    """Assemble full 400-target base_assembly archive via CORE v2.2 selection and Hybrid cascade."""
    input:
        track1_ok="logs/06_physics_trunk_verified.ok",
        chunks_ok="logs/07_cofold_chunks_verified.ok",
        track1_zip=config["anchors"]["track1_physics_zip"],
        starting_map="data/triage/blind400_starting_structure_map.csv",
        triage_csv="data/triage/blind400_triage.csv",
        catalog_csv="data/holo_library/s1_holo_catalog.csv",
        aligned_lig_anchor="data/holo_library/aligned_s1_ligands/5H4I_7HQ.sdf",
        rec_7h2o="data/holo_library/receptors_154/7H2O.pdb",
        soak_7h2o="data/holo_library/receptors_soak_ph48/7H2O.pdb",
        symwall_6span="data/holo_library/p4322_symwall_6span_capped.pdb",
        hotspots="data/holo_library/zicpro_mscs_hotspots.json",
        a5_manifest="results/poses/a5_merges_blind400/a5_merges_blind400_manifest.json",
        tars=expand(
            "results/cofold_chunks/ob1_stage2_chunk{chunk_id}_analysis/ob1_stage2_chunk{chunk_id}_raw_cofold_outputs.tar.gz",
            chunk_id=CHUNK_IDS,
        ),
    output:
        zip=config["anchors"]["base_assembly_zip"],
        tel="results/releases/base_assembly.telemetry.json",
    threads: CPU_WORKERS
    container:
        CORE_CPU_IMG
    shell:
        """
        mkdir -p results/releases
        python scripts/select_and_assemble.py \
            --assemble-zip {output.zip} \
            --telemetry-json {output.tel} \
            --track1-zip {input.track1_zip} \
            --starting-map-csv {input.starting_map} \
            --a5-manifest {input.a5_manifest} \
            --locked-policy verbatim_track1 \
            --workers {threads} \
            --cofold-inputs {input.tars}
        """


rule apply_hygiene_rules:
    """Apply bounded Rules (a)+(b) (lone-outlier rank-fallback guard + clean peptide siblings)."""
    input:
        base_zip=config["anchors"]["base_assembly_zip"],
        base_tel="results/releases/base_assembly.telemetry.json",
        batch0_val="results/poses/batch0_cofold_validation.json",
        chunks_ok="logs/07_cofold_chunks_verified.ok",
    output:
        zip="results/releases/hygiene_stage/hygiene_rules_ab.zip",
        summary="results/releases/hygiene_stage/hygiene_rules_ab_summary.json",
    threads: CPU_WORKERS
    container:
        CORE_CPU_IMG
    params:
        mode=MODE,
        drift_flag="--allow-base-sha-drift" if MODE == "full_gpu" else "",
    shell:
        """
        python scripts/apply_hygiene_rules.py --mode {params.mode} {params.drift_flag}
        """


rule build_submission:
    """Build and 4-way certify the final submission archive (base_assembly + hygiene + medoid arbitration)."""
    input:
        base_zip=config["anchors"]["base_assembly_zip"],
        base_tel="results/releases/base_assembly.telemetry.json",
        hygiene_zip="results/releases/hygiene_stage/hygiene_rules_ab.zip",
        hygiene_summary="results/releases/hygiene_stage/hygiene_rules_ab_summary.json",
    output:
        zip=config["anchors"]["submission_zip"],
        tel="results/releases/submission.telemetry.json",
    threads: CPU_WORKERS
    container:
        CORE_CPU_IMG
    params:
        mode=MODE,
        drift_flag="--allow-base-sha-drift" if MODE == "full_gpu" else "",
    shell:
        """
        python scripts/build_final_release.py \
            --mode {params.mode} \
            --out-zip {output.zip} \
            --out-telemetry {output.tel} \
            --max-workers {threads} \
            {params.drift_flag}
        """
