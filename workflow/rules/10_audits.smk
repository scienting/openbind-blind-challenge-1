# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage 10 (Opt-In): Pre-submission falsification, pocket-prior, and post-hoc risk-triage audits.

All rules are disabled by default in ``config/workflow.yaml`` (``opt_in_audits``) so canonical
``mode="replay"`` submission reproduction remains byte-identical. Enable any flag via
``config/workflow.yaml`` or invoke targets explicitly on the Snakemake CLI.

Strictly post-hoc diagnostic provenance: ``extract_gnina_vina_loso_diagnostics`` and
``run_prospective_risk_triage_audit`` depend downstream on certified ``submission.zip`` and
``logs/09_verification_passed.ok``, proving by DAG topology that GNINA and AutoDock Vina poses
were strictly diagnostic and NEVER considered as candidate poses during submission assembly.
"""


import json
from pathlib import Path


def _a5_merge_sdfs(_wildcards=None) -> list[str]:
    """Return all 81 tracked hygiene-passing A5 merge SDF paths from the frozen manifest."""
    manifest = json.loads(
        Path("results/poses/a5_merges_blind400/a5_merges_blind400_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    return sorted(str(e["sdf_path"]) for e in manifest["entries"] if e.get("sdf_path"))


rule run_stage0_gate_audit:
    """Execute opt-in GATE-001 Stage-0 verification and emit results/audit/stage0_verdict.json."""
    input:
        cfg=config.get("opt_in_audits", {}).get(
            "stage0_gate_config", "config/stage0_gate.yaml"
        ),
        submission_zip=config["anchors"]["submission_zip"],
        submission_tel="results/releases/submission.telemetry.json",
        chunk_sums="results/cofold_chunks/SHA256SUMS.txt",
        holo_cat="data/holo_library/s1_holo_catalog.csv",
        sym_wall="data/holo_library/p4322_symmetry_wall.pdb",
    output:
        verdict="results/audit/stage0_verdict.json",
    threads: CPU_WORKERS
    container:
        CORE_CPU_IMG
    shell:
        """
        python scripts/run_stage0_gate.py \
            --config {input.cfg} \
            --out {output.verdict} \
            --strict-budget-min 36 \
            --max-vram-gb 0.0 \
            --max-scratch-gb 0.50 \
            --verify-locked-sha256
        """


rule run_pocket_prior_audit:
    """Fit pre-cutoff soft Tyr161/Asp129 receptor-state prior, run scaffold CV, and score Blind-400."""
    input:
        holo_cat="data/holo_library/s1_holo_catalog.csv",
        plasticity="data/processed/pocket_plasticity.parquet",
        entries_cat="data/processed/zikv_entries_catalog.parquet",
        triage="data/triage/blind400_triage.csv",
        ref_7h2o="data/holo_library/receptors_154/7H2O.pdb",
        submission_zip=config["anchors"]["submission_zip"],
    output:
        parquet="results/audit/blind400_pocket_prior.parquet",
        summary="results/audit/pocket_prior_summary.json",
    threads: 4
    container:
        CORE_CPU_IMG
    shell:
        """
        python scripts/run_pocket_prior_audit.py \
            --holo-catalog {input.holo_cat} \
            --plasticity-parquet {input.plasticity} \
            --entries-catalog {input.entries_cat} \
            --blind-triage-csv {input.triage} \
            --ref-7h2o-pdb {input.ref_7h2o} \
            --submission-zip {input.submission_zip} \
            --out-parquet {output.parquet} \
            --out-json {output.summary}
        """


rule extract_gnina_vina_loso_diagnostics:
    """Extract strictly post-hoc CPU GNINA+Vina and 5,520-CIF Track-2 LOSO diagnostic features.

    Strictly diagnostic: GNINA and Vina poses are NEVER candidate poses in submission assembly.
    """
    input:
        submission_zip=config["anchors"]["submission_zip"],
        submission_tel="results/releases/submission.telemetry.json",
        verify_ok="logs/09_verification_passed.ok",
        cofold_ok="logs/07_cofold_chunks_verified.ok",
        chunk_tarballs=expand(
            "results/cofold_chunks/ob1_stage2_chunk{chunk_id}_analysis/"
            "ob1_stage2_chunk{chunk_id}_raw_cofold_outputs.tar.gz",
            chunk_id=CHUNK_IDS,
        ),
        bench142_csv="data/benchmark_142/targets.csv",
        holo_cat="data/holo_library/s1_holo_catalog.csv",
        p4322_rank="data/holo_library/p4322_154_lddt_lp_rank.csv",
        plasticity="data/processed/pocket_plasticity.parquet",
        ref_7h2o="data/holo_library/receptors_154/7H2O.pdb",
        sym_wall="data/holo_library/p4322_symmetry_wall.pdb",
        blind_triage="data/triage/blind400_triage.csv",
        ligand_prep="data/triage/ligand_prep_telemetry.csv",
    output:
        bench142_parquet="results/audit/risk_triage_cache/bench142_gnina_features.parquet",
        blind400_parquet="results/audit/risk_triage_cache/blind400_gnina_features.parquet",
        track2_loso_parquet="results/audit/risk_triage_cache/blind400_track2_loso.parquet",
        bench142_report="results/audit/bench142_gnina_oof_report.json",
    params:
        cache_dir="results/audit/risk_triage_cache",
        gnina_bin=config.get("opt_in_audits", {}).get("gnina_bin", ""),
        gnina_ld_library_path=config.get("opt_in_audits", {}).get("gnina_ld_library_path", ""),
    threads: CPU_WORKERS
    container:
        CORE_CPU_IMG
    shell:
        """
        python scripts/extract_gnina_loso_diagnostics.py \
            --bench142-csv {input.bench142_csv} \
            --holo-catalog {input.holo_cat} \
            --plasticity-parquet {input.plasticity} \
            --ref-7h2o-pdb {input.ref_7h2o} \
            --sym-wall-pdb {input.sym_wall} \
            --submission-zip {input.submission_zip} \
            --submission-telemetry {input.submission_tel} \
            --blind-triage-csv {input.blind_triage} \
            --ligand-prep-csv {input.ligand_prep} \
            --cache-dir {params.cache_dir} \
            --out-bench142-report {output.bench142_report} \
            --gnina-bin "{params.gnina_bin}" \
            --gnina-ld-library-path "{params.gnina_ld_library_path}" \
            --workers {threads}
        """


rule run_prospective_risk_triage_audit:
    """Calibrate zero-leaderboard monotone GLMs and emit Blind-400 prospective risk triage.

    Strictly post-hoc diagnostic: zero leaderboard access; never alters submission poses.
    """
    input:
        bench142_parquet="results/audit/risk_triage_cache/bench142_gnina_features.parquet",
        blind400_parquet="results/audit/risk_triage_cache/blind400_gnina_features.parquet",
        track2_loso_parquet="results/audit/risk_triage_cache/blind400_track2_loso.parquet",
        bench142_report="results/audit/bench142_gnina_oof_report.json",
        bench142_csv="data/benchmark_142/targets.csv",
        holo_cat="data/holo_library/s1_holo_catalog.csv",
        p4322_rank="data/holo_library/p4322_154_lddt_lp_rank.csv",
        plasticity="data/processed/pocket_plasticity.parquet",
        ref_7h2o="data/holo_library/receptors_154/7H2O.pdb",
        sym_wall="data/holo_library/p4322_symmetry_wall.pdb",
        submission_zip=config["anchors"]["submission_zip"],
        submission_tel="results/releases/submission.telemetry.json",
        blind_triage="data/triage/blind400_triage.csv",
        ligand_prep="data/triage/ligand_prep_telemetry.csv",
    output:
        triage_csv="results/audit/blind400_prospective_risk_triage.csv",
        manifest_json="results/audit/blind400_prospective_risk_manifest.json",
    params:
        cache_dir="results/audit/risk_triage_cache",
    threads: CPU_WORKERS
    container:
        CORE_CPU_IMG
    shell:
        """
        python scripts/run_prospective_risk_triage.py \
            --cache-dir {params.cache_dir} \
            --bench142-report {input.bench142_report} \
            --bench142-csv {input.bench142_csv} \
            --holo-catalog {input.holo_cat} \
            --plasticity-parquet {input.plasticity} \
            --ref-7h2o-pdb {input.ref_7h2o} \
            --sym-wall-pdb {input.sym_wall} \
            --submission-zip {input.submission_zip} \
            --submission-telemetry {input.submission_tel} \
            --blind-triage-csv {input.blind_triage} \
            --ligand-prep-csv {input.ligand_prep} \
            --out-csv {output.triage_csv} \
            --out-manifest {output.manifest_json} \
            --workers {threads}
        """


rule run_postmortem_analysis:
    """Evaluate certified submission against local unblinded crystals and full leaderboard.

    Strictly opt-in post-mortem audit: raw unblinded crystal, leaderboard, and companion
    release-asset paths are supplied via ``params`` so gitignored files never enter static
    ``mode="replay"`` inputs, while ``--require-release-assets`` enforces fail-closed
    generation of all 11 declared post-mortem Parquet tables at execution time.
    """
    input:
        submission_zip=config["anchors"]["submission_zip"],
        track1_physics_zip=config["anchors"]["track1_physics_zip"],
        track1_physics_pb27_json="results/audit/track1_physics_trunk_posebusters.json",
        cofold_pool_pb27_json="results/audit/cofold_pool_posebusters.json",
        submission_tel="results/releases/submission.telemetry.json",
        base_assembly_tel="results/releases/base_assembly.telemetry.json",
        risk_triage_csv="results/audit/blind400_prospective_risk_triage.csv",
        risk_manifest_json="results/audit/blind400_prospective_risk_manifest.json",
        pocket_prior_parquet="results/audit/blind400_pocket_prior.parquet",
        blind_triage_csv="data/triage/blind400_triage.csv",
        starting_map_csv="data/triage/blind400_starting_structure_map.csv",
        ligand_prep_csv="data/triage/ligand_prep_telemetry.csv",
        blind_physicochem_parquet="data/processed/blind400_physicochemical.parquet",
        protomer_pairs_json="data/triage/protomer_pairs_175.json",
        ring_nh_tautomers_json="data/triage/ring_nh_tautomers_blind400.json",
        a5_manifest_json="results/poses/a5_merges_blind400/a5_merges_blind400_manifest.json",
        a5_merge_sdfs=_a5_merge_sdfs,
        a5_medoid_receptors=expand(
            "data/holo_library/receptors_154/{pdb}.pdb",
            pdb=["7H1T", "7H26", "7H28", "7I9N", "7IA8"],
        ),
        cofold_sha256sums=config["anchors"]["cofold_sha256sums"],
        ref_7h2o_pdb="data/holo_library/ref_7h2o_canonical.pdb",
        submission_leaderboard_json="results/audit/submission_leaderboard.json",
    output:
        per_target="data/processed/postmortem_per_target.parquet",
        unblinded_crystals="data/processed/postmortem_unblinded_crystals.parquet",
        confidence_calibration="data/processed/postmortem_confidence_calibration.parquet",
        risk_coverage="data/processed/postmortem_risk_coverage.parquet",
        stratified_breakdown="data/processed/postmortem_stratified_breakdown.parquet",
        leaderboard="data/processed/postmortem_leaderboard.parquet",
        physics_vs_cofold="data/processed/postmortem_physics_vs_cofold.parquet",
        cofold_pool_oracle="data/processed/postmortem_cofold_pool_oracle.parquet",
        surgical_patches="data/processed/postmortem_surgical_patches.parquet",
        a5_merges="data/processed/postmortem_a5_merges.parquet",
        interaction_recovery="data/processed/postmortem_interaction_recovery.parquet",
        summary_json="results/audit/postmortem_summary.json",
    params:
        unblinded_dir=config.get("opt_in_audits", {}).get(
            "unblinded_structures_dir", "data/raw/structure-dataset-unblinded"
        ),
        leaderboard_csv=config.get("opt_in_audits", {}).get(
            "full_leaderboard_csv", "data/raw/structure_leaderboard_rpahli8m.csv"
        ),
        cofold_chunks_dir="results/cofold_chunks",
        base_assembly_zip=config["anchors"]["base_assembly_zip"],
        receptors_154_dir="data/holo_library/receptors_154",
        processed_dir="data/processed",
    threads: CPU_WORKERS
    container:
        CORE_CPU_IMG
    shell:
        """
        python scripts/run_postmortem_analysis.py \
            --unblinded-dir "{params.unblinded_dir}" \
            --leaderboard-csv "{params.leaderboard_csv}" \
            --submission-zip {input.submission_zip} \
            --track1-physics-zip {input.track1_physics_zip} \
            --track1-physics-pb27-json {input.track1_physics_pb27_json} \
            --cofold-pool-pb27-json {input.cofold_pool_pb27_json} \
            --submission-telemetry {input.submission_tel} \
            --base-assembly-telemetry {input.base_assembly_tel} \
            --risk-triage-csv {input.risk_triage_csv} \
            --risk-manifest-json {input.risk_manifest_json} \
            --pocket-prior-parquet {input.pocket_prior_parquet} \
            --blind-triage-csv {input.blind_triage_csv} \
            --starting-map-csv {input.starting_map_csv} \
            --ligand-prep-csv {input.ligand_prep_csv} \
            --blind-physicochem-parquet {input.blind_physicochem_parquet} \
            --protomer-pairs-json {input.protomer_pairs_json} \
            --ring-nh-tautomers-json {input.ring_nh_tautomers_json} \
            --a5-manifest-json {input.a5_manifest_json} \
            --cofold-chunks-dir "{params.cofold_chunks_dir}" \
            --cofold-sha256sums {input.cofold_sha256sums} \
            --base-assembly-zip "{params.base_assembly_zip}" \
            --ref-7h2o-pdb {input.ref_7h2o_pdb} \
            --receptors-154-dir "{params.receptors_154_dir}" \
            --submission-leaderboard-json {input.submission_leaderboard_json} \
            --processed-dir {params.processed_dir} \
            --out-summary-json {output.summary_json} \
            --require-release-assets \
            --workers {threads}
        """
