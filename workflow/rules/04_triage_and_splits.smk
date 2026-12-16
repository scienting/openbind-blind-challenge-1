# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage 04: Blind-400 S1 chemical triage, zero-leakage benchmark splits, receptor mapping, and ligand prep audit."""

if MODE == "full_gpu":

    rule build_triage:
        """Compute clean S1-only Blind-400 chemical triage against the aligned holo library."""
        input:
            catalog_json="data/holo_library/s1_holo_catalog.json",
            ref_7h2o="data/holo_library/receptors/7H2O.pdb",
            old_triage="data/processed/blinded_ligand_triage.parquet",
        output:
            triage_csv="data/triage/blind400_triage.csv",
            triage_json="data/triage/blind400_triage.json",
        threads: CPU_WORKERS
        container:
            CORE_CPU_IMG
        shell:
            """
            python scripts/build_triage.py
            """

    rule build_benchmark_splits:
        """Construct zero-leakage Crystal-LOO, Series-LOO, and temporal splits for ZIKV-Bench-142."""
        input:
            bench_targets="data/benchmark_142/targets.csv",
            triage_csv="data/triage/blind400_triage.csv",
            catalog_json="data/holo_library/s1_holo_catalog.json",
            ref_7h2o="data/holo_library/receptors/7H2O.pdb",
            entries="data/processed/zikv_entries_catalog.parquet",
            ldq="data/processed/ligand_density_quality.parquet",
        output:
            splits="data/benchmark_142/benchmark_splits.json",
            unseen17="data/benchmark_142/unseen17_manifest.csv",
        threads: CPU_WORKERS
        container:
            CORE_CPU_IMG
        shell:
            """
            python scripts/build_benchmark_splits.py
            """

    rule map_receptors:
        """Evaluate zero-leakage quadrant-conditioned receptor selection policies on ZIKV-Bench-142."""
        input:
            bench_targets="data/benchmark_142/targets.csv",
            splits="data/benchmark_142/benchmark_splits.json",
            catalog_json="data/holo_library/s1_holo_catalog.json",
            rec_7h2o="data/holo_library/receptors_154/7H2O.pdb",
            rank_csv="data/holo_library/p4322_154_lddt_lp_rank.csv",
            ldq="data/processed/ligand_density_quality.parquet",
        output:
            telemetry="data/holo_library/receptor_mapping_per_target.csv",
            summary="data/holo_library/receptor_mapping_summary.json",
        threads: CPU_WORKERS
        container:
            CORE_CPU_IMG
        shell:
            """
            python scripts/map_receptors.py
            """

    rule build_compatibility_matrix:
        """Compute Blind-400 locked-122 vs. unlocked-278 starting-structure map and Bench-142 compatibility matrix."""
        input:
            bench_targets="data/benchmark_142/targets.csv",
            splits="data/benchmark_142/benchmark_splits.json",
            triage_json="data/triage/blind400_triage.json",
            catalog_json="data/holo_library/s1_holo_catalog.json",
            mmcif_catalog="data/holo_library/mmcif_categorized/CATALOG.csv",
            rec_7h2o="data/holo_library/receptors_154/7H2O.pdb",
            rank_csv="data/holo_library/p4322_154_lddt_lp_rank.csv",
            trimmed_wall="data/holo_library/p4322_symmetry_wall_trimmed80.pdb",
            ldq="data/processed/ligand_density_quality.parquet",
        output:
            starting_map="data/triage/blind400_starting_structure_map.csv",
            compat_csv="data/triage/bench142_compatibility.csv",
            pair_tel="data/triage/compatibility_pair_telemetry.csv.gz",
            summary="data/triage/compatibility_matrix_summary.json",
        threads: CPU_WORKERS
        container:
            CORE_CPU_IMG
        shell:
            """
            python scripts/build_compatibility_matrix.py
            """

    rule audit_ligand_prep:
        """Audit SMILES stereochemistry, CONECT serialization, and pH 4.8 protonation across Blind-400 + Bench-142."""
        input:
            bench_targets="data/benchmark_142/targets.csv",
            rec_7h2o="data/holo_library/receptors_154/7H2O.pdb",
            prov="logs/01_provenance_verified.ok",
        output:
            telemetry="data/triage/ligand_prep_telemetry.csv",
            audit_json="data/triage/ligand_prep_audit.json",
        threads: CPU_WORKERS
        container:
            CORE_CPU_IMG
        shell:
            """
            python scripts/audit_ligand_prep.py
            """
