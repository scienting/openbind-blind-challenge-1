# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage 05: Conserved water manifest, 131-DMSO MSCS hotspots, and pH 4.8 OpenMM soak shells."""

if MODE == "full_gpu":

    rule prepare_waters_and_ensemble:
        """Compile geometry-gated Tier-1/Tier-2 water manifest across all 154 P4_3 2 2 receptors."""
        input:
            mmcif_catalog="data/holo_library/mmcif_categorized/CATALOG.csv",
            catalog_json="data/holo_library/s1_holo_catalog.json",
            rank_csv="data/holo_library/p4322_154_lddt_lp_rank.csv",
            water_sites="data/holo_library/water_sites.json",
            m1_tel="data/holo_library/receptor_mapping_per_target.csv",
            splits="data/benchmark_142/benchmark_splits.json",
            bench_targets="data/benchmark_142/targets.csv",
            ldq="data/processed/ligand_density_quality.parquet",
        output:
            water_manifest="data/holo_library/water_manifest_154.json",
            ablation="data/holo_library/five_state_ensemble_ablation.json",
        threads: CPU_WORKERS
        container:
            CORE_CPU_IMG
        shell:
            """
            python scripts/prepare_waters_and_ensemble.py
            """

    rule build_mscs_hotspots:
        """Compile 131-DMSO (0-SO4) crystallographic MSCS hotspot map in the 7H2O frame."""
        input:
            cosolvents="data/processed/solvent_cosolvent_inventory.parquet",
            rec_7h2o="data/holo_library/receptors_154/7H2O.pdb",
            rank_csv="data/holo_library/p4322_154_lddt_lp_rank.csv",
            trimmed_wall="data/holo_library/p4322_symmetry_wall_trimmed80.pdb",
            splits="data/benchmark_142/benchmark_splits.json",
            bench_targets="data/benchmark_142/targets.csv",
            compat_csv="data/triage/bench142_compatibility.csv",
            pair_tel="data/triage/compatibility_pair_telemetry.csv.gz",
        output:
            hotspots="data/holo_library/zicpro_mscs_hotspots.json",
        threads: CPU_WORKERS
        container:
            CORE_CPU_IMG
        shell:
            """
            python scripts/build_mscs_hotspots.py
            """

    rule prepare_protomers:
        """Build pH 4.8 protonated receptors and enumerate Blind-400 protomer/tautomer states (OpenMM)."""
        input:
            rec_7h2o="data/holo_library/receptors_154/7H2O.pdb",
            rank_csv="data/holo_library/p4322_154_lddt_lp_rank.csv",
            m4_tel="data/triage/ligand_prep_telemetry.csv",
        output:
            prot_7h2o="data/holo_library/receptors_prot_ph48/7H2O.pdb",
            protomers="data/triage/protomer_pairs_175.json",
            tautomers="data/triage/ring_nh_tautomers_blind400.json",
        threads: CPU_WORKERS
        container:
            PHYSICS_SOAK_IMG
        shell:
            """
            python scripts/prepare_protomers.py
            """

    rule build_soak_shells:
        """Build 6-span capped P4_3 2 2 symmetry wall and pH 4.8 crystal-soak shells (OpenMM)."""
        input:
            catalog_json="data/holo_library/s1_holo_catalog.json",
            mmcif_catalog="data/holo_library/mmcif_categorized/CATALOG.csv",
            rec_7h2o="data/holo_library/receptors_154/7H2O.pdb",
            prot_7h2o="data/holo_library/receptors_prot_ph48/7H2O.pdb",
            trimmed_wall="data/holo_library/p4322_symmetry_wall_trimmed80.pdb",
            rank_csv="data/holo_library/p4322_154_lddt_lp_rank.csv",
            water_manifest="data/holo_library/water_manifest_154.json",
        output:
            soak_7h2o="data/holo_library/receptors_soak_ph48/7H2O.pdb",
            symwall_6span="data/holo_library/p4322_symwall_6span_capped.pdb",
        threads: CPU_WORKERS
        container:
            PHYSICS_SOAK_IMG
        shell:
            """
            python scripts/build_soak_shells.py
            """
