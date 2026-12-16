# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage 03: Crystallographic mmCIF categorization, S1 holo library, and 154-receptor standardization."""

if MODE == "full_gpu":

    rule categorize_mmcifs:
        """Categorize all raw RCSB mmCIFs by protease/non-protease, site, NS2B state, and space group."""
        input:
            prov="logs/01_provenance_verified.ok",
        output:
            catalog="data/holo_library/mmcif_categorized/CATALOG.csv",
        container:
            CORE_CPU_IMG
        shell:
            """
            python scripts/categorize_mmcifs.py
            """

    rule build_holo_library:
        """Purge non-S1 sites, align 187 S1 ligands (across 185 unique PDBs) to 7H2O, and export 5-state receptors and symmetry wall."""
        input:
            prov="logs/01_provenance_verified.ok",
            waters="data/processed/conserved_water_network.parquet",
        output:
            catalog_csv="data/holo_library/s1_holo_catalog.csv",
            catalog_json="data/holo_library/s1_holo_catalog.json",
            ref_7h2o="data/holo_library/receptors/7H2O.pdb",
            aligned_lig_anchor="data/holo_library/aligned_s1_ligands/5H4I_7HQ.sdf",
            symwall="data/holo_library/p4322_symmetry_wall.pdb",
            water_sites="data/holo_library/water_sites.json",
        threads: CPU_WORKERS
        container:
            CORE_CPU_IMG
        shell:
            """
            python scripts/build_holo_library.py
            """

    rule build_benchmark_142:
        """Freeze the 142-target non-covalent P4_3 2 2 orthosteric benchmark (ZIKV-Bench-142)."""
        input:
            ldq="data/processed/ligand_density_quality.parquet",
            entries="data/processed/zikv_entries_catalog.parquet",
        output:
            targets="data/benchmark_142/targets.csv",
        container:
            CORE_CPU_IMG
        shell:
            """
            python scripts/build_benchmark_142.py
            """

    rule standardize_receptors:
        """Standardize all 154 closed WT P4_3 2 2 receptors (195 aa, 1,476 heavy atoms) and LOO LDDT-LP ranks."""
        input:
            catalog_json="data/holo_library/s1_holo_catalog.json",
            symwall="data/holo_library/p4322_symmetry_wall.pdb",
            ldq="data/processed/ligand_density_quality.parquet",
            bench_targets="data/benchmark_142/targets.csv",
        output:
            rec_7h2o="data/holo_library/receptors_154/7H2O.pdb",
            rank_csv="data/holo_library/p4322_154_lddt_lp_rank.csv",
            trimmed_wall="data/holo_library/p4322_symmetry_wall_trimmed80.pdb",
            telemetry="data/holo_library/receptor_standardization_telemetry.json",
        threads: CPU_WORKERS
        container:
            CORE_CPU_IMG
        shell:
            """
            python scripts/standardize_receptors.py
            """
