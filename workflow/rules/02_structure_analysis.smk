# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Stage 02: Native-frame structure/density/SASA/RMSF analysis and styled Mol* (.mvsx) exports."""

if MODE == "full_gpu":

    rule analyze_raw_structures:
        """Compute all 15 processed Parquet tables and results/audit/crystallographic_stats.json."""
        input:
            prov="logs/01_provenance_verified.ok",
            ref_7h2o="data/holo_library/ref_7h2o_canonical.pdb",
        output:
            entries="data/processed/zikv_entries_catalog.parquet",
            methods="data/processed/experimental_methods_audit.parquet",
            ldq="data/processed/ligand_density_quality.parquet",
            waters="data/processed/conserved_water_network.parquet",
            cosolvents="data/processed/solvent_cosolvent_inventory.parquet",
            blind_triage="data/processed/blinded_ligand_triage.parquet",
            transforms="data/processed/alignment_transforms.parquet",
            plasticity="data/processed/pocket_plasticity.parquet",
            rmsf="data/processed/residue_rmsf.parquet",
            interactions="data/processed/ligand_interactions.parquet",
            blind_chem="data/processed/blind400_physicochemical.parquet",
            crystal_chem="data/processed/crystal_ligands_physicochemical.parquet",
            ns3_lattice="data/processed/ns3_lattice_and_open_shift.parquet",
            p4322_ligands="data/processed/p4322_holo_ligands.parquet",
            p4322_contacts="data/processed/p4322_residue_contacts.parquet",
            stats="results/audit/crystallographic_stats.json",
        threads: CPU_WORKERS
        container:
            CORE_CPU_IMG
        shell:
            """
            python scripts/analyze_structures.py --ref-7h2o-pdb {input.ref_7h2o}
            """

    rule export_molstar_ensembles:
        """Export curated Mol* (.mvsx + .cif/.pdb) quadrant, NS2B switch, medoid, and RMSF scenes."""
        input:
            prov="logs/01_provenance_verified.ok",
            ref_7h2o="data/holo_library/ref_7h2o_canonical.pdb",
            style="config/molstar_style.yaml",
            rmsf="data/processed/residue_rmsf.parquet",
            plasticity="data/processed/pocket_plasticity.parquet",
        output:
            quads="results/molstar/01_apo_vs_holo_4quadrants.mvsx",
            open_closed="results/molstar/02_closed_vs_open_ns2b.mvsx",
            medoids="results/molstar/03_pocket_plasticity_medoids.mvsx",
            rmsf_heavy="results/molstar/04_rmsf_heavy_bfactor.mvsx",
            zb="results/molstar/05_zb_factor_bfactor.mvsx",
            manifest="results/molstar/ensembles_manifest.json",
        container:
            CORE_CPU_IMG
        shell:
            """
            python scripts/export_molstar_ensembles.py \
                --ref-7h2o-pdb {input.ref_7h2o} \
                --style-yaml {input.style}
            """

    rule export_molstar_pocket_features:
        """Export curated Mol* (.mvsx) subpocket, chemotype, water/DMSO cluster, and symwall scenes."""
        input:
            prov="logs/01_provenance_verified.ok",
            ref_7h2o="data/holo_library/ref_7h2o_canonical.pdb",
            symwall="data/holo_library/p4322_symwall_6span_capped.pdb",
            style="config/molstar_style.yaml",
            transforms="data/processed/alignment_transforms.parquet",
            ldq="data/processed/ligand_density_quality.parquet",
            plasticity="data/processed/pocket_plasticity.parquet",
            waters="data/processed/conserved_water_network.parquet",
            cosolvents="data/processed/solvent_cosolvent_inventory.parquet",
        output:
            subpockets="results/molstar/06_pocket_subpockets.mvsx",
            chemotypes="results/molstar/07_representative_chemotypes.mvsx",
            solvents="results/molstar/08_waters_and_dmso_clusters.mvsx",
            symwall_ctx="results/molstar/09_p4322_symmetry_wall_context.mvsx",
            manifest="results/molstar/pocket_features_manifest.json",
        container:
            CORE_CPU_IMG
        shell:
            """
            python scripts/export_molstar_pocket_features.py \
                --ref-7h2o-pdb {input.ref_7h2o} \
                --symwall-pdb {input.symwall} \
                --style-yaml {input.style}
            """

    rule export_molstar_density:
        """Export native-frame paired mmCIF + trimmed 2Fo-Fc CCP4 maps + styled .mvsx scenes."""
        input:
            prov="logs/01_provenance_verified.ok",
            ref_7h2o="data/holo_library/ref_7h2o_canonical.pdb",
            style="config/molstar_style.yaml",
            methods="data/processed/experimental_methods_audit.parquet",
            ldq="data/processed/ligand_density_quality.parquet",
        output:
            manifest="results/molstar/density/density_manifest.json",
            readme="results/molstar/README.md",
        container:
            CORE_CPU_IMG
        shell:
            """
            python scripts/export_molstar_density.py \
                --ref-7h2o-pdb {input.ref_7h2o} \
                --style-yaml {input.style}
            """

    rule export_molstar_channels:
        """Compute periodic P 4_3 2 2 solvent channels and export styled Mol* .mvsx scene."""
        input:
            prov="logs/01_provenance_verified.ok",
            ref_7h2o="data/holo_library/ref_7h2o_canonical.pdb",
            style="config/molstar_style.yaml",
        output:
            mvsx="results/molstar/channels/10_p4322_solvent_channels.mvsx",
            summary="results/molstar/channels/solvent_channels_summary.json",
        container:
            CORE_CPU_IMG
        shell:
            """
            python scripts/export_molstar_channels.py \
                --ref-7h2o-pdb {input.ref_7h2o} \
                --style-yaml {input.style}
            """
