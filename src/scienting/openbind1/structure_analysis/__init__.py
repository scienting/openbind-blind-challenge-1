# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Crystallographic structure, density, geometry, SASA, and interaction analysis subpackage."""

from __future__ import annotations

from scienting.openbind1.structure_analysis.alignment import (
    ReferenceFrame7H2O,
    load_reference_7h2o,
)
from scienting.openbind1.structure_analysis.geometry import (
    classify_quadrant,
    compute_shrake_rupley_sasa,
    dihedral_deg,
    fibonacci_unit_sphere,
    kabsch_superpose,
)
from scienting.openbind1.structure_analysis.interactions import (
    compute_ligand_rdkit_descriptors,
    extract_ligand_interactions,
)
from scienting.openbind1.structure_analysis.pipeline import run_structure_analysis
from scienting.openbind1.structure_analysis.types import (
    AlignmentTransform,
    Asp129Rotamer,
    StructureAnalysisConfig,
    StructureAnalysisError,
    StructureAnalysisSummary,
    Tyr161State,
)

__all__ = [
    "AlignmentTransform",
    "Asp129Rotamer",
    "ReferenceFrame7H2O",
    "StructureAnalysisConfig",
    "StructureAnalysisError",
    "StructureAnalysisSummary",
    "Tyr161State",
    "classify_quadrant",
    "compute_ligand_rdkit_descriptors",
    "compute_shrake_rupley_sasa",
    "dihedral_deg",
    "extract_ligand_interactions",
    "fibonacci_unit_sphere",
    "kabsch_superpose",
    "load_reference_7h2o",
    "run_structure_analysis",
]
