# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""MolViewSpec (.mvsj / .mvsx) builder applying consistent Scienting styling from YAML."""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from scienting.openbind1.structure_analysis.types import StructureAnalysisError

MVS_SPEC_VERSION: str = "1.4"


@dataclass(frozen=True, slots=True)
class MolstarStyle:
    """Typed container for ``config/molstar_style.yaml``."""

    background_color: str
    palette: dict[str, str]
    model_colors: tuple[str, ...]
    symmetry_wall_opacity: float
    density_2fofc_sigma: float
    density_2fofc_opacity: float
    density_2fofc_wireframe: bool
    channel_water_isovalue_a: float
    channel_water_opacity: float
    channel_ligand_isovalue_a: float
    channel_ligand_opacity: float


def load_molstar_style(style_yaml: Path = Path("config/molstar_style.yaml")) -> MolstarStyle:
    """Load and validate the shared Mol* styling configuration YAML.

    Raises:
        StructureAnalysisError: If ``style_yaml`` is missing or lacks required sections.
    """
    if not style_yaml.is_file():
        msg = f"Mol* style configuration not found: {style_yaml}"
        raise StructureAnalysisError(msg)
    raw: Any = yaml.safe_load(style_yaml.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "palette" not in raw or "canvas" not in raw:
        msg = f"Malformed Mol* style YAML: {style_yaml}"
        raise StructureAnalysisError(msg)
    reps = raw.get("representations", {})
    return MolstarStyle(
        background_color=str(raw["canvas"]["background_color"]),
        palette={str(k): str(v) for k, v in raw["palette"].items()},
        model_colors=tuple(str(c) for c in raw.get("model_colors", ("#4E79A7",))),
        symmetry_wall_opacity=float(reps.get("symmetry_wall_opacity", 0.40)),
        density_2fofc_sigma=float(reps.get("density_2fofc_sigma", 1.2)),
        density_2fofc_opacity=float(reps.get("density_2fofc_opacity", 0.45)),
        density_2fofc_wireframe=bool(reps.get("density_2fofc_wireframe", True)),
        channel_water_isovalue_a=float(reps.get("channel_water_isovalue_a", 1.4)),
        channel_water_opacity=float(reps.get("channel_water_opacity", 0.16)),
        channel_ligand_isovalue_a=float(reps.get("channel_ligand_isovalue_a", 3.0)),
        channel_ligand_opacity=float(reps.get("channel_ligand_opacity", 0.45)),
    )


def _node(
    kind: str, params: dict[str, Any] | None = None, children: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    out: dict[str, Any] = {"kind": kind}
    if params:
        out["params"] = params
    if children:
        out["children"] = children
    return out


def make_component(
    selector: str | dict[str, Any] | list[dict[str, Any]],
    *,
    rep_type: str,
    color: str,
    opacity: float | None = None,
    size_factor: float | None = None,
) -> dict[str, Any]:
    """Create a MolViewSpec ``component -> representation -> color (+opacity)`` subtree."""
    rep_params: dict[str, Any] = {"type": rep_type}
    if size_factor is not None:
        rep_params["size_factor"] = size_factor
    rep_children: list[dict[str, Any]] = [_node("color", {"color": color})]
    if opacity is not None:
        rep_children.append(_node("opacity", {"opacity": opacity}))
    return _node(
        "component",
        {"selector": selector},
        [_node("representation", rep_params, rep_children)],
    )


def build_structure_download_node(
    *,
    filename: str,
    fmt: str,
    structure_children: list[dict[str, Any]],
    model_index: int | None = None,
) -> dict[str, Any]:
    """Build a ``download -> parse -> structure`` MolViewSpec branch for a bundled local file."""
    struct_params: dict[str, Any] = {"type": "model"}
    if model_index is not None:
        struct_params["model_index"] = model_index
    return _node(
        "download",
        {"url": filename},
        [
            _node(
                "parse",
                {"format": fmt},
                [_node("structure", struct_params, structure_children)],
            )
        ],
    )


def build_volume_download_node(
    *,
    filename: str,
    style: MolstarStyle,
) -> dict[str, Any]:
    """Build a ``download -> parse(map) -> volume -> volume_representation`` branch for CCP4."""
    vol_rep = _node(
        "volume_representation",
        {
            "type": "isosurface",
            "relative_isovalue": style.density_2fofc_sigma,
            "show_wireframe": style.density_2fofc_wireframe,
            "show_faces": not style.density_2fofc_wireframe,
        },
        [
            _node("color", {"color": style.palette["density_2fofc"]}),
            _node("opacity", {"opacity": style.density_2fofc_opacity}),
        ],
    )
    return _node(
        "download",
        {"url": filename},
        [_node("parse", {"format": "map"}, [_node("volume", {}, [vol_rep])])],
    )


def build_absolute_volume_node(
    *,
    filename: str,
    isosurfaces: list[tuple[float, str, float, bool]],
) -> dict[str, Any]:
    """Build a CCP4 volume node with one or more ``absolute_isovalue`` isosurfaces.

    Args:
        filename: Bundled CCP4 map member name inside the ``.mvsx`` archive.
        isosurfaces: List of ``(absolute_isovalue, hex_color, opacity, show_wireframe)``.
    """
    vol_children: list[dict[str, Any]] = []
    for iso, color, opacity, wireframe in isosurfaces:
        vol_children.append(
            _node(
                "volume_representation",
                {
                    "type": "isosurface",
                    "absolute_isovalue": iso,
                    "show_wireframe": wireframe,
                    "show_faces": not wireframe,
                },
                [
                    _node("color", {"color": color}),
                    _node("opacity", {"opacity": opacity}),
                ],
            )
        )
    return _node(
        "download",
        {"url": filename},
        [_node("parse", {"format": "map"}, [_node("volume", {}, vol_children)])],
    )


def write_mvsx_archive(
    *,
    out_mvsx: Path,
    title: str,
    description: str,
    style: MolstarStyle,
    root_children: list[dict[str, Any]],
    bundled_files: dict[str, Path],
) -> None:
    """Write a self-contained ``.mvsx`` ZIP archive (``index.mvsj`` + bundled data files).

    Args:
        out_mvsx: Destination ``.mvsx`` path.
        title: Human-readable scene title shown in Mol*.
        description: Short scientific caption embedded in metadata.
        style: Loaded ``MolstarStyle`` providing background color.
        root_children: Top-level download/structure/volume nodes under ``root``.
        bundled_files: Mapping ``archive_member_name -> local_file_path``.

    Raises:
        StructureAnalysisError: If any referenced bundled file does not exist.
    """
    for member, fpath in bundled_files.items():
        if not fpath.is_file():
            msg = f"Cannot bundle missing asset {member!r} from {fpath}"
            raise StructureAnalysisError(msg)

    mvsj_payload: dict[str, Any] = {
        "kind": "single",
        "metadata": {
            "title": title,
            "description": description,
            "timestamp": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "version": MVS_SPEC_VERSION,
        },
        "root": _node(
            "root",
            {},
            [
                _node("canvas", {"background_color": style.background_color}),
                *root_children,
            ],
        ),
    }

    out_mvsx.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_mvsx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("index.mvsj", json.dumps(mvsj_payload, indent=2) + "\n")
        for member, fpath in sorted(bundled_files.items()):
            zf.write(fpath, arcname=member)
