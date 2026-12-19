# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""Tarball SHA-256 verification, sequential ingestion, and confidence parsing for co-fold pools."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
import tarfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from scienting.openbind1.postmortem.types import PostmortemError

_IGNORED_TAR_DIRS: frozenset[str] = frozenset(
    {"exported_pdbs", "relax_stage", "all_pose_pdbs", "template", "templates"}
)
_LEAD_HEAVY_ATOM_MIN: int = 17
_CAL_BOUNDS_LEAD: dict[str, tuple[float, float]] = {
    "protenix": (0.84, 0.99),
    "openfold3": (0.82, 0.98),
}
_CAL_BOUNDS_FRAG: dict[str, tuple[float, float]] = {
    "protenix": (0.88, 0.98),
    "openfold3": (0.58, 0.89),
}


@dataclasses.dataclass(frozen=True, slots=True)
class CofoldPoolPoseRecord:
    """Coordinate-free per-pose record for one raw Protenix or OpenFold3 co-fold mmCIF."""

    target_id: str
    engine: str
    seed_id: str
    pose_tag: str
    extract_ok: bool
    is_submitted_winner: bool
    lig_iptm: float | None
    iptm: float | None
    ranking_score: float | None
    plddt: float | None
    cal_conf: float | None
    bisy_rmsd_a: float
    lddt_pli: float
    bisy_rmsd_nonchiral_a: float
    lddt_pli_nonchiral: float
    lddt_lp: float
    raw_cif_stereo_ok: bool
    raw_cif_tet_vol_ok: bool
    raw_min_tet_vol_a3: float | None
    raw_cif_pb27_pass: bool
    used_nonchiral_fallback: bool
    pass_raw_geom_stereo_1p5: bool
    pass_raw_official: bool
    pass_raw_stage08_strict: bool
    pass_raw_triage_2p0: bool
    pass_geometry_only_1p5: bool
    pass_geometry_only_2p0: bool
    lig_rmsd_to_submitted_a: float | None
    cif_quadrant: str
    cif_tyr161_state: str
    cif_asp129_rotamer: str


def sha256_file(path: Path) -> str:
    """Return streaming lowercase hex SHA-256 digest of ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite_float(val: Any) -> float | None:
    """Convert ``val`` to a finite Python float or return ``None``."""
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def parse_cofold_sha256sums(sha256sums_path: Path) -> dict[str, str]:
    """Parse expected raw co-fold tarball SHA-256 digests keyed by tarball basename."""
    if not sha256sums_path.is_file():
        raise PostmortemError(f"Missing co-fold SHA256SUMS manifest: {sha256sums_path}")
    expected: dict[str, str] = {}
    for line in sha256sums_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1].endswith("_raw_cofold_outputs.tar.gz"):
            expected[Path(parts[1]).name] = parts[0].lower()
    if not expected:
        raise PostmortemError(f"No raw co-fold tarballs pinned in {sha256sums_path}")
    return expected


def discover_and_verify_cofold_tarballs(
    cofold_chunks_dir: Path | None,
    sha256sums_path: Path,
    *,
    require: bool = False,
) -> tuple[list[Path], dict[str, str]] | None:
    """Locate and cryptographically verify all six raw co-fold chunk tarballs."""
    if cofold_chunks_dir is None or not cofold_chunks_dir.is_dir():
        if require:
            raise PostmortemError("Co-fold chunks directory missing with require_release_assets")
        return None
    expected = parse_cofold_sha256sums(sha256sums_path)
    found = sorted(cofold_chunks_dir.rglob("*_raw_cofold_outputs.tar.gz"))
    if not found:
        if require:
            raise PostmortemError("No *_raw_cofold_outputs.tar.gz tarballs found")
        return None
    by_name: dict[str, Path] = {}
    for p in found:
        if p.name in by_name:
            raise PostmortemError(f"Duplicate co-fold tarball basename detected: {p.name}")
        by_name[p.name] = p
    missing = sorted(set(expected) - set(by_name))
    if missing:
        raise PostmortemError(f"Incomplete co-fold tarball set; missing: {', '.join(missing)}")
    ordered: list[Path] = []
    digests: dict[str, str] = {}
    for name in sorted(expected):
        path = by_name[name]
        actual = sha256_file(path)
        if actual != expected[name]:
            raise PostmortemError(f"Co-fold tarball SHA-256 mismatch for {name}: {actual}")
        ordered.append(path)
        digests[name] = actual
    return ordered, digests


def load_and_verify_cofold_pool_pb27(
    pb27_json: Path,
    expected_tarball_digests: Mapping[str, str],
) -> tuple[dict[tuple[str, str, str], bool], str]:
    """Load and cryptographically verify the 5,560-pose PoseBusters v0.6.5 PB-27 ledger."""
    if not pb27_json.is_file():
        msg = (
            f"Missing co-fold pool PB-27 ledger: {pb27_json}. "
            "Generate via `pixi run -e physics python scripts/run_postmortem_analysis.py "
            "--write-cofold-pool-pb27-audit --pb27-only`."
        )
        raise PostmortemError(msg)
    doc = json.loads(pb27_json.read_text(encoding="utf-8"))
    if doc.get("cofold_tarballs_sha256") != dict(expected_tarball_digests):
        raise PostmortemError(
            "cofold_pool_posebusters.json tarball digests do not match SHA256SUMS"
        )
    per_pose = doc.get("per_pose")
    if not isinstance(per_pose, list) or not per_pose:
        raise PostmortemError(f"Invalid co-fold pool PB-27 ledger (missing per_pose): {pb27_json}")
    pb_map: dict[tuple[str, str, str], bool] = {}
    for row in per_pose:
        key = (str(row["target_id"]), str(row["engine"]), str(row["pose_tag"]))
        if key in pb_map:
            raise PostmortemError(f"Duplicate pose key in co-fold PB-27 ledger: {key}")
        pb_map[key] = bool(row["pb_pass"])
    return pb_map, sha256_file(pb27_json)


def infer_engine_from_path(rel_path: str) -> str:
    """Infer ``openfold3`` vs. ``protenix`` from an archive member path."""
    p = Path(rel_path)
    fname = p.name.lower()
    if fname.endswith("_model.cif"):
        return "openfold3"
    if "_sample_" in fname:
        return "protenix"
    for part in reversed(p.parts[:-1]):
        low = part.lower()
        has_p, has_o = "protenix" in low, ("of3" in low or "openfold" in low)
        if has_p and not has_o:
            return "protenix"
        if has_o and not has_p:
            return "openfold3"
    return "protenix"


def match_target_id_from_path(rel_path: str, valid_targets: set[str]) -> str | None:
    """Match a Blind-400 ``target_id`` from an archive member path."""
    m = re.search(r"(blind_challenge_\d{3})", rel_path)
    if m and m.group(1) in valid_targets:
        return m.group(1)
    parts = [p for p in Path(rel_path).parts if p]
    stem = Path(rel_path).stem
    for tid in sorted(valid_targets, key=len, reverse=True):
        if tid in parts or f"{tid}_195aa" in parts or stem.startswith(f"{tid}_") or stem == tid:
            return tid
    return None


def companion_conf_candidates(cif_rel_path: str, engine: str) -> list[str]:
    """Return candidate companion confidence JSON member paths for a raw CIF."""
    p = Path(cif_rel_path)
    if engine == "protenix":
        m = re.match(r"(.+?)_(sample_\d+)$", p.stem)
        return [str(p.parent / f"{m.group(1)}_summary_confidence_{m.group(2)}.json")] if m else []
    if p.stem.endswith("_model"):
        base = p.stem[: -len("_model")]
        return [str(p.parent / f"{base}_confidences_aggregated.json")]
    return []


def parse_confidence_dict(raw: Mapping[str, Any], engine: str) -> dict[str, float]:
    """Extract canonical scalar confidence metrics from Protenix or OpenFold3 JSON."""
    out: dict[str, float] = {}
    if (fv := _finite_float(raw.get("iptm"))) is not None:
        out["iptm"] = fv
    if engine == "protenix":
        if (fv := _finite_float(raw.get("ranking_score"))) is not None:
            out["ranking_score"] = fv
        if (fv := _finite_float(raw.get("plddt"))) is not None:
            out["plddt"] = fv
        cpm = raw.get("chain_pair_iptm")
        if (
            isinstance(cpm, list)
            and len(cpm) >= 3
            and isinstance(cpm[1], list)
            and len(cpm[1]) >= 3
            and (fv := _finite_float(cpm[1][2])) is not None
        ):
            out["lig_iptm"] = fv
        ci = raw.get("chain_iptm")
        if isinstance(ci, list) and len(ci) >= 3 and (fv := _finite_float(ci[2])) is not None:
            out.setdefault("lig_iptm", fv)
    else:
        if (fv := _finite_float(raw.get("sample_ranking_score"))) is not None:
            out["ranking_score"] = fv
        if (fv := _finite_float(raw.get("avg_plddt"))) is not None:
            out["plddt"] = fv
        for map_key in ("chain_pair_iptm", "bespoke_iptm"):
            sub = raw.get(map_key)
            if isinstance(sub, dict):
                for pair_key in ("(B, C)", "(C, B)"):
                    if (fv := _finite_float(sub.get(pair_key))) is not None:
                        out.setdefault("lig_iptm", fv)
                        break
    return out


def compute_calibrated_lig_confidence(
    conf: Mapping[str, float], engine: str, n_heavy: int
) -> float | None:
    """Reproduce exact Stage-08 calibrated ligand confidence in ``[0, 1]`` or ``None`` if absent."""
    bounds = _CAL_BOUNDS_LEAD if int(n_heavy) >= _LEAD_HEAVY_ATOM_MIN else _CAL_BOUNDS_FRAG
    if engine not in bounds or (val := _finite_float(conf.get("lig_iptm"))) is None:
        return None
    lo, hi = bounds[engine]
    return float(min(1.0, max(0.0, (val - lo) / (hi - lo))))


def extract_seed_id(pose_tag: str) -> str:
    """Extract canonical ``seed_<id>`` token from a Stage-08 ``pose_tag``."""
    for part in pose_tag.split("__"):
        if part.startswith("seed_"):
            return part
    return ""


def read_tarballs_by_target(
    tar_paths: list[Path], valid_targets: set[str]
) -> dict[str, list[tuple[str, str, bytes, dict[str, float]]]]:
    """Sequentially ingest all raw CIF bytes and companion confidence dicts per target."""
    by_target: dict[str, list[tuple[str, str, bytes, dict[str, float]]]] = {}
    seen: set[tuple[str, str, str]] = set()
    for tar_p in tar_paths:
        cifs: dict[str, bytes] = {}
        jsons: dict[str, bytes] = {}
        with tarfile.open(tar_p, "r:*") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                norm = member.name.lstrip("./")
                if any(part.lower() in _IGNORED_TAR_DIRS for part in Path(norm).parts):
                    continue
                is_cif = norm.endswith(".cif")
                is_conf = norm.endswith(".json") and (
                    "summary_confidence" in norm or "confidences_aggregated" in norm
                )
                if not (is_cif or is_conf):
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                if is_cif:
                    cifs[norm] = fh.read()
                else:
                    jsons[norm] = fh.read()
        for norm in sorted(cifs):
            tid = match_target_id_from_path(norm, valid_targets)
            if tid is None:
                continue
            eng = infer_engine_from_path(norm)
            tag_parts = [p for p in Path(norm).parts if p != "predictions"]
            pose_tag = "__".join(tag_parts[-3:]).removesuffix(".cif")
            key = (tid, eng, pose_tag)
            if key in seen:
                raise PostmortemError(f"Duplicate co-fold archive pose key detected: {key}")
            seen.add(key)
            conf: dict[str, float] = {}
            for cand in companion_conf_candidates(norm, eng):
                jb = jsons.get(cand.lstrip("./"))
                if jb is not None:
                    try:
                        raw_j = json.loads(jb.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as err:
                        raise PostmortemError(f"Corrupt companion confidence JSON: {cand}") from err
                    if not isinstance(raw_j, dict):
                        raise PostmortemError(f"Expected JSON object in companion file: {cand}")
                    conf = parse_confidence_dict(raw_j, eng)
                    break
            by_target.setdefault(tid, []).append((eng, pose_tag, cifs[norm], conf))
    for tid in by_target:
        by_target[tid].sort(key=lambda item: (item[0], item[1]))
    return by_target
