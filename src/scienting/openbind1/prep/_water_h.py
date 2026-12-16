# SPDX-FileCopyrightText: 2026 Scienting
# SPDX-License-Identifier: Apache-2.0
"""TIP3P water-H placement (steric & H-bond aware) and clean Amber-to-PDBQT conversion."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
from numpy.typing import NDArray

_AMBER_TO_STD_AA: dict[str, str] = {
    **dict.fromkeys(("HIP", "HIE", "HID"), "HIS"),
    **dict.fromkeys(("CYX", "CYM"), "CYS"),
    **{"ASH": "ASP", "GLH": "GLU", "LYN": "LYS"},
}
_AROM6 = frozenset({"CG", "CD1", "CD2", "CE1", "CE2", "CZ"})
_AROMH = frozenset({"CG", "CD2", "CE1"})
_AROMATIC_CARBONS: dict[str, frozenset[str]] = {
    **dict.fromkeys(("PHE", "TYR"), _AROM6),
    **dict.fromkeys(("HIS", "HIP", "HIE", "HID"), _AROMH),
    "TRP": frozenset({"CG", "CD1", "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"}),
}
_AD4_FALLBACK = {"C": "C", "N": "N", "O": "OA", "S": "SA", "H": "HD", "P": "P"}
_TIP3P_OH: float = 0.9572
_MIN_NORM_EPS: float = 1e-8
_SH_COVALENT_CUTOFF_ANG: float = 1.40


def _build_water_rotation_grid(
    n_dirs: int = 160, n_rolls: int = 12
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build deterministic unit-sphere TIP3P (H1, H2) offset vectors relative to water O."""
    half = float(np.deg2rad(104.52 / 2.0))
    hx, hy = _TIP3P_OH * float(np.sin(half)), _TIP3P_OH * float(np.cos(half))
    idx = np.arange(n_dirs, dtype=np.float64)
    z = 1.0 - 2.0 * (idx + 0.5) / float(n_dirs)
    r, phi = np.sqrt(np.maximum(0.0, 1.0 - z * z)), 2.0 * np.pi * idx / ((1.0 + 5.0**0.5) / 2.0)
    h1_list, h2_list = [], []
    for d in np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1):
        ref = np.array([1.0, 0.0, 0.0]) if abs(float(d[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(d, ref)
        u /= float(np.linalg.norm(u))
        v = np.cross(d, u)
        for roll in np.linspace(0.0, np.pi, n_rolls, endpoint=False):
            x_ax = float(np.cos(roll)) * u + float(np.sin(roll)) * v
            h1_list.append(hx * x_ax + hy * d)
            h2_list.append(-hx * x_ax + hy * d)
    return np.asarray(h1_list, dtype=np.float64), np.asarray(h2_list, dtype=np.float64)


def _build_water_lone_pair_vectors(
    h1_offsets: NDArray[np.float64], h2_offsets: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build unit tetrahedral lone-pair vectors ``(LP1, LP2)`` with zero-norm & collinear guards."""

    def _unit(v: NDArray[np.float64], msg: str) -> NDArray[np.float64]:
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        if np.any(n < _MIN_NORM_EPS):
            raise ValueError(msg)
        return np.asarray(v / n, dtype=np.float64)

    u1 = _unit(np.asarray(h1_offsets, dtype=np.float64), "Zero-norm O-H vector.")
    u2 = _unit(np.asarray(h2_offsets, dtype=np.float64), "Zero-norm O-H vector.")
    d_bis = _unit(u1 + u2, "Collinear O-H vectors cannot define water lone pairs.")
    diff_u = _unit(u1 - u2, "Coincident O-H vectors cannot define water lone pairs.")
    n_perp = _unit(np.cross(d_bis, diff_u), "Degenerate water plane normal.")
    ct, st = float(np.cos(np.deg2rad(54.735))), float(np.sin(np.deg2rad(54.735)))
    return -ct * d_bis + st * n_perp, -ct * d_bis - st * n_perp


_WATER_H1_OFFSETS, _WATER_H2_OFFSETS = _build_water_rotation_grid()
_WATER_UH1, _WATER_UH2 = _WATER_H1_OFFSETS / _TIP3P_OH, _WATER_H2_OFFSETS / _TIP3P_OH
_WATER_LP1, _WATER_LP2 = _build_water_lone_pair_vectors(_WATER_H1_OFFSETS, _WATER_H2_OFFSETS)


def _best_two_arm_alignment(
    arm1: NDArray[np.float64], arm2: NDArray[np.float64], targets_u: list[NDArray[np.float64]]
) -> NDArray[np.float64]:
    if not targets_u:
        return np.zeros(len(arm1), dtype=np.float64)
    c1, c2 = arm1 @ np.asarray(targets_u).T, arm2 @ np.asarray(targets_u).T
    best = np.maximum(np.max(c1, axis=1), np.max(c2, axis=1))
    if len(targets_u) > 1:
        pair = c1[:, :, None] + c2[:, None, :]
        pair[:, np.arange(len(targets_u)), np.arange(len(targets_u))] = -np.inf
        best = np.maximum(best, np.max(pair, axis=(1, 2)))
    return np.asarray(best, dtype=np.float64)


def _classify_hbond_environment(
    wpos: NDArray[np.float64],
    near_idx: NDArray[np.intp],
    rec_xyz: NDArray[np.float64],
    rec_els: NDArray[np.str_],
    bonded_hs: Mapping[int, Sequence[int]] | None,
    res: Sequence[str] | None,
    ans: Sequence[str] | None,
) -> tuple[NDArray[np.bool_], list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    """Classify near atoms into acceptors vs donors (S-H <= 1.40 A, excluding PRO:N)."""
    h_all = np.flatnonzero(rec_els == "H")
    near_acc, acc_u, don_u = np.zeros(len(near_idx), dtype=bool), [], []
    for loc_i, g_raw in enumerate(near_idx):
        g_i, el = int(g_raw), str(rec_els[int(g_raw)])
        if el not in ("O", "N", "S"):
            continue
        a_pos, oa = rec_xyz[g_i], rec_xyz[g_i] - wpos
        d_ow = float(np.linalg.norm(oa))
        if d_ow < 1e-6 or d_ow > 3.5:
            continue
        if bonded_hs is not None:
            b_hs = [int(h) for h in bonded_hs.get(g_i, ()) if 0 <= int(h) < len(rec_xyz)]
        else:
            cut = _SH_COVALENT_CUTOFF_ANG if el == "S" else 1.25
            h_d = np.linalg.norm(rec_xyz[h_all] - a_pos[None, :], axis=1)
            b_hs = [int(h_all[k]) for k in np.flatnonzero((h_d > 0.4) & (h_d <= cut))]
        xw_u, cos_cut = (wpos - a_pos) / d_ow, (0.50 if el == "O" else 0.35)
        don_hs = [
            wh / wh_n
            for h_i in b_hs
            for xh, wh in ((rec_xyz[h_i] - a_pos, rec_xyz[h_i] - wpos),)
            for xh_n, wh_n in ((float(np.linalg.norm(xh)), float(np.linalg.norm(wh))),)
            if xh_n >= _MIN_NORM_EPS and wh_n > _MIN_NORM_EPS and np.dot(xh / xh_n, xw_u) > cos_cut
        ]
        if don_hs:
            don_u.extend(don_hs)
        elif el == "O":
            near_acc[loc_i] = True
            acc_u.append(oa / d_ow)
        elif el == "N" and not b_hs:
            is_amide = bool(
                res
                and ans
                and str(res[g_i]).strip().upper() == "PRO"
                and str(ans[g_i]).strip().upper() == "N"
            )
            if not is_amide:
                d_n = np.linalg.norm(rec_xyz - a_pos[None, :], axis=1)
                for ci in np.flatnonzero((rec_els == "C") & (d_n > 0.4) & (d_n <= 1.50)):
                    d_c = np.linalg.norm(rec_xyz - rec_xyz[int(ci)][None, :], axis=1)
                    if np.any((rec_els == "O") & (d_c > 0.4) & (d_c <= 1.35)):
                        is_amide = True
                        break
            if not is_amide:
                near_acc[loc_i] = True
                acc_u.append(oa / d_ow)
    return near_acc, acc_u, don_u


def optimize_water_hydrogens(
    water_o_xyz: tuple[float, float, float] | NDArray[np.float64],
    receptor_xyz: NDArray[np.float64],
    receptor_elements: Sequence[str] | NDArray[Any],
    min_clearance: float = 2.0,
    *,
    hbond_aware: bool = False,
    acceptor_min_clearance: float = 1.65,
    bonded_hs: Mapping[int, Sequence[int]] | None = None,
    receptor_resnames: Sequence[str] | None = None,
    receptor_atom_names: Sequence[str] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Find an optimal clash-free TIP3P (H1, H2) orientation for a crystallographic water."""
    wpos, rec_xyz = np.asarray(water_o_xyz, dtype=np.float64), np.asarray(receptor_xyz, dtype=float)
    if not len(rec_xyz):
        return wpos + _WATER_H1_OFFSETS[0], wpos + _WATER_H2_OFFSETS[0], 99.0
    n_idx = np.flatnonzero(np.linalg.norm(rec_xyz - wpos, axis=1) <= 5.5)
    if not len(n_idx):
        return wpos + _WATER_H1_OFFSETS[0], wpos + _WATER_H2_OFFSETS[0], 99.0
    rec_els = np.asarray([str(e).upper() for e in receptor_elements])
    near_xyz, near_els = rec_xyz[n_idx], rec_els[n_idx]
    cand_h1, cand_h2 = wpos[None, :] + _WATER_H1_OFFSETS, wpos[None, :] + _WATER_H2_OFFSETS
    pair_min = np.minimum(
        np.linalg.norm(cand_h1[:, None, :] - near_xyz[None, :, :], axis=2),
        np.linalg.norm(cand_h2[:, None, :] - near_xyz[None, :, :], axis=2),
    )
    if not hbond_aware:
        min_d = np.min(pair_min, axis=1)
        ok_idx = np.where(min_d >= min_clearance)[0]
        on_m = np.isin(near_els, ("O", "N")) & (np.linalg.norm(near_xyz - wpos, axis=1) <= 3.5)
        acc_xyz = near_xyz[on_m]
        if not len(ok_idx):
            bi = int(np.argmax(min_d))
        elif not len(acc_xyz):
            bi = int(ok_idx[int(np.argmax(min_d[ok_idx]))])
        else:
            oa = acc_xyz - wpos[None, :]
            nrm = np.linalg.norm(oa, axis=1, keepdims=True)
            v_m = nrm[:, 0] >= 1e-6
            u_a = oa[v_m] / nrm[v_m]
            al = np.sum(np.maximum(_WATER_UH1[ok_idx] @ u_a.T, _WATER_UH2[ok_idx] @ u_a.T), axis=1)
            bi = int(ok_idx[int(np.argmax(0.05 * min_d[ok_idx] + al))])
        return cand_h1[bi].copy(), cand_h2[bi].copy(), float(min_d[bi])

    near_acc, acc_u, don_u = _classify_hbond_environment(
        wpos, n_idx, rec_xyz, rec_els, bonded_hs, receptor_resnames, receptor_atom_names
    )
    n_c = len(cand_h1)
    min_st = np.min(pair_min[:, ~near_acc], axis=1) if np.any(~near_acc) else np.full(n_c, 99.0)
    min_ac = np.min(pair_min[:, near_acc], axis=1) if np.any(near_acc) else np.full(n_c, 99.0)
    ok_idx = np.where((min_st >= min_clearance) & (min_ac >= acceptor_min_clearance))[0]
    if len(ok_idx):
        sc = _best_two_arm_alignment(_WATER_UH1[ok_idx], _WATER_UH2[ok_idx], acc_u)
        sc += _best_two_arm_alignment(_WATER_LP1[ok_idx], _WATER_LP2[ok_idx], don_u)
        bi = int(ok_idx[int(np.argmax(sc + 0.05 * min_st[ok_idx]))])
    else:
        bi = int(np.argmax(np.minimum(min_st, min_ac)))
    return cand_h1[bi].copy(), cand_h2[bi].copy(), float(min_st[bi])


def _extract_amber_h_topology(
    flat: list[tuple[int, gemmi.Residue, gemmi.Atom, str, NDArray[np.float64]]],
    prmtop_path: Path | None,
) -> tuple[list[float], dict[int, int], dict[int, list[int]]]:
    n_atoms = len(flat)
    charges, h_to_heavy = [0.0] * n_atoms, {}
    heavy_hs: dict[int, list[int]] = {}
    if prmtop_path is not None and prmtop_path.exists():
        raw_q: list[float] = []
        b_ints: list[int] = []
        sec: str | None = None
        for line in prmtop_path.read_text().splitlines():
            if line.startswith("%FLAG "):
                f = line.split()[1].strip()
                sec = f if f in ("CHARGE", "BONDS_INC_HYDROGEN") else None
            elif sec is not None and not line.startswith("%FORMAT"):
                for tok in line.split():
                    with contextlib.suppress(ValueError):
                        if sec == "CHARGE":
                            raw_q.append(float(tok) / 18.2223)
                        else:
                            b_ints.append(int(tok))
        if len(raw_q) != n_atoms:
            raise ValueError(f"prmtop atom count ({len(raw_q)}) != amber_pdb ({n_atoms})")
        charges = raw_q
        for k in range(0, len(b_ints) - 2, 3):
            i, j = b_ints[k] // 3, b_ints[k + 1] // 3
            if i < n_atoms and j < n_atoms and (flat[i][3] == "H") != (flat[j][3] == "H"):
                hi, hv = (i, j) if flat[i][3] == "H" else (j, i)
                h_to_heavy[hi] = hv
                heavy_hs.setdefault(hv, []).append(hi)
    res_hvy: dict[int, list[int]] = {}
    for idx, (r_idx, _, _, el, _) in enumerate(flat):
        if el != "H":
            res_hvy.setdefault(r_idx, []).append(idx)
    for idx, (r_idx, _, _, el, xyz) in enumerate(flat):
        if el == "H" and idx not in h_to_heavy:
            cands = ((float(np.linalg.norm(xyz - flat[j][4])), j) for j in res_hvy.get(r_idx, []))
            d_min, j_min = min(cands, default=(99.0, -1))
            if d_min < _SH_COVALENT_CUTOFF_ANG:
                h_to_heavy[idx] = j_min
                heavy_hs.setdefault(j_min, []).append(idx)
    return charges, h_to_heavy, heavy_hs


def _resolve_amber_orig_res_info(
    amber_res: list[tuple[str, gemmi.Residue]], source_pdb_path: Path | None
) -> list[tuple[str, int, str]]:
    std = _AMBER_TO_STD_AA.get
    if source_pdb_path is not None and source_pdb_path.exists():
        src_aas = [
            (ch.name or "A", int(r.seqid.num or 1), r.name.upper())
            for ch in gemmi.read_structure(str(source_pdb_path))[0]
            for r in ch
            if gemmi.find_tabulated_residue(std(r.name.upper(), r.name.upper())).is_amino_acid()
        ]
        if len(src_aas) == len(amber_res):
            return src_aas
    brk = None
    for i in range(len(amber_res) - 1):
        r0, r1 = amber_res[i][1], amber_res[i + 1][1]
        if "C" in r0 and "N" in r1 and r0["C"][0].pos.dist(r1["N"][0].pos) > 4.0:
            brk = i + 1
            break
    return [
        (
            cn.strip()[:1] or ("A" if (brk is None or i < brk) else "B"),
            int(r.seqid.num or (i + 1)),
            std(r.name.upper(), r.name.upper()),
        )
        for i, (cn, r) in enumerate(amber_res)
    ]


def write_clean_pdbqt_from_amber(
    amber_pdb_path: Path,
    out_pdbqt_path: Path,
    prmtop_path: Path | None = None,
    source_pdb_path: Path | None = None,
    res_map_path: Path | None = None,
    water_coords: list[tuple[float, float, float]] | None = None,
    water_min_clearance: float = 2.0,
    *,
    hbond_aware: bool = False,
) -> dict[str, Any]:
    """Convert an Amber ``tleap`` receptor PDB + ``prmtop`` into a physically accurate PDBQT."""
    amber_res = [(ch.name, r) for ch in gemmi.read_structure(str(amber_pdb_path))[0] for r in ch]
    flat: list[tuple[int, gemmi.Residue, gemmi.Atom, str, NDArray[np.float64]]] = []
    for r_idx, (_, r) in enumerate(amber_res):
        for a in r:
            el = a.element.name.upper()
            el = (a.name.strip().lstrip("0123456789")[:1] or "C").upper() if el in ("", "X") else el
            flat.append((r_idx, r, a, el, np.array([a.pos.x, a.pos.y, a.pos.z], dtype=float)))
    charges, h_to_heavy, heavy_hs = _extract_amber_h_topology(flat, prmtop_path)
    orig_info = _resolve_amber_orig_res_info(amber_res, source_pdb_path)
    by_amber, by_orig = {}, {}
    for i, (_, r) in enumerate(amber_res):
        aseq, (ch, num, on) = int(r.seqid.num or (i + 1)), orig_info[i]
        am = r.name.upper()
        by_amber[str(aseq)] = {"chain": ch, "resnum": num, "orig_resname": on, "amber_resname": am}
        by_orig[f"{ch}:{num}"] = aseq
    amber_res_map: dict[str, Any] = {"by_amber": by_amber, "by_orig": by_orig}

    merged_q, keep, n_pol_h, n_drop_h = list(charges), [True] * len(flat), 0, 0
    for idx, (_, _, _, el, _) in enumerate(flat):
        if el == "H":
            par = h_to_heavy.get(idx)
            if par is not None and flat[par][3] in ("N", "O", "S"):
                n_pol_h += 1
            else:
                keep[idx], n_drop_h = False, n_drop_h + 1
                if par is not None:
                    merged_q[par] += charges[idx]

    lines, serial, prev_ch, his_types = [], 1, None, {}
    for idx, (r_idx, r, a, el, _) in enumerate(flat):
        if not keep[idx]:
            continue
        och, onum, _ = orig_info[r_idx]
        if prev_ch is not None and och != prev_ch:
            lines.append("TER")
        prev_ch, rn, an = och, r.name.upper(), a.name.strip()
        if el == "N" and rn in ("HIS", "HIE", "HID", "HIP") and an in ("ND1", "NE2"):
            ad_t = "N" if heavy_hs.get(idx) else "NA"
            his_types[f"{och}:{rn}{onum}:{an}"] = ad_t
        elif el == "C":
            ad_t = "A" if an in _AROMATIC_CARBONS.get(rn, frozenset()) else "C"
        else:
            ad_t = _AD4_FALLBACK.get(el, "C")
        pan = f" {an:<3s}" if len(an) <= 3 else an[:4]
        lines.append(
            f"ATOM  {serial:5d} {pan:4s} {rn:>3s} {och:1s}{onum:4d}    "
            f"{a.pos.x:8.3f}{a.pos.y:8.3f}{a.pos.z:8.3f}  1.00  0.00    "
            f"{merged_q[idx]:+6.3f} {ad_t:<2s}"
        )
        serial += 1

    water_min_clearances: list[float] = []
    if water_coords:
        lines.append("TER")
        p_xyz, p_els = [it[4] for it in flat], [it[3] for it in flat]
        p_res = [it[1].name.upper() for it in flat]
        p_ans = [it[2].name.strip().upper() for it in flat]
        w_bhs: dict[int, list[int]] = {k: list(v) for k, v in heavy_hs.items()}
        for wi, w_raw in enumerate(water_coords, start=1):
            w_o = np.asarray(w_raw, dtype=np.float64)
            h1, h2, min_c = optimize_water_hydrogens(
                w_o,
                np.asarray(p_xyz),
                p_els,
                water_min_clearance,
                hbond_aware=hbond_aware,
                bonded_hs=w_bhs,
                receptor_resnames=p_res,
                receptor_atom_names=p_ans,
            )
            water_min_clearances.append(round(min_c, 3))
            w_triples = (("O", w_o, -0.834, "OA"), ("H1", h1, 0.417, "HD"), ("H2", h2, 0.417, "HD"))
            for an_w, pt, qv, ad in w_triples:
                lines.append(
                    f"HETATM{serial:5d}  {an_w:<2s} HOH W{wi:4d}    "
                    f"{pt[0]:8.3f}{pt[1]:8.3f}{pt[2]:8.3f}  1.00  0.00    {qv:+6.3f} {ad:<2s}"
                )
                serial += 1
            w_o_idx = len(p_xyz)
            w_bhs[w_o_idx] = [w_o_idx + 1, w_o_idx + 2]
            p_xyz.extend((w_o, h1, h2))
            p_els.extend(("O", "H", "H"))
            p_res.extend(("HOH", "HOH", "HOH"))
            p_ans.extend(("O", "H1", "H2"))

    map_out = res_map_path or (out_pdbqt_path.parent / "amber_res_map.json")
    for p in (out_pdbqt_path, map_out):
        p.parent.mkdir(parents=True, exist_ok=True)
    out_pdbqt_path.write_text("\n".join(lines) + "\n")
    map_out.write_text(json.dumps(amber_res_map, indent=2) + "\n")
    return {
        "pdbqt_path": str(out_pdbqt_path),
        "res_map_path": str(map_out),
        "n_atoms_written": serial - 1,
        "n_polar_h": n_pol_h,
        "n_nonpolar_h_dropped": n_drop_h,
        "his_n_types": his_types,
        "water_min_clearances": water_min_clearances,
        "amber_res_map": amber_res_map,
    }
