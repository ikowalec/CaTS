"""Local spatial overlap of signed NTO amplitude cubes; no HPC execution.

The atom map is explicit and fixed: corresponding Au atoms in source order.
This is a geometry-conditioned orbital comparison, not an overlap of many-body
states or of alpha and beta spin functions. No symmetry permutation maximization
or adsorbate deletion/projection is silently applied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from ase.io.cube import read_cube
from ase.units import Bohr
from scipy.ndimage import map_coordinates


def read_amplitude(path):
    with Path(path).open(encoding="utf-8") as handle:
        cube = read_cube(handle)
    if len(cube["datas"]) != 1:
        raise ValueError("Expected one signed orbital amplitude per cube")
    data = cube["data"]
    if not np.isfinite(data).all():
        raise ValueError("Expected a finite NTO amplitude")
    return cube


def align_cluster(reference, candidate, candidate_cluster_order=None):
    """Align corresponding Cu/Au cluster atoms without fitting moving adsorbates."""
    ref_ids = np.flatnonzero(np.isin(reference["atoms"].numbers, (29, 79)))
    cand_ids = np.flatnonzero(np.isin(candidate["atoms"].numbers, (29, 79)))
    if len(ref_ids) < 3 or len(ref_ids) != len(cand_ids):
        raise ValueError("Cubes must contain the same Cu/Au cluster with at least three atoms")
    count = len(ref_ids)
    order = list(range(count)) if candidate_cluster_order is None else list(candidate_cluster_order)
    if sorted(order) != list(range(count)):
        raise ValueError(f"candidate_cluster_order must be a permutation of 0..{count - 1}")
    cand_ids = cand_ids[order]
    if not np.array_equal(
        reference["atoms"].numbers[ref_ids], candidate["atoms"].numbers[cand_ids]
    ):
        raise ValueError("Mapped cluster elements differ between cubes")
    ref = reference["atoms"].positions[ref_ids]
    cand = candidate["atoms"].positions[cand_ids]
    rc, cc = ref.mean(axis=0), cand.mean(axis=0)
    u, _, vt = np.linalg.svd((cand - cc).T @ (ref - rc))
    correction = np.diag([1.0, 1.0, np.linalg.det(u @ vt)])
    rotation = u @ correction @ vt
    translation = rc - cc @ rotation
    rmsd = float(np.sqrt(np.mean(np.sum((cand @ rotation + translation - ref) ** 2, axis=1))))
    return rotation, translation, rmsd, ref_ids.tolist(), cand_ids.tolist()


def norm(cube):
    # Cube amplitudes are atomic units; ASE converts coordinates to angstrom.
    volume = abs(np.linalg.det(cube["spacing"])) / Bohr ** 3
    value = float(np.sum(cube["data"] ** 2) * volume)
    if value <= 0 or not np.isfinite(value):
        raise ValueError("Invalid orbital norm or grid spacing")
    return value


def integrate_on_grid(grid, other, rotation, translation):
    """Transform grid points into other's coordinates: x_other = x_grid R + t."""
    data = grid["data"]
    inverse_spacing = np.linalg.inv(other["spacing"])
    inner, resampled_norm = 0.0, 0.0
    yz = np.indices(data.shape[1:]).reshape(2, -1).T
    # ponytail: linear interpolation, finer retained cubes if convergence fails.
    for i in range(data.shape[0]):
        indices = np.column_stack((np.full(len(yz), i), yz))
        xyz = grid["origin"] + indices @ grid["spacing"]
        coords = ((xyz @ rotation + translation - other["origin"]) @ inverse_spacing).T
        # Roundoff from rigid transforms must not discard valid boundary nodes.
        for axis, size in enumerate(other["data"].shape):
            coords[axis, np.abs(coords[axis]) < 1e-8] = 0.0
            coords[axis, np.abs(coords[axis] - (size - 1)) < 1e-8] = size - 1
        values = map_coordinates(other["data"], coords, order=1, mode="constant", cval=0.0, prefilter=False)
        inner += float(np.dot(data[i].ravel(), values))
        resampled_norm += float(np.dot(values, values))
    volume = abs(np.linalg.det(grid["spacing"])) / Bohr ** 3
    return inner * volume, resampled_norm * volume


def compare(reference, candidate, candidate_cluster_order=None):
    rotation, translation, rmsd, ref_ids, cand_ids = align_cluster(
        reference, candidate, candidate_cluster_order
    )
    nr, nc = norm(reference), norm(candidate)
    # candidate -> reference: x_ref = x_candidate R + t
    ir, sampled_c = integrate_on_grid(reference, candidate, rotation.T, -translation @ rotation.T)
    ic, sampled_r = integrate_on_grid(candidate, reference, rotation, translation)
    sr, sc = ir / np.sqrt(nr * nc), ic / np.sqrt(nr * nc)
    flags = []
    if abs(sr - sc) > 0.005:
        flags.append("Overlap is grid-sensitive: obtain finer cubes before interpretation")
    if abs(sampled_c / nc - 1) > 0.02 or abs(sampled_r / nr - 1) > 0.02:
        flags.append("Resampled norm differs by >2%: check grid coverage/interpolation")
    if abs(nr - 1) > 0.02 or abs(nc - 1) > 0.02:
        flags.append("Native orbital norm differs from 1 by >2%: check cube coverage/units")
    if max(abs(sr), abs(sc)) > 1.005:
        flags.append("Numerical overlap exceeds unity: refine integration")
    if rmsd > 0.3:
        flags.append("Cluster alignment RMSD exceeds 0.3 angstrom: verify atom map/distortion")
    return {
        "status": "needs_grid_or_mapping_check" if flags else "numerical_checks_passed",
        "cluster_rmsd_A": rmsd,
        "au_rmsd_A": rmsd,  # Legacy key retained for existing Au20 result readers.
        "reference_cluster_indices_0based": ref_ids,
        "candidate_cluster_indices_0based": cand_ids,
        "candidate_to_reference_rotation": rotation.tolist(),
        "candidate_to_reference_translation_A": translation.tolist(),
        "reference_native_norm": nr, "candidate_native_norm": nc,
        "candidate_resampled_norm_ratio": sampled_c / nc,
        "reference_resampled_norm_ratio": sampled_r / nr,
        "signed_overlap_reference_grid": float(sr),
        "signed_overlap_candidate_grid": float(sc),
        "squared_overlap_reference_grid": float(sr ** 2),
        "squared_overlap_candidate_grid": float(sc ** 2),
        "squared_overlap_mean": float(((sr + sc) / 2) ** 2),
        "warnings": flags,
        "method": "full-space signed amplitude; fixed Cu/Au cluster map; proper Kabsch rotation; linear grid interpolation; native-norm normalization",
        "caveat": "Agreement between the two grids is a diagnostic, not a substitute for independent finer-grid convergence",
    }


def compare_nto_pair(reference_hole, reference_particle, candidate_hole, candidate_particle, candidate_cluster_order=None):
    """Score continuity only when both dominant hole and particle NTOs persist."""
    hole = compare(reference_hole, candidate_hole, candidate_cluster_order)
    particle = compare(reference_particle, candidate_particle, candidate_cluster_order)
    combined = float(np.sqrt(hole["squared_overlap_mean"] * particle["squared_overlap_mean"]))
    return {"paired_overlap": combined, "hole": hole, "particle": particle}


def weighted_nto_density(pairs, role):
    """Build phase-insensitive attachment/detachment density from weighted NTOs."""

    cubes = [(float(pair["weight"]), pair[role]) for pair in pairs]
    if not cubes or sum(weight for weight, _cube in cubes) <= 0:
        raise ValueError("At least one positively weighted NTO pair is required")
    reference = cubes[0][1]
    density = np.zeros_like(reference["data"])
    for weight, cube in cubes:
        if cube["data"].shape != density.shape or not np.allclose(cube["origin"], reference["origin"]) or not np.allclose(cube["spacing"], reference["spacing"]):
            raise ValueError("NTOs from one state must share a cube grid")
        density += weight * cube["data"] ** 2
    return {**reference, "data": density / sum(weight for weight, _cube in cubes)}


def compare_nto_density_sets(reference_pairs, candidate_pairs, candidate_cluster_order=None):
    """Compare weighted hole/electron densities for truncated multi-pair NTO states."""

    hole = compare(weighted_nto_density(reference_pairs, "hole"), weighted_nto_density(candidate_pairs, "hole"), candidate_cluster_order)
    particle = compare(weighted_nto_density(reference_pairs, "particle"), weighted_nto_density(candidate_pairs, "particle"), candidate_cluster_order)
    combined = float(np.sqrt(hole["squared_overlap_mean"] * particle["squared_overlap_mean"]))
    return {"paired_density_overlap": combined, "hole_density": hole, "particle_density": particle}


def nto_subspace_projection(reference_pairs, candidate_pairs, candidate_cluster_order=None):
    """Project candidate NTO hole/particle subspaces onto reference NTO subspaces.

    Computes P = sum_{a,b} w_a w_b |<phi_a | phi_b>|^2 (both raw NTO-eigenvalue
    weighted and weight-normalized) plus spin-resolved contributions by candidate spin.
    """
    ref_total = sum(float(p.get("weight") or 0.0) for p in reference_pairs)
    cand_total = sum(float(p.get("weight") or 0.0) for p in candidate_pairs)
    if ref_total <= 0 or cand_total <= 0:
        raise ValueError("Positive NTO pair weights are required for projection")

    out = {"ref_weight_sum": ref_total, "cand_weight_sum": cand_total}
    rmsd = None
    for role in ("hole", "particle"):
        raw = 0.0
        by_spin = {}
        for ref_pair in reference_pairs:
            wa = float(ref_pair.get("weight") or 0.0)
            for cand_pair in candidate_pairs:
                wb = float(cand_pair.get("weight") or 0.0)
                cmp_res = compare(ref_pair[role], cand_pair[role], candidate_cluster_order)
                if rmsd is None:
                    rmsd = cmp_res["cluster_rmsd_A"]
                term = wa * wb * float(cmp_res["squared_overlap_mean"])
                raw += term
                spin = str(cand_pair.get("spin") or "restricted")
                by_spin[spin] = by_spin.get(spin, 0.0) + term
        out[f"{role}_proj"] = float(raw)
        out[f"{role}_proj_norm"] = float(raw / (ref_total * cand_total))
        out[f"{role}_by_spin"] = {k: float(v) for k, v in sorted(by_spin.items())}
    out["paired_proj"] = float(np.sqrt(out["hole_proj"] * out["particle_proj"]))
    out["paired_proj_norm"] = float(np.sqrt(out["hole_proj_norm"] * out["particle_proj_norm"]))
    out["cluster_rmsd_A"] = rmsd
    return out


def _ensure_molden(source_dir: Path, work_dir: Path) -> Path:
    for name in ("orca.molden.input", "orca.molden"):
        p = source_dir / name
        if p.is_file():
            return p
    gbw = source_dir / "orca.gbw"
    if not gbw.is_file():
        raise FileNotFoundError(f"Missing orca.molden.input and orca.gbw in {source_dir}")
    work_dir.mkdir(parents=True, exist_ok=True)
    local_molden = work_dir / "orca.molden.input"
    if local_molden.is_file():
        return local_molden
    import os
    import shutil
    import subprocess

    local_gbw = work_dir / "orca.gbw"
    if not local_gbw.is_file():
        shutil.copy2(gbw, local_gbw)
    conv = shutil.which("orca_2mkl") or str(Path(os.environ.get("ORCADIR", "")) / "orca_2mkl")
    if not Path(conv).is_file() and shutil.which(conv) is None:
        raise RuntimeError("orca_2mkl not found; cannot generate orca.molden.input")
    subprocess.run([conv, "orca", "-molden"], cwd=work_dir, check=True)
    return local_molden


def _export_one_state_nto(args):
    molden, orca_out, state, state_dir, max_pairs, target_coverage, grid_quality, runner, min_pair_weight = args
    import os
    from cats.multiwfn.nto import nto_routine

    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    manifest = state_dir / "nto_meta.json"
    if manifest.is_file():
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if all((state_dir / Path(p["hole_cube"]).name).is_file() and (state_dir / Path(p["particle_cube"]).name).is_file() for p in meta.get("pairs", [])):
            return int(state), meta
    prev = Path.cwd()
    os.chdir(state_dir)
    try:
        kw = {"max_pairs": int(max_pairs), "target_coverage": float(target_coverage), "grid_quality": int(grid_quality), "overwrite": True, "min_pair_weight": min_pair_weight}
        if runner is not None:
            kw["runner"] = runner
        res = nto_routine(str(molden), str(orca_out), int(state), output_prefix=f"state_{int(state):03d}_nto", **kw)
    finally:
        os.chdir(prev)
    manifest.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return int(state), res


def _load_exported_pairs(state_dir: Path, meta: dict) -> list[dict]:
    pairs = []
    for p in meta.get("pairs", []):
        w = p.get("weight")
        pairs.append({
            "spin": p.get("spin", "restricted"),
            "weight": 1.0 if w is None else float(w),
            "hole": read_amplitude(state_dir / Path(p["hole_cube"]).name),
            "particle": read_amplitude(state_dir / Path(p["particle_cube"]).name),
        })
    return pairs


_HARTREE_TO_EV = 27.211386245988


def _parse_molden_mo_info(molden_path: Path) -> dict[str, dict]:
    """Parse [MO] in a Molden file into {orb_label: {selector, spin, occup, ene_ha, ene_ev, is_occupied}}."""
    text = Path(molden_path).read_text(encoding="utf-8", errors="replace")
    mo_sec = re.split(r"(?mi)^\s*\[MO\]\s*$", text, maxsplit=1)
    if len(mo_sec) < 2:
        return {}
    alphas, betas = [], []
    cur_spin, cur_ene = "Alpha", None
    for raw in mo_sec[1].splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("["):
            break
        if line.startswith("Ene="):
            cur_ene = float(line.split("=", 1)[1].split()[0])
        elif line.startswith("Spin="):
            cur_spin = line.split("=", 1)[1].strip()
        elif line.startswith("Occup="):
            occ = float(line.split("=", 1)[1].split()[0])
            (betas if cur_spin.lower().startswith("b") else alphas).append((occ, cur_ene))
            cur_spin, cur_ene = "Alpha", None
    unrestricted = bool(betas)
    info = {}
    for suffix, entries, pfx, spin_name in (
        ("a", alphas, "a" if unrestricted else "", "alpha" if unrestricted else "restricted"),
        ("b", betas, "b", "beta"),
    ):
        if not entries:
            continue
        homo = max((i for i, (occ, _ene) in enumerate(entries) if occ > 0.5), default=-1)
        lumo = homo + 1
        for i, (occ, ene_ha) in enumerate(entries):
            sel = (
                (f"h{pfx}" if i == homo else f"h{pfx}-{homo - i}")
                if i <= homo
                else (f"l{pfx}" if i == lumo else f"l{pfx}+{i - lumo}")
            )
            info[f"{i}{suffix}"] = {
                "orb": f"{i}{suffix}",
                "selector": sel,
                "spin": spin_name,
                "occup": float(occ),
                "ene_ha": ene_ha,
                "ene_ev": None if ene_ha is None else float(ene_ha * _HARTREE_TO_EV),
                "homo_offset": int(i - homo),
                "is_occupied": bool(i <= homo),
            }
    return info


def _molden_mo_selectors(molden_path: Path) -> dict[str, str]:
    """Map ORCA 0-based orbital labels ('49a', '49b') to Multiwfn frontier selectors."""
    return {orb: meta["selector"] for orb, meta in _parse_molden_mo_info(molden_path).items()}


def _export_one_mo_cube(args):
    molden, label, selector, mo_dir, grid_quality, runner = args
    import os
    from cats.multiwfn.nto import get_nto_cube_routine_config
    from cats.multiwfn.tools import run_multiwfn, save_routine_config

    molden = str(Path(molden).resolve())
    mo_dir = Path(mo_dir).resolve()
    mo_dir.mkdir(parents=True, exist_ok=True)
    target = mo_dir / f"mo_{label}.cub"
    if target.is_file() and target.stat().st_size:
        return label, str(target)
    prev = Path.cwd()
    os.chdir(mo_dir)
    try:
        cfg = mo_dir / f"mo_{label}_config.txt"
        log = mo_dir / f"mo_{label}_log.txt"
        raw = Path("MOvalue.cub")
        raw.unlink(missing_ok=True)
        save_routine_config(get_nto_cube_routine_config(str(molden), selector, grid_quality=int(grid_quality)), str(cfg))
        (runner or run_multiwfn)(str(cfg), str(log))
        if not raw.is_file() or not raw.stat().st_size:
            raise RuntimeError(f"Multiwfn did not export MO {label} ({selector})")
        raw.replace(target)
    finally:
        os.chdir(prev)
    return label, str(target)


def _signed_mo_nto_overlaps(comp_pairs: dict[int, list[dict]], mo_cubes: dict[str, dict], orb_labels: list[str], candidate_cluster_order):
    """Return {(state_J, pair_idx, orb_label, role): signed_overlap} via compare()."""
    out = {}
    for j, pairs in comp_pairs.items():
        for k, pair in enumerate(pairs):
            for role in ("hole", "particle"):
                nto_cube = pair[role]
                for orb in orb_labels:
                    if orb in mo_cubes:
                        cmp_res = compare(mo_cubes[orb], nto_cube, candidate_cluster_order)
                        out[(j, k, orb, role)] = 0.5 * (
                            float(cmp_res["signed_overlap_reference_grid"])
                            + float(cmp_res["signed_overlap_candidate_grid"])
                        )
    return out


def project_nto_onto_mo_roots(
    comp_pairs: dict[int, list[dict]],
    ref_dir: Path,
    ref_df,
    mo_work_dir: Path,
    *,
    grid_quality: int = 2,
    workers: int = 4,
    candidate_cluster_order: list[int] | None = None,
    runner=None,
) -> dict[int, list[dict]]:
    """Project complex NTOs onto active reference MOs and score all ORCA TD-DFT/TDA roots."""
    from concurrent.futures import ProcessPoolExecutor
    from cats.orca.tddft.ct import extract_state_transition_vectors

    orca_out = ref_dir / "orca.out"
    molden = _ensure_molden(ref_dir, mo_work_dir)
    state_vectors = extract_state_transition_vectors(orca_out)
    mo_info = _parse_molden_mo_info(molden)
    sel_map = {orb: meta["selector"] for orb, meta in mo_info.items()}

    # Parse (i -> a, c_ia) per root; TDA has only -> transitions.
    parsed_roots: dict[int, list[tuple[str, str, float]]] = {}
    needed_orbs: set[str] = set()
    for state, vec in state_vectors.items():
        terms = []
        for term, coeff in vec.items():
            if "->" not in term:
                continue
            src, dst = term.split("->", 1)
            if src in sel_map and dst in sel_map:
                terms.append((src, dst, float(coeff)))
                needed_orbs.add(src)
                needed_orbs.add(dst)
        if terms:
            parsed_roots[int(state)] = terms

    orb_list = sorted(needed_orbs)
    tasks = [(str(molden), orb, sel_map[orb], str(mo_work_dir / f"orb_{orb}"), grid_quality, runner) for orb in orb_list]
    if int(workers) > 1 and runner is None and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(int(workers), len(tasks))) as ex:
            mo_paths = dict(ex.map(_export_one_mo_cube, tasks))
    else:
        mo_paths = dict(map(_export_one_mo_cube, tasks))
    mo_cubes = {orb: read_amplitude(path) for orb, path in mo_paths.items()}
    s_map = _signed_mo_nto_overlaps(comp_pairs, mo_cubes, orb_list, candidate_cluster_order)

    occ_orbs = sorted({src for terms in parsed_roots.values() for src, _dst, _c in terms})
    virt_orbs = sorted({dst for terms in parsed_roots.values() for _src, dst, _c in terms})
    ref_meta = ref_df.set_index("state").to_dict("index")

    per_j: dict[int, dict] = {}
    for j, pairs in comp_pairs.items():
        h_ret = sum(float(p["weight"]) * sum(s_map.get((j, k, orb, "hole"), 0.0) ** 2 for orb in occ_orbs) for k, p in enumerate(pairs))
        p_ret = sum(float(p["weight"]) * sum(s_map.get((j, k, orb, "particle"), 0.0) ** 2 for orb in virt_orbs) for k, p in enumerate(pairs))
        scored = []
        for state_i, terms in parsed_roots.items():
            if state_i not in ref_meta:
                continue
            coh = hole_m = part_m = 0.0
            by_spin = {}
            for k, p in enumerate(pairs):
                wk = float(p["weight"])
                spin = str(p.get("spin") or "restricted")
                amp = sum(c * s_map.get((j, k, src, "hole"), 0.0) * s_map.get((j, k, dst, "particle"), 0.0) for src, dst, c in terms)
                term_coh = wk * (amp ** 2)
                coh += term_coh
                by_spin[spin] = by_spin.get(spin, 0.0) + term_coh
                hole_m += wk * sum((c ** 2) * (s_map.get((j, k, src, "hole"), 0.0) ** 2) for src, _d, c in terms)
                part_m += wk * sum((c ** 2) * (s_map.get((j, k, dst, "particle"), 0.0) ** 2) for _s, dst, c in terms)
            top_trans = [
                {
                    "from": src,
                    "to": dst,
                    "from_ene_ev": (mo_info.get(src) or {}).get("ene_ev"),
                    "to_ene_ev": (mo_info.get(dst) or {}).get("ene_ev"),
                    "weight": float(c ** 2),
                    "coeff": float(c),
                }
                for src, dst, c in sorted(terms, key=lambda t: -abs(t[2]))[:5]
            ]
            scored.append({
                "parent_state": state_i,
                "parent_nm": float(ref_meta[state_i]["nm"]),
                "parent_f": float(ref_meta[state_i]["f"]),
                "coherent_proj": float(coh),
                "coherent_by_spin": {k: float(v) for k, v in sorted(by_spin.items())},
                "hole_marginal": float(hole_m),
                "particle_marginal": float(part_m),
                "incoherent_paired": float(np.sqrt(hole_m * part_m)),
                "top_transitions": top_trans,
            })
        scored.sort(key=lambda x: -x["coherent_proj"])

        def _top_mos(role: str, pool: list[str], top_n: int = 8) -> list[dict]:
            rows = []
            for orb in pool:
                w = sum(float(p["weight"]) * (s_map.get((j, k, orb, role), 0.0) ** 2) for k, p in enumerate(pairs))
                if w <= 1.0e-4:
                    continue
                dom_k = max(range(len(pairs)), key=lambda k: float(pairs[k]["weight"]) * (s_map.get((j, k, orb, role), 0.0) ** 2))
                meta = mo_info.get(orb, {})
                rows.append({
                    "orb": orb,
                    "selector": meta.get("selector"),
                    "spin": meta.get("spin"),
                    "ene_ev": meta.get("ene_ev"),
                    "occup": meta.get("occup"),
                    "weight": float(w),
                    "signed_overlap": float(s_map.get((j, dom_k, orb, role), 0.0)),
                })
            rows.sort(key=lambda x: -x["weight"])
            return rows[:top_n]

        per_j[j] = {
            "hole_mo_retention": float(h_ret),
            "particle_mo_retention": float(p_ret),
            "top_hole_mos": _top_mos("hole", occ_orbs),
            "top_particle_mos": _top_mos("particle", virt_orbs),
            "roots": scored,
        }
    return per_j


def _select_frontier_orbs(mo_info: dict[str, dict], n_occ: int = 8, n_virt: int = 8) -> list[str]:
    selected = [
        orb for orb, m in mo_info.items()
        if -int(n_occ) < int(m["homo_offset"]) <= int(n_virt)
    ]
    return sorted(selected, key=lambda o: (mo_info[o]["ene_ev"] if mo_info[o]["ene_ev"] is not None else 0.0, o))


def map_mo_overlaps(
    ref_dir: str | Path,
    cand_dir: str | Path,
    work_dir: str | Path,
    *,
    ref_orbs: list[str] | None = None,
    cand_orbs: list[str] | None = None,
    extra_cand_orbs: list[str] | None = None,
    n_occ: int = 8,
    n_virt: int = 8,
    grid_quality: int = 2,
    workers: int = 4,
    candidate_cluster_order: list[int] | None = None,
    runner=None,
) -> dict:
    """Compute MO-to-MO overlap matrix M_pq = <phi_p^ref | phi_q^cand> with Kabsch alignment."""
    from concurrent.futures import ProcessPoolExecutor

    ref_dir, cand_dir, work_dir = Path(ref_dir).resolve(), Path(cand_dir).resolve(), Path(work_dir).resolve()
    ref_molden = _ensure_molden(ref_dir, work_dir / "ref_mos")
    cand_molden = _ensure_molden(cand_dir, work_dir / "cand_mos")
    ref_info = _parse_molden_mo_info(ref_molden)
    cand_info = _parse_molden_mo_info(cand_molden)

    if cand_orbs is not None:
        c_orbs = list(cand_orbs)
    else:
        c_set = set(_select_frontier_orbs(cand_info, n_occ=n_occ, n_virt=n_virt)) | {
            o for o in (extra_cand_orbs or []) if o in cand_info
        }
        c_orbs = sorted(c_set, key=lambda o: (cand_info[o]["ene_ev"] if cand_info[o]["ene_ev"] is not None else 0.0, o))
    if ref_orbs is not None:
        r_orbs = list(ref_orbs)
    elif c_orbs:
        min_off = min(int(cand_info[o]["homo_offset"]) for o in c_orbs)
        max_off = max(int(cand_info[o]["homo_offset"]) for o in c_orbs)
        r_orbs = _select_frontier_orbs(ref_info, n_occ=max(n_occ, 1 - min_off), n_virt=max(n_virt, max_off + 1))
    else:
        r_orbs = _select_frontier_orbs(ref_info, n_occ=n_occ, n_virt=n_virt)

    def _export_pool(molden: Path, info: dict[str, dict], orbs: list[str], tag: str) -> dict[str, Path]:
        tasks = [(str(molden), o, info[o]["selector"], str(work_dir / tag / f"orb_{o}"), grid_quality, runner) for o in orbs if o in info]
        if int(workers) > 1 and runner is None and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=min(int(workers), len(tasks))) as ex:
                return {k: Path(v) for k, v in ex.map(_export_one_mo_cube, tasks)}
        return {k: Path(v) for k, v in map(_export_one_mo_cube, tasks)}

    ref_paths = _export_pool(ref_molden, ref_info, r_orbs, "ref_mos")
    cand_paths = _export_pool(cand_molden, cand_info, c_orbs, "cand_mos")
    ref_cubes = {o: read_amplitude(p) for o, p in ref_paths.items()}
    cand_cubes = {o: read_amplitude(p) for o, p in cand_paths.items()}

    signed = np.zeros((len(r_orbs), len(c_orbs)), dtype=float)
    rmsd = None
    for p_idx, po in enumerate(r_orbs):
        for q_idx, qo in enumerate(c_orbs):
            res = compare(ref_cubes[po], cand_cubes[qo], candidate_cluster_order)
            if rmsd is None:
                rmsd = float(res["au_rmsd_A"])
            signed[p_idx, q_idx] = 0.5 * (float(res["signed_overlap_reference_grid"]) + float(res["signed_overlap_candidate_grid"]))
    sq = signed ** 2

    top_matches = {}
    for q_idx, qo in enumerate(c_orbs):
        order = np.argsort(-sq[:, q_idx])[:3]
        top_matches[qo] = [
            {"ref_orb": r_orbs[i], "ene_ev": ref_info[r_orbs[i]]["ene_ev"], "weight": float(sq[i, q_idx]), "signed_overlap": float(signed[i, q_idx])}
            for i in order if sq[i, q_idx] > 1.0e-4
        ]

    return {
        "ref_dir": str(ref_dir),
        "cand_dir": str(cand_dir),
        "cluster_rmsd_A": rmsd,
        "ref_mos": [ref_info[o] for o in r_orbs],
        "cand_mos": [cand_info[o] for o in c_orbs],
        "ref_cube_paths": {o: str(p) for o, p in ref_paths.items()},
        "cand_cube_paths": {o: str(p) for o, p in cand_paths.items()},
        "signed_matrix": signed.tolist(),
        "sq_matrix": sq.tolist(),
        "ref_retention": sq.sum(axis=1).tolist(),
        "cand_retention": sq.sum(axis=0).tolist(),
        "top_matches": top_matches,
    }


def chain_nto_mo_to_pristine(top_mos: list[dict], mo_mapping: dict, *, top_n: int = 8) -> list[dict]:
    """Propagate Complex-NTO -> Frozen-MO weights into Pristine-MO weights via |M_pq|^2."""
    cand_idx = {m["orb"]: i for i, m in enumerate(mo_mapping["cand_mos"])}
    sq = np.asarray(mo_mapping["sq_matrix"], dtype=float)
    out = []
    for p_idx, rm in enumerate(mo_mapping["ref_mos"]):
        w = 0.0
        best_froz, best_contrib = None, 0.0
        for tm in top_mos:
            q_idx = cand_idx.get(tm["orb"])
            if q_idx is None:
                continue
            contrib = float(tm["weight"]) * float(sq[p_idx, q_idx])
            w += contrib
            if contrib > best_contrib:
                best_contrib, best_froz = contrib, tm["orb"]
        if w > 1.0e-4:
            out.append({
                "orb": rm["orb"],
                "selector": rm.get("selector"),
                "spin": rm.get("spin"),
                "ene_ev": rm.get("ene_ev"),
                "weight": float(w),
                "via_frozen": best_froz,
            })
    out.sort(key=lambda x: -x["weight"])
    return out[:top_n]


def compute_nto_parentage(
    complex_dir: Path | str,
    reference_dirs: dict[str, Path | str],
    *,
    output_dir: Path | str = "nto_parentage",
    complex_states: list[int] | None = None,
    reference_states: dict[str, list[int]] | None = None,
    wavelength_window_nm: tuple[float, float] = (460.0, 570.0),
    energy_buffer_ev: float = 0.25,
    min_f: float = 5.0e-4,
    max_pairs: int = 3,
    target_coverage: float = 0.80,
    min_pair_weight: float | None = None,
    grid_quality: int = 2,
    workers: int = 4,
    include_mo_roots: bool = True,
    include_mo_overlap: bool = False,
    keep_cubes: bool = False,
    candidate_cluster_order: list[int] | None = None,
    runner=None,
) -> dict:
    """Link complex excited states to frozen/pristine cluster NTOs via 3D subspace projection."""
    import csv
    from concurrent.futures import ProcessPoolExecutor
    from cats.orca.tddft.ct import _parse_orca_tddft_absorption_df

    HC_EV_NM = 1239.841984
    cdir, outdir = Path(complex_dir).resolve(), Path(output_dir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    cdf = _parse_orca_tddft_absorption_df(cdir / "orca.out")
    if complex_states:
        wanted = {int(s) for s in complex_states}
        csel = cdf[cdf["state"].isin(wanted)]
    else:
        lo, hi = map(float, wavelength_window_nm)
        csel = cdf[(cdf["nm"] >= lo) & (cdf["nm"] <= hi) & (cdf["f"] >= float(min_f))]
    c_list = [int(s) for s in csel["state"]]
    if not c_list:
        raise ValueError("No complex states selected in target window")

    ifct_map = {}
    ifct_path = cdir / "IFCTmajor.txt"
    if ifct_path.is_file():
        from cats.multiwfn.tools import parse_ifct
        for _, row in parse_ifct(ifct_path, wide=True).iterrows():
            ct12 = float(row.get("1->2", 0.0) or 0.0)
            ct21 = float(row.get("1<-2", 0.0) or 0.0)
            r2 = float(row.get("Redis(2)", 0.0) or 0.0)
            ifct_map[int(row["state"])] = {"ct_1to2_pct": ct12, "ct_2to1_pct": ct21, "redis2_pct": r2, "f_metal_particle": max(0.0, 1.0 - (ct12 + r2) / 100.0)}

    c_ev = [HC_EV_NM / float(nm) for nm in csel["nm"]]
    emin, emax = min(c_ev) - float(energy_buffer_ev), max(c_ev) + float(energy_buffer_ev)
    specs = [("complex", cdir, csel, c_list)]
    ref_dfs = {}
    for label, rdir in reference_dirs.items():
        rpath = Path(rdir).resolve()
        rdf = _parse_orca_tddft_absorption_df(rpath / "orca.out")
        ref_dfs[label] = rdf
        explicit = (reference_states or {}).get(label)
        if explicit:
            rsel = rdf[rdf["state"].isin({int(s) for s in explicit})]
        else:
            ev = HC_EV_NM / rdf["nm"]
            rsel = rdf[(ev >= emin) & (ev <= emax) & (rdf["f"] >= float(min_f))]
        specs.append((label, rpath, rsel, [int(s) for s in rsel["state"]]))

    exported = {}
    for label, sdir, _, slist in specs:
        wdir = outdir / "cubes" / label
        molden = _ensure_molden(sdir, wdir)
        orca_out = sdir / "orca.out"
        tasks = [(str(molden), str(orca_out), s, str(wdir / f"state_{s:03d}"), max_pairs, target_coverage, grid_quality, runner, min_pair_weight) for s in slist]
        if int(workers) > 1 and runner is None and len(tasks) > 1:
            with ProcessPoolExecutor(max_workers=min(int(workers), len(tasks))) as ex:
                exported[label] = dict(ex.map(_export_one_state_nto, tasks))
        else:
            exported[label] = dict(map(_export_one_state_nto, tasks))

    comp_pairs = {s: _load_exported_pairs(outdir / "cubes" / "complex" / f"state_{s:03d}", exported["complex"][s]) for s in c_list}
    c_meta = cdf.set_index("state").to_dict("index")
    results = {}
    csv_rows = []
    mo_csv_rows = []
    for label, rdir, rsel, r_list in specs[1:]:
        r_meta = ref_dfs[label].set_index("state").to_dict("index")
        ref_pairs = {s: _load_exported_pairs(outdir / "cubes" / label / f"state_{s:03d}", exported[label][s]) for s in r_list}
        mo_res = (
            project_nto_onto_mo_roots(
                comp_pairs,
                rdir,
                ref_dfs[label],
                outdir / "cubes" / f"{label}_mos",
                grid_quality=grid_quality,
                workers=workers,
                candidate_cluster_order=candidate_cluster_order,
                runner=runner,
            )
            if include_mo_roots
            else {}
        )
        links = []
        for j in c_list:
            j_info = c_meta[j]
            f_mp = (ifct_map.get(j) or {}).get("f_metal_particle")
            per_parent = []
            for i in r_list:
                proj = nto_subspace_projection(ref_pairs[i], comp_pairs[j], candidate_cluster_order)
                p_renorm = float(proj["particle_proj"] / f_mp) if (f_mp is not None and f_mp > 0.05) else None
                row = {
                    "reference": label, "complex_state": j, "complex_nm": float(j_info["nm"]), "complex_f": float(j_info["f"]),
                    "parent_state": i, "parent_nm": float(r_meta[i]["nm"]), "parent_f": float(r_meta[i]["f"]),
                    **{k: proj[k] for k in ("hole_proj", "hole_proj_norm", "particle_proj", "particle_proj_norm", "paired_proj", "paired_proj_norm", "cluster_rmsd_A")},
                    "particle_proj_metal_renorm": p_renorm,
                    "hole_by_spin": proj["hole_by_spin"], "particle_by_spin": proj["particle_by_spin"],
                    **(ifct_map.get(j) or {}),
                }
                per_parent.append(row)
                csv_rows.append(row)
            top_h = max(per_parent, key=lambda x: x["hole_proj"], default=None)
            top_p = max(per_parent, key=lambda x: x["paired_proj"], default=None)

            mo_block = mo_res.get(j) or {}
            mo_roots = mo_block.get("roots") or []
            mo_by_i = {m["parent_state"]: m for m in mo_roots}
            for m in mo_roots:
                mo_csv_rows.append({
                    "reference": label, "complex_state": j, "complex_nm": float(j_info["nm"]), "complex_f": float(j_info["f"]),
                    **m,
                    "hole_mo_retention": mo_block.get("hole_mo_retention"),
                    "particle_mo_retention": mo_block.get("particle_mo_retention"),
                })
            win_pairs = [(r, mo_by_i[r["parent_state"]]) for r in per_parent if r["parent_state"] in mo_by_i]
            top_mo_win = max(win_pairs, key=lambda x: x[1]["coherent_proj"], default=(None, None))[1]
            top_mo_all = mo_roots[0] if mo_roots else None
            def _corr(xs, ys):
                if len(xs) < 2 or np.std(xs) < 1e-12 or np.std(ys) < 1e-12:
                    return None
                return float(np.corrcoef(xs, ys)[0, 1])

            links.append({
                "complex_state": j, "complex_nm": float(j_info["nm"]), "complex_f": float(j_info["f"]),
                **(ifct_map.get(j) or {}),
                "hole_completeness": float(sum(r["hole_proj"] for r in per_parent)),
                "particle_completeness": float(sum(r["particle_proj"] for r in per_parent)),
                "top_hole_parent": top_h["parent_state"] if top_h else None,
                "top_hole_proj": top_h["hole_proj"] if top_h else None,
                "top_paired_parent": top_p["parent_state"] if top_p else None,
                "top_paired_proj": top_p["paired_proj"] if top_p else None,
                "parents": sorted(per_parent, key=lambda x: -x["hole_proj"]),
                "mo_hole_retention": mo_block.get("hole_mo_retention"),
                "mo_particle_retention": mo_block.get("particle_mo_retention"),
                "top_hole_mos": mo_block.get("top_hole_mos", []),
                "top_particle_mos": mo_block.get("top_particle_mos", []),
                "top_mo_root_global": top_mo_all["parent_state"] if top_mo_all else None,
                "top_mo_coherent_global": top_mo_all["coherent_proj"] if top_mo_all else None,
                "top_mo_root_window": top_mo_win["parent_state"] if top_mo_win else None,
                "top_mo_coherent_window": top_mo_win["coherent_proj"] if top_mo_win else None,
                "mo_roots_top10": mo_roots[:10],
                "method_comparison": {
                    "top1_match_paired_vs_coherent_window": (top_p["parent_state"] == top_mo_win["parent_state"]) if (top_p and top_mo_win) else None,
                    "top1_match_paired_vs_coherent_global": (top_p["parent_state"] == top_mo_all["parent_state"]) if (top_p and top_mo_all) else None,
                    "pearson_paired_vs_coherent": _corr([a["paired_proj"] for a, _ in win_pairs], [b["coherent_proj"] for _, b in win_pairs]),
                    "pearson_hole_vs_marginal": _corr([a["hole_proj"] for a, _ in win_pairs], [b["hole_marginal"] for _, b in win_pairs]),
                    "pearson_particle_vs_marginal": _corr([a["particle_proj"] for a, _ in win_pairs], [b["particle_marginal"] for _, b in win_pairs]),
                } if mo_roots else None,
            })
        results[label] = links

    mo_overlap = None
    if include_mo_overlap and "pristine_cluster" in reference_dirs and "frozen_cluster" in reference_dirs:
        extra_orbs = sorted({
            m["orb"]
            for link in results.get("frozen_cluster", [])
            for m in (link.get("top_hole_mos") or []) + (link.get("top_particle_mos") or [])
        })
        mo_overlap = map_mo_overlaps(
            reference_dirs["pristine_cluster"],
            reference_dirs["frozen_cluster"],
            outdir / "cubes" / "mo_overlap",
            extra_cand_orbs=extra_orbs,
            grid_quality=grid_quality,
            workers=workers,
            candidate_cluster_order=candidate_cluster_order,
            runner=runner,
        )
        for link in results.get("frozen_cluster", []):
            if link.get("top_hole_mos"):
                link["pristine_chained_hole_mos"] = chain_nto_mo_to_pristine(link["top_hole_mos"], mo_overlap)
            if link.get("top_particle_mos"):
                link["pristine_chained_particle_mos"] = chain_nto_mo_to_pristine(link["top_particle_mos"], mo_overlap)

    if not keep_cubes and (outdir / "cubes").exists():
        import shutil
        shutil.rmtree(outdir / "cubes", ignore_errors=True)

    summary = {"complex_dir": str(cdir), "complex_states": c_list, "references": results}
    if mo_overlap is not None:
        summary["mo_overlap"] = {k: v for k, v in mo_overlap.items() if keep_cubes or k not in ("ref_cube_paths", "cand_cube_paths")}
    (outdir / "nto_parentage.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    if csv_rows:
        keys = ["reference", "complex_state", "complex_nm", "complex_f", "parent_state", "parent_nm", "parent_f", "hole_proj", "hole_proj_norm", "particle_proj", "particle_proj_norm", "particle_proj_metal_renorm", "paired_proj", "cluster_rmsd_A", "ct_1to2_pct", "ct_2to1_pct", "f_metal_particle"]
        with open(outdir / "nto_parentage_matrix.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(csv_rows)
    if mo_csv_rows:
        mkeys = ["reference", "complex_state", "complex_nm", "complex_f", "parent_state", "parent_nm", "parent_f", "coherent_proj", "hole_marginal", "particle_marginal", "incoherent_paired", "hole_mo_retention", "particle_mo_retention"]
        with open(outdir / "nto_parentage_mo_roots.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=mkeys, extrasaction="ignore")
            w.writeheader()
            w.writerows(mo_csv_rows)
    return summary


def map_cluster_roots_to_complex(
    cluster_dir: Path | str,
    complex_dir: Path | str,
    *,
    output_dir: Path | str = "cluster_to_complex",
    cluster_states: list[int] | None = None,
    cluster_wavelength_window_nm: tuple[float, float] = (330.0, 400.0),
    min_cluster_f: float = 0.20,
    top_k_cluster: int = 5,
    min_complex_ct_pct: float = 5.0,
    max_pairs: int = 3,
    target_coverage: float = 0.80,
    min_pair_weight: float | None = 0.01,
    grid_quality: int = 2,
    workers: int = 4,
    keep_cubes: bool = False,
    candidate_cluster_order: list[int] | None = None,
    runner=None,
) -> dict:
    """Reverse map: project bright cluster NTOs onto complex MOs/roots and filter by adsorbate CT."""
    import csv
    from concurrent.futures import ProcessPoolExecutor
    from cats.orca.tddft.ct import _parse_orca_tddft_absorption_df

    rdir, cdir, outdir = Path(cluster_dir).resolve(), Path(complex_dir).resolve(), Path(output_dir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    rdf = _parse_orca_tddft_absorption_df(rdir / "orca.out")
    cdf = _parse_orca_tddft_absorption_df(cdir / "orca.out")

    if cluster_states:
        rsel = rdf[rdf["state"].isin({int(s) for s in cluster_states})]
    else:
        lo, hi = map(float, cluster_wavelength_window_nm)
        rsel = rdf[(rdf["nm"] >= lo) & (rdf["nm"] <= hi) & (rdf["f"] >= float(min_cluster_f))].sort_values("f", ascending=False).head(int(top_k_cluster))
    r_list = [int(s) for s in rsel["state"]]
    if not r_list:
        raise ValueError("No cluster states selected in target window")

    ifct_map = {}
    ifct_path = cdir / "IFCTmajor.txt"
    if ifct_path.is_file():
        from cats.multiwfn.tools import parse_ifct
        for _, row in parse_ifct(ifct_path, wide=True).iterrows():
            st = int(row["state"])
            ct12 = float(row.get("1->2", 0.0) or 0.0)
            ct21 = float(row.get("1<-2", 0.0) or 0.0)
            r2 = float(row.get("Redis(2)", 0.0) or 0.0)
            ifct_map[st] = {
                "ct_1to2_pct": ct12,
                "ct_2to1_pct": ct21,
                "ct_total_pct": ct12 + ct21,
                "f_metal_particle": max(0.0, 1.0 - (ct12 + r2) / 100.0),
            }

    molden = _ensure_molden(rdir, outdir / "cubes" / "cluster")
    tasks = [(str(molden), str(rdir / "orca.out"), s, str(outdir / "cubes" / "cluster" / f"state_{s:03d}"), max_pairs, target_coverage, grid_quality, runner, min_pair_weight) for s in r_list]
    if int(workers) > 1 and runner is None and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(int(workers), len(tasks))) as ex:
            exported = dict(ex.map(_export_one_state_nto, tasks))
    else:
        exported = dict(map(_export_one_state_nto, tasks))
    cluster_pairs = {s: _load_exported_pairs(outdir / "cubes" / "cluster" / f"state_{s:03d}", exported[s]) for s in r_list}

    mo_res = project_nto_onto_mo_roots(
        cluster_pairs,
        cdir,
        cdf,
        outdir / "cubes" / "complex_mos",
        grid_quality=grid_quality,
        workers=workers,
        candidate_cluster_order=candidate_cluster_order,
        runner=runner,
    )

    r_meta = rdf.set_index("state").to_dict("index")
    entries, csv_rows = [], []
    for s in r_list:
        block = mo_res.get(s) or {}
        roots = []
        for m in block.get("roots") or []:
            c_state = int(m["parent_state"])
            ct = ifct_map.get(c_state) or {}
            ct_tot = float(ct.get("ct_total_pct") or 0.0)
            f_ads = 100.0 * (1.0 - float(ct.get("f_metal_particle", 1.0))) if ct else 0.0
            row = {
                "cluster_state": s,
                "cluster_nm": float(r_meta[s]["nm"]),
                "cluster_f": float(r_meta[s]["f"]),
                "complex_state": c_state,
                "complex_nm": float(m["parent_nm"]),
                "complex_f": float(m["parent_f"]),
                "coherent_proj": float(m["coherent_proj"]),
                "hole_marginal": float(m["hole_marginal"]),
                "particle_marginal": float(m["particle_marginal"]),
                "ct_1to2_pct": ct.get("ct_1to2_pct"),
                "ct_2to1_pct": ct.get("ct_2to1_pct"),
                "ct_total_pct": ct_tot,
                "f_adsorbate_pct": f_ads,
                "top_transitions": m.get("top_transitions", []),
            }
            roots.append(row)
            csv_rows.append(row)
        coupled = [r for r in roots if max(r["ct_total_pct"], r["f_adsorbate_pct"]) >= float(min_complex_ct_pct)]
        entries.append({
            "cluster_state": s,
            "cluster_nm": float(r_meta[s]["nm"]),
            "cluster_f": float(r_meta[s]["f"]),
            "hole_mo_retention": block.get("hole_mo_retention"),
            "particle_mo_retention": block.get("particle_mo_retention"),
            "all_complex_roots_top10": roots[:10],
            "adsorbate_coupled_roots_top10": coupled[:10],
        })

    if not keep_cubes and (outdir / "cubes").exists():
        import shutil
        shutil.rmtree(outdir / "cubes", ignore_errors=True)

    summary = {"cluster_dir": str(rdir), "complex_dir": str(cdir), "cluster_states": r_list, "min_complex_ct_pct": float(min_complex_ct_pct), "results": entries}
    (outdir / "cluster_to_complex_roots.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    if csv_rows:
        keys = ["cluster_state", "cluster_nm", "cluster_f", "complex_state", "complex_nm", "complex_f", "coherent_proj", "hole_marginal", "particle_marginal", "ct_1to2_pct", "ct_2to1_pct", "ct_total_pct", "f_adsorbate_pct"]
        with open(outdir / "cluster_to_complex_roots.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(csv_rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    base = args.manifest.resolve().parent
    entries = [manifest["reference"], *manifest["candidates"]]
    if any(entry.get("field_kind") != "orbital_amplitude" for entry in entries):
        parser.error("Each input must explicitly identify field_kind=orbital_amplitude; densities are not suitable")
    paths = [(base / entry["cube"]).resolve() for entry in entries]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        parser.error("Missing orbital amplitude inputs; no result written: " + ", ".join(missing))
    reference = read_amplitude(paths[0])
    results = [
        {
            "candidate": entry,
            **compare(
                reference,
                read_amplitude(path),
                manifest.get("candidate_cluster_order_0based", manifest.get("candidate_au_order_0based")),
            ),
        }
        for entry, path in zip(entries[1:], paths[1:])
    ]
    output = {
        "input_manifest": manifest,
        "input_checksums_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
