"""Shared trajectory screening and pruning for MACE dataset curation and AL restarts."""

from __future__ import annotations

from math import isfinite
from pathlib import Path
import sys

import numpy as np
from ase import Atoms

DEFAULT_HIGH_FORCE_EV_A = 5.0
DEFAULT_HIGH_ENERGY_PER_ATOM_EV = 0.5
DEFAULT_SIMILARITY_THRESHOLD = 0.98
DEFAULT_MIN_PAIR_DISTANCE_RMSD_A = 0.08
DEFAULT_MIN_ENERGY_CHANGE_PER_ATOM_EV = 0.02
DEFAULT_MAX_INTERMEDIATE_FRAMES = 5
DEFAULT_MAX_FRAME_FMAX_EV_A = 50.0
DEFAULT_MAX_ABS_ENERGY_PER_ATOM_EV = 10000.0
DEFAULT_MAX_ENERGY_OUTLIER_PER_ATOM_EV = 100.0
DEFAULT_KERNEL_GAMMA = 1.0
DEFAULT_KERNEL_ALPHA = 1.0
DEFAULT_KERNEL_THRESHOLD = 1e-6

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from sklearn.preprocessing import normalize
    from similarity.rematch.get_rematch import get_cached_rematch_kernel
    from similarity.rematch.memory_rematch import (
        _build_shared_soap_descriptor,
        get_soap,
    )

    HAS_REMATCH = True
except Exception:
    HAS_REMATCH = False


def frame_energy_ev(atoms: Atoms) -> float | None:
    """Extract potential energy in eV from calculator or info tags."""
    if atoms.calc is not None:
        try:
            val = float(atoms.get_potential_energy())
            if isfinite(val):
                return val
        except Exception:
            pass
    for key in ("energy", "free_energy", "REF_energy", "ref_energy"):
        if key in atoms.info:
            try:
                val = float(atoms.info[key])
                if isfinite(val):
                    return val
            except (TypeError, ValueError):
                pass
    return None


def frame_forces_array(atoms: Atoms) -> np.ndarray | None:
    """Extract Cartesian forces (N, 3) in eV/A from calculator or arrays."""
    if atoms.calc is not None:
        try:
            f = np.asarray(atoms.get_forces(), dtype=float)
            if f.shape == (len(atoms), 3) and np.all(np.isfinite(f)):
                return f
        except Exception:
            pass
    for key in ("forces", "REF_forces", "ref_forces"):
        if key in atoms.arrays:
            try:
                f = np.asarray(atoms.arrays[key], dtype=float)
                if f.shape == (len(atoms), 3) and np.all(np.isfinite(f)):
                    return f
            except Exception:
                pass
    return None


def frame_fmax_ev_a(atoms: Atoms, forces: np.ndarray | None = None) -> float | None:
    """Calculate maximum atomic force magnitude in eV/A."""
    if forces is None:
        forces = frame_forces_array(atoms)
    if forces is None or len(forces) == 0:
        return None
    try:
        norms = np.linalg.norm(forces, axis=1)
        max_val = float(np.max(norms))
        return max_val if isfinite(max_val) else float("inf")
    except Exception:
        return None


def pair_distance_rmsd(a: Atoms, b: Atoms) -> float:
    """Compute all-atom pair distance root-mean-square deviation between two frames."""
    if len(a) != len(b) or a.get_chemical_symbols() != b.get_chemical_symbols():
        return float("inf")
    if len(a) < 2:
        return 0.0
    pbc_a = any(a.get_pbc())
    pbc_b = any(b.get_pbc())
    diff = a.get_all_distances(mic=pbc_a) - b.get_all_distances(mic=pbc_b)
    return float(np.sqrt(np.mean(diff * diff)))


def suggest_trajectory_threshold(
    soaps: dict[int, np.ndarray],
    sensible_indices: list[int],
    rematch_kernel,
    fallback_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> float:
    """Calculate trajectory-specific dynamic REMatch similarity threshold via elbow/percentile heuristic."""
    if len(sensible_indices) <= 2 or rematch_kernel is None:
        return fallback_threshold

    ref_idx = sensible_indices[-1]
    if ref_idx not in soaps:
        return fallback_threshold

    ref_soap = soaps[ref_idx]
    sims = [
        float(rematch_kernel.create([ref_soap, soaps[idx]])[0, 1])
        for idx in sensible_indices[:-1]
        if idx in soaps
    ]
    if not sims:
        return fallback_threshold

    values = np.sort(np.asarray(sims, dtype=float))[::-1]
    if len(values) == 1:
        return float(values[0])

    search_end = min(len(values) - 1, max(3, int(np.ceil(0.5 * len(values)))))
    diffs = values[:search_end] - values[1 : search_end + 1]
    best_idx = int(np.argmax(diffs))
    best_gap = float(diffs[best_idx])
    suggested = float(0.5 * (values[best_idx] + values[best_idx + 1]))
    if best_gap < 1e-3:
        suggested = float(np.percentile(values, 95))

    return float(min(1.0 - 1e-6, max(0.0, suggested)))


def screen_trajectory(
    trajectory: list[Atoms],
    *,
    high_force_ev_a: float = DEFAULT_HIGH_FORCE_EV_A,
    high_energy_per_atom_ev: float = DEFAULT_HIGH_ENERGY_PER_ATOM_EV,
    similarity_threshold: float | str | None = "dynamic",
    min_pair_distance_rmsd_a: float = DEFAULT_MIN_PAIR_DISTANCE_RMSD_A,
    min_energy_change_per_atom_ev: float = DEFAULT_MIN_ENERGY_CHANGE_PER_ATOM_EV,
    max_intermediate_frames: int = DEFAULT_MAX_INTERMEDIATE_FRAMES,
    max_frame_fmax_ev_a: float = DEFAULT_MAX_FRAME_FMAX_EV_A,
    max_abs_energy_per_atom_ev: float | None = DEFAULT_MAX_ABS_ENERGY_PER_ATOM_EV,
    max_energy_outlier_per_atom_ev: float = DEFAULT_MAX_ENERGY_OUTLIER_PER_ATOM_EV,
    reference_energy_per_atom: float | None = None,
    kernel_gamma: float = DEFAULT_KERNEL_GAMMA,
    kernel_alpha: float = DEFAULT_KERNEL_ALPHA,
    kernel_threshold: float = DEFAULT_KERNEL_THRESHOLD,
    shared_soap=None,
) -> tuple[list[int], list[str], dict]:
    """Select indices to keep from a trajectory based on force, similarity, and endpoints."""
    if not trajectory:
        return [], [], {
            "high_force": 0,
            "endpoints": 0,
            "intermediate": 0,
            "threshold_used": DEFAULT_SIMILARITY_THRESHOLD,
            "rejected_similarity": 0,
            "rejected_cap": 0,
            "rejected_energy": 0,
            "rejected_force": 0,
            "total_rejected": 0,
        }

    sensible_indices: list[int] = []
    rejected_reasons: list[str] = []
    energies_per_atom: dict[int, float | None] = {}
    rej_similarity = 0
    rej_cap = 0
    rej_energy = 0
    rej_force = 0

    ref_energy_per_atom = reference_energy_per_atom
    if ref_energy_per_atom is None:
        valid_e_per_atom = []
        for atoms in trajectory:
            e = frame_energy_ev(atoms)
            if e is not None and len(atoms) > 0 and isfinite(e):
                val = e / len(atoms)
                if max_abs_energy_per_atom_ev is None or abs(val) <= max_abs_energy_per_atom_ev:
                    valid_e_per_atom.append(val)
        ref_energy_per_atom = float(np.median(valid_e_per_atom)) if valid_e_per_atom else None

    for idx, atoms in enumerate(trajectory):
        fmax = frame_fmax_ev_a(atoms)
        if fmax is not None and (not isfinite(fmax) or fmax > max_frame_fmax_ev_a):
            rej_force += 1
            rejected_reasons.append(f"Frame {idx}: force diverged ({fmax:.1f} eV/A)")
            continue

        e = frame_energy_ev(atoms)
        if e is not None and len(atoms) > 0:
            if not isfinite(e):
                rej_energy += 1
                rejected_reasons.append(f"Frame {idx}: non-finite energy")
                continue
            e_pa = e / len(atoms)
            if max_abs_energy_per_atom_ev is not None and abs(e_pa) > max_abs_energy_per_atom_ev:
                rej_energy += 1
                rejected_reasons.append(f"Frame {idx}: extreme energy {e_pa:.1f} eV/atom")
                continue
            if (
                ref_energy_per_atom is not None
                and abs(e_pa - ref_energy_per_atom) > max_energy_outlier_per_atom_ev
            ):
                rej_energy += 1
                rejected_reasons.append(f"Frame {idx}: energy outlier")
                continue
            energies_per_atom[idx] = e_pa
        else:
            energies_per_atom[idx] = None

        sensible_indices.append(idx)

    if not sensible_indices:
        return [], rejected_reasons, {
            "high_force": 0,
            "endpoints": 0,
            "intermediate": 0,
            "threshold_used": DEFAULT_SIMILARITY_THRESHOLD,
            "rejected_similarity": 0,
            "rejected_cap": 0,
            "rejected_energy": rej_energy,
            "rejected_force": rej_force,
            "total_rejected": rej_energy + rej_force,
        }

    if len(sensible_indices) <= 2:
        return sensible_indices, rejected_reasons, {
            "high_force": 0,
            "endpoints": len(sensible_indices),
            "intermediate": 0,
            "threshold_used": DEFAULT_SIMILARITY_THRESHOLD,
            "rejected_similarity": 0,
            "rejected_cap": 0,
            "rejected_energy": rej_energy,
            "rejected_force": rej_force,
            "total_rejected": rej_energy + rej_force,
        }

    soaps: dict[int, np.ndarray] = {}
    rematch_kernel = None
    if HAS_REMATCH and len(sensible_indices) > 2:
        try:
            if shared_soap is None:
                shared_soap = _build_shared_soap_descriptor([trajectory[i] for i in sensible_indices])
            for idx in sensible_indices:
                raw_soap = get_soap(trajectory[idx], soap_descriptor=shared_soap)
                soaps[idx] = normalize(raw_soap)
            rematch_kernel = get_cached_rematch_kernel(
                gamma=kernel_gamma, alpha=kernel_alpha, threshold=kernel_threshold
            )
        except Exception:
            soaps = {}
            rematch_kernel = None

    if similarity_threshold is None or similarity_threshold == "dynamic":
        traj_threshold = suggest_trajectory_threshold(
            soaps, sensible_indices, rematch_kernel, fallback_threshold=DEFAULT_SIMILARITY_THRESHOLD
        )
    else:
        traj_threshold = float(similarity_threshold)

    valid_sensible_energies = [
        energies_per_atom[i] for i in sensible_indices if energies_per_atom.get(i) is not None
    ]
    energy_floor = min(valid_sensible_energies) if valid_sensible_energies else None

    endpoints_set = {sensible_indices[0], sensible_indices[-1]}
    unusual_set: set[int] = set()
    ordinary_list: list[int] = []
    kept_so_far = [sensible_indices[0]]

    prev_idx = sensible_indices[0]
    prev_energy_pa = energies_per_atom.get(prev_idx)

    for idx in sensible_indices[1:-1]:
        atoms = trajectory[idx]
        e_pa = energies_per_atom.get(idx)
        fmax = frame_fmax_ev_a(atoms)

        is_unusual = (fmax is not None and fmax >= high_force_ev_a) or (
            energy_floor is not None
            and e_pa is not None
            and (e_pa - energy_floor) >= high_energy_per_atom_ev
        )

        if is_unusual:
            unusual_set.add(idx)
            kept_so_far.append(idx)
            prev_idx = idx
            prev_energy_pa = e_pa
            continue

        is_duplicate = False
        if rematch_kernel is not None and idx in soaps:
            max_sim = max(
                (float(rematch_kernel.create([soaps[idx], soaps[k]])[0, 1]) for k in kept_so_far if k in soaps),
                default=0.0,
            )
            if max_sim >= traj_threshold:
                is_duplicate = True
        else:
            if pair_distance_rmsd(trajectory[prev_idx], atoms) < min_pair_distance_rmsd_a:
                is_duplicate = True

        if is_duplicate and prev_energy_pa is not None and e_pa is not None:
            if abs(e_pa - prev_energy_pa) >= min_energy_change_per_atom_ev:
                is_duplicate = False

        if not is_duplicate and len(ordinary_list) < max_intermediate_frames:
            ordinary_list.append(idx)
            kept_so_far.append(idx)
            prev_idx = idx
            prev_energy_pa = e_pa
        elif is_duplicate:
            rej_similarity += 1
            rejected_reasons.append(f"Frame {idx}: high similarity duplicate")
        else:
            rej_cap += 1
            rejected_reasons.append(f"Frame {idx}: max intermediate frames cap reached")

    kept_indices = sorted(endpoints_set | unusual_set | set(ordinary_list))
    stats = {
        "endpoints": len(endpoints_set),
        "high_force": len(unusual_set),
        "intermediate": len(ordinary_list),
        "threshold_used": traj_threshold,
        "rejected_similarity": rej_similarity,
        "rejected_cap": rej_cap,
        "rejected_energy": rej_energy,
        "rejected_force": rej_force,
        "total_rejected": rej_similarity + rej_cap + rej_energy + rej_force,
    }
    return kept_indices, rejected_reasons, stats


def prune_training_frames(
    trajectory: list[Atoms],
    *,
    min_frames: int = 3,
    **screen_kwargs,
) -> list[Atoms]:
    """Prune AL training frames via screen_trajectory while guaranteeing at least min_frames."""
    if not trajectory:
        return []
    kept_indices, _, _ = screen_trajectory(trajectory, **screen_kwargs)
    target = min(max(1, int(min_frames)), len(trajectory))
    if len(kept_indices) < target:
        kept_set = set(kept_indices)
        for idx in range(len(trajectory) - 1, -1, -1):
            if idx not in kept_set:
                kept_set.add(idx)
                if len(kept_set) >= target:
                    break
        kept_indices = sorted(kept_set)
    return [trajectory[idx] for idx in kept_indices]
