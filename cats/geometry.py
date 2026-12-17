"""Lightweight geometry analysis workflow composing ``carmm.analyse`` primitives."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

from ase import Atoms
from ase.data import covalent_radii
import ase.db
from ase.io import read
from ase.neighborlist import natural_cutoffs
from carmm.analyse.bonds import get_indices_of_elements
from carmm.analyse.molecules import calculate_molecules
from carmm.analyse.neighbours import neighbours, surface_coordination

NON_METAL_ATOMIC_NUMBERS = {
    1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18,
    32, 33, 34, 35, 36, 51, 52, 53, 54, 84, 85, 86, 117, 118,
}


def _site_label(bound_count: int) -> str:
    return {1: "atop", 2: "bridge", 3: "hollow"}.get(bound_count, f"mu{bound_count}")


def _extract_energy(atoms: Atoms, row_data: dict | None, row_energy: float | None, key: str) -> float | None:
    if row_data and row_data.get(key) is not None:
        return float(row_data[key])
    if atoms.info.get(key) is not None:
        return float(atoms.info[key])
    if row_energy is not None:
        return float(row_energy)
    if atoms.calc is not None:
        try:
            return float(atoms.get_potential_energy())
        except Exception:
            return None
    return None


def analyze_adsorbate_geometry(
    atoms: Atoms,
    *,
    support_symbols: Sequence[str] | None = None,
    support_mult: float = 1.0,
    bond_mult: float = 1.0,
    contact_mult: float = 1.25,
) -> dict:
    """Analyze support CN, adsorbate fragments, and binding sites via ``carmm.analyse``."""
    if len(atoms) == 0:
        raise ValueError("Empty Atoms object.")

    symbols = list(atoms.get_chemical_symbols())
    if support_symbols is not None:
        support_idx = sorted({
            idx for sym in support_symbols for idx in get_indices_of_elements(symbols, sym)
        })
    else:
        support_idx = [
            i for i, z in enumerate(atoms.numbers) if int(z) > 0 and int(z) not in NON_METAL_ATOMIC_NUMBERS
        ]
    support_set = set(support_idx)
    ads_idx = [i for i in range(len(atoms)) if i not in support_set]

    support_cn: dict[int, int] = {}
    support_symbol_neighbors: dict[int, dict[str, int]] = {}
    if support_idx:
        sup_atoms = atoms[support_idx].copy()
        # ponytail: collapse arbitrary slab layer tags to 0 so carmm's 0-indexed summary loop never KeyErrors.
        sup_atoms.set_tags(0)
        sup_cut = None if support_mult == 1.0 else natural_cutoffs(sup_atoms, mult=support_mult)
        raw_cn, _ = surface_coordination(sup_atoms, cutoff=sup_cut, verbose=False)
        for local_i, orig_i in enumerate(support_idx):
            neigh = {k[:-10]: int(v) for k, v in raw_cn[local_i].items() if k.endswith("_neighbors")}
            support_symbol_neighbors[orig_i] = neigh
            support_cn[orig_i] = sum(neigh.values())

    if not ads_idx:
        return {
            "support_indices": support_idx,
            "adsorbate_indices": [],
            "support_cn": support_cn,
            "support_symbol_neighbors": support_symbol_neighbors,
            "fragments": [],
            "contacts": [],
            "binding_motif": "bare",
        }

    ads_atoms = atoms[ads_idx]
    frag_groups = calculate_molecules(ads_atoms, mult=bond_mult)
    fragments = []
    for local_group in frag_groups:
        orig_group = sorted(ads_idx[k] for k in local_group)
        fragments.append({
            "formula": atoms[orig_group].get_chemical_formula(mode="hill"),
            "indices": orig_group,
        })
    fragments.sort(key=lambda entry: (entry["formula"], entry["indices"][0]))

    if not support_idx:
        return {
            "support_indices": [],
            "adsorbate_indices": ads_idx,
            "support_cn": {},
            "support_symbol_neighbors": {},
            "fragments": fragments,
            "contacts": [],
            "binding_motif": "gas",
        }

    mic = bool(atoms.pbc.any())
    # ponytail: filter ASE NeighborList's default skin=0.3 margin against exact covalent_radii cutoffs.
    all_nb, _ = neighbours(atoms, ads_idx, shell=1, cutoff=natural_cutoffs(atoms, mult=contact_mult))
    candidate_sup = [j for j in all_nb if j in support_set]

    contacts = []
    contacts_by_ads: dict[int, list[int]] = defaultdict(list)
    for i in ads_idx:
        r_i = float(covalent_radii[atoms.numbers[i]])
        bound = []
        for j in candidate_sup:
            r_j = float(covalent_radii[atoms.numbers[j]])
            d_ij = float(atoms.get_distance(i, j, mic=mic))
            if d_ij <= contact_mult * (r_i + r_j):
                bound.append((j, d_ij))
        bound.sort(key=lambda item: (item[1], item[0]))
        if bound:
            contacts_by_ads[i] = [j for j, _ in bound]
            contacts.append({
                "adsorbate_index": i,
                "adsorbate_symbol": symbols[i],
                "support": [
                    {
                        "index": j,
                        "symbol": symbols[j],
                        "cn": support_cn[j],
                        "distance_A": round(d_ij, 4),
                    }
                    for j, d_ij in bound
                ],
            })

    motif_parts = []
    for frag in fragments:
        tokens = []
        for i in frag["indices"]:
            bound = contacts_by_ads.get(i)
            if not bound:
                continue
            ordered_targets = sorted(bound, key=lambda j: (symbols[j], support_cn[j]))
            targets = ",".join(f"{symbols[j]}({support_cn[j]})" for j in ordered_targets)
            tokens.append(f"{symbols[i]}@{_site_label(len(bound))}-{targets}")
        motif_parts.append(f"{frag['formula']}:{','.join(tokens) if tokens else 'unbound'}")

    return {
        "support_indices": support_idx,
        "adsorbate_indices": ads_idx,
        "support_cn": support_cn,
        "support_symbol_neighbors": support_symbol_neighbors,
        "fragments": fragments,
        "contacts": contacts,
        "binding_motif": "; ".join(motif_parts),
    }


def _iter_frames(
    source: str | Path | Iterable[Atoms],
    *,
    energy_key: str,
    int_key: str,
    limit: int | None,
):
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() == ".db":
            db = ase.db.connect(str(path))
            for idx, row in enumerate(db.select()):
                if limit is not None and idx >= limit:
                    break
                data = row.data or {}
                atoms = row.toatoms()
                yield (
                    row.id,
                    atoms,
                    _extract_energy(atoms, data, getattr(row, "energy", None), energy_key),
                    data.get(int_key),
                )
            return
        frames = read(str(path), index=":")
        if isinstance(frames, Atoms):
            frames = [frames]
        for idx, atoms in enumerate(frames):
            if limit is not None and idx >= limit:
                break
            yield (
                idx,
                atoms,
                _extract_energy(atoms, None, None, energy_key),
                atoms.info.get(int_key),
            )
        return

    for idx, atoms in enumerate(source):
        if limit is not None and idx >= limit:
            break
        yield idx, atoms, _extract_energy(atoms, None, None, energy_key), atoms.info.get(int_key)


def summarize_structures(
    source: str | Path | Iterable[Atoms],
    *,
    support_symbols: Sequence[str] | None = None,
    support_mult: float = 1.0,
    bond_mult: float = 1.0,
    contact_mult: float = 1.25,
    energy_key: str = "energy_eV",
    int_key: str = "coadsorption_interaction_energy_eV",
    top_n: int | None = 10,
    limit: int | None = None,
) -> list[dict]:
    """Group and rank `.db`/`.traj`/`.xyz` structures by adsorbate binding motif."""
    grouped: dict[str, list[tuple[float | None, float | None, int | str, list[str]]]] = defaultdict(list)
    for frame_id, atoms, energy, e_int in _iter_frames(source, energy_key=energy_key, int_key=int_key, limit=limit):
        geom = analyze_adsorbate_geometry(
            atoms,
            support_symbols=support_symbols,
            support_mult=support_mult,
            bond_mult=bond_mult,
            contact_mult=contact_mult,
        )
        frags = [f["formula"] for f in geom["fragments"]]
        grouped[geom["binding_motif"]].append((energy, e_int, frame_id, frags))

    rows = []
    for motif, items in grouped.items():
        energies = [e for e, _, _, _ in items if e is not None]
        best = min(items, key=lambda item: (item[0] if item[0] is not None else math.inf))
        rows.append({
            "binding_motif": motif,
            "count": len(items),
            "fragments": best[3],
            "best_id": best[2],
            "min_energy_eV": min(energies) if energies else None,
            "max_energy_eV": max(energies) if energies else None,
            "best_interaction_energy_eV": float(best[1]) if best[1] is not None else None,
        })
    rows.sort(key=lambda r: (r["min_energy_eV"] if r["min_energy_eV"] is not None else math.inf, -r["count"]))
    return rows[:top_n] if top_n is not None else rows


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze adsorbate binding motifs on clusters/slabs.")
    parser.add_argument("source", help="ASE .db, .traj, or .xyz/.extxyz path")
    parser.add_argument("--support", nargs="+", default=None, help="Explicit support element symbols")
    parser.add_argument("--top", type=int, default=15, help="Top motifs to display")
    parser.add_argument("--limit", type=int, default=None, help="Max structures to read")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    summary = summarize_structures(args.source, support_symbols=args.support, top_n=args.top, limit=args.limit)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        for row in summary:
            emin = f"{row['min_energy_eV']:.4f}" if row["min_energy_eV"] is not None else "None"
            eint = f"{row['best_interaction_energy_eV']:.4f}" if row["best_interaction_energy_eV"] is not None else "None"
            print(f"n={row['count']:>4} | best={row['best_id']} | minE={emin} | Eint={eint} | {row['binding_motif']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
