"""Constrained MACE bond-shortening scan + unconstrained MACE dimer TS search."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ase.constraints import FixBondLengths
from ase.io import read, write
from ase.mep.dimer import DimerControl, MinModeAtoms, MinModeTranslate
from ase.optimize import BFGS, FIRE
from ase.vibrations import Vibrations
from mace.calculators import MACECalculator


def detect_h_target_pair(atoms, target_atom: str) -> tuple[int, int]:
    """Return (H_of_HCOO, N_or_O_of_NO2) 0-based indices."""
    syms = list(atoms.symbols)
    c_idx = [i for i, s in enumerate(syms) if s == "C"]
    n_idx = [i for i, s in enumerate(syms) if s == "N"]
    h_idx = [i for i, s in enumerate(syms) if s == "H"]
    o_idx = [i for i, s in enumerate(syms) if s == "O"]
    if not (c_idx and n_idx and h_idx):
        raise ValueError("Structure must contain C, H, and N atoms for HCOO+NO2 pair detection.")
    h_i = min(h_idx, key=lambda h: min(atoms.get_distance(h, c) for c in c_idx))
    t = target_atom.strip().upper()
    if t == "N":
        x_i = min(n_idx, key=lambda n: atoms.get_distance(h_i, n))
    elif t == "O":
        o_no2 = [o for o in o_idx if min(atoms.get_distance(o, n) for n in n_idx) < 1.6]
        if not o_no2:
            raise ValueError("Could not identify NO2 O atoms.")
        x_i = min(o_no2, key=lambda o: atoms.get_distance(h_i, o))
    else:
        raise ValueError(f"Unsupported target_atom={target_atom!r}; choose 'N' or 'O'.")
    return int(h_i), int(x_i)


def build_distance_schedule(d0: float, min_dist: float, step: float, fine_step: float) -> list[float]:
    """Generate monotonically decreasing target distances from d0 to min_dist."""
    dists = []
    d = d0
    while d > min_dist + 1e-6:
        cur_step = fine_step if 1.1 <= d <= 1.85 else step
        d = max(min_dist, d - cur_step)
        dists.append(round(d, 4))
    return dists


def run_scan_and_dimer(args: argparse.Namespace) -> dict:
    atoms_in = read(args.input)
    calc = MACECalculator(
        model_paths=args.model,
        device=args.device,
        default_dtype=args.default_dtype,
        enable_cueq=bool(args.enable_cueq),
    )

    h_i, x_i = (
        (int(args.pair[0]), int(args.pair[1]))
        if args.pair
        else detect_h_target_pair(atoms_in, args.target)
    )

    # 1. Relax IS on MACE PES for consistent proxy barrier baseline.
    is_atoms = atoms_in.copy()
    is_atoms.calc = calc
    BFGS(is_atoms, logfile="is_opt.log").run(fmax=args.dimer_fmax, steps=args.max_steps)
    e_is = float(is_atoms.get_potential_energy())
    write("is_relaxed.extxyz", is_atoms)

    # 2. Constrained bond-shortening scan.
    d0 = float(is_atoms.get_distance(h_i, x_i))
    schedule = build_distance_schedule(d0, args.min_distance, args.step, args.fine_step)
    scan_atoms = is_atoms.copy()
    scan_atoms.calc = calc
    scan_frames = [is_atoms.copy()]
    scan_rows = [{"step": 0, "distance_A": round(d0, 4), "energy_eV": e_is}]

    for step_idx, d_target in enumerate(schedule, start=1):
        scan_atoms.set_constraint()
        # Rescale H position along H-X vector before setting FixBondLength so ASE locks d_target.
        pos = scan_atoms.get_positions()
        vec = pos[h_i] - pos[x_i]
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            pos[h_i] = pos[x_i] + vec * (d_target / norm)
            scan_atoms.set_positions(pos)
        scan_atoms.set_constraint(FixBondLengths([(h_i, x_i)], tolerance=1e-5))
        try:
            BFGS(scan_atoms, logfile="scan_opt.log", maxstep=0.04).run(fmax=args.fmax, steps=args.max_steps)
        except RuntimeError:
            FIRE(scan_atoms, logfile="scan_opt.log", maxstep=0.02).run(fmax=args.fmax, steps=args.max_steps)
        e_cur = float(scan_atoms.get_potential_energy())
        d_cur = float(scan_atoms.get_distance(h_i, x_i))
        frame = scan_atoms.copy()
        frame.set_constraint()
        scan_frames.append(frame)
        scan_rows.append({"step": step_idx, "distance_A": round(d_cur, 4), "energy_eV": e_cur})

    write("scan_traj.extxyz", scan_frames)
    with open("scan_profile.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["step", "distance_A", "energy_eV"])
        writer.writeheader()
        writer.writerows(scan_rows)

    # 3. Unconstrained MACE dimer from scan peak.
    peak_idx = int(np.argmax([r["energy_eV"] for r in scan_rows]))
    ts_init = scan_frames[peak_idx].copy()
    ts_init.set_constraint()
    ts_init.calc = calc

    i_lo = max(0, peak_idx - 1)
    i_hi = min(len(scan_frames) - 1, peak_idx + 1)
    disp = scan_frames[i_hi].get_positions() - scan_frames[i_lo].get_positions()
    disp_norm = float(np.linalg.norm(disp))
    if disp_norm > 1e-8:
        disp = disp / disp_norm
    else:
        disp = np.zeros_like(ts_init.get_positions())
        v = ts_init.get_positions()[h_i] - ts_init.get_positions()[x_i]
        disp[h_i] = v / max(1e-8, float(np.linalg.norm(v)))

    d_control = DimerControl(
        initial_eigenmode_method="displacement",
        displacement_method="vector",
        maximum_translation=0.05,
        logfile="dimer.log",
    )
    d_atoms = MinModeAtoms(ts_init, d_control)
    d_atoms.displace(displacement_vector=disp)
    dimer_opt = MinModeTranslate(d_atoms, trajectory="dimer.traj", logfile="dimer_opt.log")
    dimer_opt.run(fmax=args.dimer_fmax, steps=args.max_steps)

    e_ts = float(ts_init.get_potential_energy())
    d_ts = float(ts_init.get_distance(h_i, x_i))
    write("dimer_ts.extxyz", ts_init)
    write("reaction_hub_final.xyz", ts_init)

    # 4. Adsorbate-only vibrational check for 1 imaginary mode.
    ads_idx = [i for i, s in enumerate(ts_init.symbols) if s in {"C", "H", "N", "O"}]
    vib = Vibrations(ts_init, indices=ads_idx, name="vib_ads")
    vib.run()
    freqs = vib.get_frequencies()
    imag_freqs = [round(float(np.imag(f)), 2) for f in freqs if np.imag(f) > 10.0]
    vib.clean()

    barrier_ev = e_ts - e_is
    summary = {
        "mode": "mace_scan_dimer",
        "target_atom": args.target.upper(),
        "pair_0based": [h_i, x_i],
        "d0_A": round(d0, 4),
        "d_peak_A": scan_rows[peak_idx]["distance_A"],
        "d_ts_A": round(d_ts, 4),
        "e_is_eV": e_is,
        "e_scan_max_eV": scan_rows[peak_idx]["energy_eV"],
        "e_ts_eV": e_ts,
        "proxy_barrier_eV": barrier_ev,
        "imag_freqs_cm1": imag_freqs,
        "final_energy_ev": e_ts,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    Path("reaction_hub_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="input_structure.extxyz")
    p.add_argument("--model", required=True)
    p.add_argument("--target", default="O", choices=["O", "N", "o", "n"])
    p.add_argument("--pair", type=int, nargs=2, default=None)
    p.add_argument("--min-distance", type=float, default=1.0)
    p.add_argument("--step", type=float, default=0.10)
    p.add_argument("--fine-step", type=float, default=0.05)
    p.add_argument("--fmax", type=float, default=0.03)
    p.add_argument("--dimer-fmax", type=float, default=0.02)
    p.add_argument("--max-steps", type=int, default=150)
    p.add_argument("--device", default="cuda")
    p.add_argument("--default-dtype", default="float32")
    p.add_argument("--enable-cueq", action="store_true", default=True)
    run_scan_and_dimer(p.parse_args())


if __name__ == "__main__":
    main()
