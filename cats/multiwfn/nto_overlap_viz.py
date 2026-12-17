"""2D Matplotlib and 3D POV-Ray visualisations for MO overlap and NTO parentage."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _mo_label(mo: dict) -> str:
    ene = mo.get("ene_ev")
    return f"{mo['orb']} ({ene:.2f} eV)" if ene is not None else str(mo["orb"])


def plot_mo_overlap_correlation(
    mo_mapping: dict,
    output_png: str | Path,
    *,
    title: str = "Pristine vs Frozen Cluster MO Overlap",
    top_hole_mos: list[dict] | None = None,
    top_particle_mos: list[dict] | None = None,
    hole_retention: float | None = None,
    electron_retention: float | None = None,
    f_metal_electron: float | None = None,
    ct_pct: float | None = None,
    min_link_weight: float = 0.05,
) -> Path:
    """Plot |M_pq|^2 heatmap and legible spaced MO correlation ladder."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref_mos = mo_mapping["ref_mos"]
    cand_mos = mo_mapping["cand_mos"]
    sq = np.asarray(mo_mapping["sq_matrix"], dtype=float)
    out = Path(output_png).resolve().with_suffix(".png")
    out.parent.mkdir(parents=True, exist_ok=True)

    hole_w = {m["orb"]: float(m["weight"]) for m in (top_hole_mos or [])}
    part_w = {m["orb"]: float(m["weight"]) for m in (top_particle_mos or [])}

    n_rows = max(len(ref_mos), len(cand_mos))
    fig_h = max(6.5, 0.42 * n_rows)
    fig, (ax_hm, ax_lad) = plt.subplots(1, 2, figsize=(15.5, fig_h), gridspec_kw={"width_ratios": [1.25, 1.15]})

    # 1. Heatmap
    im = ax_hm.imshow(sq, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto", origin="lower")
    ax_hm.set_xticks(range(len(cand_mos)))
    x_labels = []
    for m in cand_mos:
        o = m["orb"]
        tag = f" [{100*hole_w[o]:.0f}%h]" if o in hole_w else (f" [{100*part_w[o]:.0f}%e]" if o in part_w else "")
        x_labels.append(_mo_label(m) + tag)
    ax_hm.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=8)
    for tick, m in zip(ax_hm.get_xticklabels(), cand_mos):
        if m["orb"] in hole_w:
            tick.set_color("#c62828")
            tick.set_fontweight("bold")
        elif m["orb"] in part_w:
            tick.set_color("#1565c0")
            tick.set_fontweight("bold")

    ax_hm.set_yticks(range(len(ref_mos)))
    ax_hm.set_yticklabels([_mo_label(m) for m in ref_mos], fontsize=8)
    ax_hm.set_xlabel("Frozen cluster MOs  ([%h/%e] = NTO hole/electron weight)")
    ax_hm.set_ylabel("Pristine cluster MOs")
    ax_hm.set_title(r"$|\langle \phi_p^{\mathrm{pris}} | \phi_q^{\mathrm{froz}} \rangle|^2$")

    ref_lumo_idx = next((i for i, m in enumerate(ref_mos) if not m.get("is_occupied", True)), None)
    cand_lumo_idx = next((j for j, m in enumerate(cand_mos) if not m.get("is_occupied", True)), None)
    if ref_lumo_idx is not None and ref_lumo_idx > 0:
        ax_hm.axhline(ref_lumo_idx - 0.5, color="#333333", linestyle="--", linewidth=1.1)
    if cand_lumo_idx is not None and cand_lumo_idx > 0:
        ax_hm.axvline(cand_lumo_idx - 0.5, color="#333333", linestyle="--", linewidth=1.1)

    for i in range(sq.shape[0]):
        for j in range(sq.shape[1]):
            if sq[i, j] >= 0.08:
                ax_hm.text(j, i, f"{sq[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if sq[i, j] > 0.55 else "black")
    fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)

    # 2. Spaced energy-ordered correlation ladder (zero label collision)
    def _spaced_y(mos: list[dict]) -> list[float]:
        ys, offset = [], 0.0
        prev_occ = None
        for idx, m in enumerate(mos):
            occ = bool(m.get("is_occupied", True))
            if prev_occ is True and not occ:
                offset += 1.2
            ys.append(idx + offset)
            prev_occ = occ
        return ys

    ref_y = _spaced_y(ref_mos)
    cand_y = _spaced_y(cand_mos)

    for m, y in zip(ref_mos, ref_y):
        color = "#37474f" if m.get("is_occupied", True) else "#2e7d32"
        ax_lad.hlines(y, 0.0, 0.22, colors=color, linewidth=2.0)
        ax_lad.text(-0.03, y, _mo_label(m), ha="right", va="center", fontsize=8, color=color)

    for m, y in zip(cand_mos, cand_y):
        o = m["orb"]
        ene = f"{m['ene_ev']:.2f} eV" if m.get("ene_ev") is not None else ""
        if o in hole_w:
            color, lw, badge = "#c62828", 2.8, f"  ({100*hole_w[o]:.0f}% h)"
        elif o in part_w:
            color, lw, badge = "#1565c0", 2.8, f"  ({100*part_w[o]:.0f}% e)"
        else:
            color, lw, badge = ("#455a64" if m.get("is_occupied", True) else "#78909c"), 1.8, ""
        ax_lad.hlines(y, 0.78, 1.0, colors=color, linewidth=lw)
        ax_lad.text(1.03, y, f"{o} ({ene}){badge}", ha="left", va="center", fontsize=8, color=color, fontweight="bold" if badge else "normal")

    for i, ry in enumerate(ref_y):
        for j, cy in enumerate(cand_y):
            w = float(sq[i, j])
            if w >= min_link_weight:
                co = cand_mos[j]["orb"]
                lcol = "#c62828" if co in hole_w else ("#1565c0" if co in part_w else "#263238")
                ax_lad.plot([0.22, 0.78], [ry, cy], color=lcol, alpha=min(0.95, 0.15 + 0.80 * w), linewidth=0.6 + 2.8 * w)

    if ref_lumo_idx is not None and ref_lumo_idx > 0:
        gap_y = 0.5 * (ref_y[ref_lumo_idx - 1] + ref_y[ref_lumo_idx])
        ax_lad.axhline(gap_y, color="#888888", linestyle=":", linewidth=1.0)
        ax_lad.text(0.5, gap_y + 0.15, "HOMO / LUMO gap", ha="center", va="bottom", fontsize=7.5, color="#666666")

    ax_lad.set_xlim(-0.85, 1.95)
    ax_lad.set_ylim(-0.8, max(ref_y[-1] if ref_y else 0, cand_y[-1] if cand_y else 0) + 0.8)
    ax_lad.set_xticks([0.11, 0.89])
    ax_lad.set_xticklabels(["Pristine Au20", "Frozen Au20"], fontsize=9, fontweight="bold")
    ax_lad.set_yticks([])
    ax_lad.set_title("Energy-ordered MO map & NTO weights")
    for spine in ("top", "right", "left"):
        ax_lad.spines[spine].set_visible(False)

    rmsd = mo_mapping.get("cluster_rmsd_A")
    full_title = f"{title} (cluster RMSD {rmsd:.3f} A)" if rmsd is not None else title
    win_h = 100.0 * sum(hole_w.get(m["orb"], 0.0) for m in cand_mos)
    win_e = 100.0 * sum(part_w.get(m["orb"], 0.0) for m in cand_mos)
    parts = [f"In window: {win_h:.0f}% h, {win_e:.0f}% e"]
    if hole_retention is not None and electron_retention is not None:
        parts.append(f"All active cluster MOs: {100*hole_retention:.1f}% h, {100*electron_retention:.1f}% e")
    if f_metal_electron is not None:
        ct_str = f", CT={ct_pct:.1f}%" if ct_pct is not None else ""
        parts.append(f"IFCT on cluster: {100*f_metal_electron:.1f}% e{ct_str}")
    fig.suptitle(full_title + "\n" + "  |  ".join(parts), fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def render_matched_mo_povray(
    cube_items: list[tuple[str, str | Path]],
    output_png: str | Path,
    *,
    povray_executable: str | Path = "povray",
    title: str = "Complex NTO vs Matched Cluster MOs",
    isovalue: float = 0.03,
) -> Path:
    """Render cube orbitals via POV-Ray and stitch side-by-side with labels."""
    from PIL import Image, ImageDraw, ImageFont
    from cats.multiwfn.nto_povray import render_nto_cube_povray

    if not cube_items:
        raise ValueError("cube_items cannot be empty")
    out = Path(output_png).resolve().with_suffix(".png")
    stem = out.with_suffix("")
    panel_paths = [
        render_nto_cube_povray(cube, f"{stem}_panel_{idx}.png", povray_executable=povray_executable, isovalue=isovalue)
        for idx, (_lbl, cube) in enumerate(cube_items)
    ]
    panels = [Image.open(p).convert("RGB") for p in panel_paths]
    try:
        header = 82
        total_w = sum(im.width for im in panels)
        max_h = max(im.height for im in panels)
        canvas = Image.new("RGB", (total_w, max_h + header), "white")
        draw = ImageDraw.Draw(canvas)
        try:
            title_font = ImageFont.truetype("arial.ttf", 28)
            label_font = ImageFont.truetype("arial.ttf", 22)
        except OSError:
            title_font = label_font = ImageFont.load_default()
        draw.text((total_w / 2, 10), title, fill="black", font=title_font, anchor="ma")
        x = 0
        for (lbl, _cube), im in zip(cube_items, panels):
            canvas.paste(im, (x, header))
            draw.text((x + im.width / 2, 48), lbl, fill="black", font=label_font, anchor="ma")
            x += im.width
        canvas.save(out)
    finally:
        for im in panels:
            im.close()
    return out


def plot_complex_vs_cluster_uvvis(
    complex_states: list[dict],
    cluster_roots: list[dict],
    output_png: str | Path,
    *,
    complex_target_state: int,
    top_n_cluster: int = 5,
    complex_label: str = "Au20-NO2 complex",
    cluster_label: str = "Au20 cluster (frozen geom)",
    xlim_nm: tuple[float, float] = (260.0, 620.0),
    sigma_nm: float = 12.0,
) -> Path:
    """Plot side-by-side UV-vis spectra marking complex target state and top matched cluster roots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_png).resolve().with_suffix(".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(xlim_nm[0], xlim_nm[1], 600)

    def _broaden(sticks: list[tuple[float, float]]) -> np.ndarray:
        y = np.zeros_like(grid)
        for nm, f in sticks:
            y += float(f) * np.exp(-0.5 * ((grid - float(nm)) / float(sigma_nm)) ** 2)
        return y

    c_sticks = [(float(s["nm"]), float(s["f"])) for s in complex_states if s.get("nm") and s.get("f") is not None]
    r_sticks = [(float(r["parent_nm"]), float(r["parent_f"])) for r in cluster_roots]

    fig, (ax_c, ax_r) = plt.subplots(1, 2, figsize=(13.5, 5.2), sharex=True)

    # Left: Complex UV-vis
    yc = _broaden(c_sticks)
    ax_c.plot(grid, yc, color="#1f2937", linewidth=1.8, label="Broadened spectrum")
    ax_c.fill_between(grid, yc, color="#9ca3af", alpha=0.22)
    ax_c_st = ax_c.twinx()
    ax_c_st.vlines([nm for nm, _ in c_sticks], 0.0, [f for _, f in c_sticks], colors="#94a3b8", linewidth=0.9, alpha=0.65)
    target = next((s for s in complex_states if int(s["state"]) == int(complex_target_state)), None)
    if target is not None:
        tnm, tf = float(target["nm"]), float(target["f"])
        ax_c_st.vlines([tnm], 0.0, [tf], colors="#c62828", linewidth=2.6, zorder=5)
        ax_c.axvline(tnm, color="#c62828", linestyle="--", linewidth=1.2, alpha=0.8)
        ax_c_st.annotate(
            f"S{complex_target_state}\n{tnm:.1f} nm (f={tf:.4f})",
            xy=(tnm, tf), xytext=(tnm - 55, max(tf * 1.35, 0.08)),
            color="#c62828", fontweight="bold", fontsize=8.5,
            arrowprops={"arrowstyle": "->", "color": "#c62828", "lw": 1.2},
        )
    ax_c.set_title(complex_label, fontweight="bold")
    ax_c.set_xlabel("Wavelength (nm)")
    ax_c.set_ylabel("Broadened intensity (arb. u.)")
    ax_c_st.set_ylabel("Oscillator strength f", color="#64748b")
    ax_c.set_xlim(*xlim_nm)
    ax_c.set_ylim(bottom=0.0)
    ax_c_st.set_ylim(bottom=0.0)

    # Right: Cluster UV-vis + top matched roots
    yr = _broaden(r_sticks)
    ax_r.plot(grid, yr, color="#1f2937", linewidth=1.8)
    ax_r.fill_between(grid, yr, color="#93c5fd", alpha=0.25)
    ax_r_st = ax_r.twinx()
    ax_r_st.vlines([nm for nm, _ in r_sticks], 0.0, [f for _, f in r_sticks], colors="#94a3b8", linewidth=0.8, alpha=0.55)
    top_roots = sorted(cluster_roots, key=lambda r: -float(r["coherent_proj"]))[:top_n_cluster]
    palette = ["#c62828", "#1565c0", "#2e7d32", "#ef6c00", "#6a1b9a"]
    for idx, r in enumerate(top_roots):
        col = palette[idx % len(palette)]
        nm, f, coh = float(r["parent_nm"]), float(r["parent_f"]), float(r["coherent_proj"])
        lbl = f"#{idx+1} S{int(r['parent_state'])} ({nm:.1f} nm, coh={coh:.4f})"
        ax_r_st.vlines([nm], 0.0, [f], colors=col, linewidth=2.4, zorder=5)
        ax_r.axvline(nm, color=col, linestyle="--", linewidth=1.1, alpha=0.8, label=lbl)
    ax_r.legend(loc="upper right", fontsize=7.5, framealpha=0.92, title="Top matched cluster roots", title_fontsize=8)
    ax_r.set_title(cluster_label, fontweight="bold")
    ax_r.set_xlabel("Wavelength (nm)")
    ax_r.set_ylabel("Broadened intensity (arb. u.)")
    ax_r_st.set_ylabel("Oscillator strength f", color="#64748b")
    ax_r.set_xlim(*xlim_nm)
    ax_r.set_ylim(bottom=0.0)
    ax_r_st.set_ylim(bottom=0.0)

    fig.suptitle(f"Complex S{complex_target_state} vs Matched Cluster Roots", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out

