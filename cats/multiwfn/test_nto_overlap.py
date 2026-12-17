"""Run locally with the project interpreter: -m unittest cats.multiwfn.test_nto_overlap."""
import unittest
import os
import tempfile
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.units import Bohr

from cats.multiwfn.nto import get_nto_cube_routine_config, nto_routine
from cats.multiwfn.nto_overlap import compare, compare_nto_density_sets, compare_nto_pair


def orbital(axis=0, formula="Au20"):
    spacing = np.eye(3) * 0.15
    origin = np.full(3, -3.0)
    xyz = origin + np.indices((41, 41, 41)).reshape(3, -1).T @ spacing
    data = (xyz[:, axis] * np.exp(-np.sum(xyz ** 2, axis=1))).reshape((41, 41, 41))
    data /= np.sqrt(np.sum(data ** 2) * abs(np.linalg.det(spacing)) / Bohr ** 3)
    atoms = Atoms(formula)
    atoms.positions = np.random.default_rng(1).normal(size=(len(atoms), 3))
    return {"atoms": atoms, "data": data, "origin": origin, "spacing": spacing}


class OverlapTests(unittest.TestCase):
    def test_beta_export_uses_explicit_spin(self):
        root = Path.cwd()
        menus = []
        def runner(config, log):
            menu = Path(config).read_text()
            menus.append(menu)
            if config.endswith('state_config.txt'):
                Path('state.mwfn').write_text('test wavefunction')
            else:
                Path('MOvalue.cub').write_text('test amplitude')
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                result = nto_routine('input.molden', 'orca.out', 10, output_prefix='state',
                                     hole_selector='hb', particle_selector='lb', runner=runner)
                self.assertTrue(Path(result['hole_cube']).is_file())
                self.assertIn('hb', menus[1])
                self.assertIn('lb', menus[2])
                self.assertIsNone(result['dominant_pair_weight'])
            finally:
                os.chdir(root)

    def test_identical_phase_and_orthogonal(self):
        ref, candidate = orbital(), orbital()
        self.assertAlmostEqual(compare(ref, candidate)["squared_overlap_mean"], 1.0)
        candidate["data"] *= -1
        self.assertAlmostEqual(compare(ref, candidate)["squared_overlap_mean"], 1.0)
        self.assertAlmostEqual(compare(ref, orbital(1))["squared_overlap_mean"], 0.0)

    def test_rigid_rotation_translation_and_explicit_mapping(self):
        ref, candidate = orbital(), orbital()
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        shift = np.array([2., 3., -1.])
        candidate["atoms"].positions = candidate["atoms"].positions @ rotation + shift
        candidate["origin"] = candidate["origin"] @ rotation + shift
        candidate["spacing"] = candidate["spacing"] @ rotation
        candidate["atoms"] = candidate["atoms"][::-1]
        result = compare(ref, candidate, list(range(19, -1, -1)))
        self.assertLess(result["au_rmsd_A"], 1e-12)
        self.assertAlmostEqual(result["squared_overlap_mean"], 1.0, places=7)

    def test_spin_selectors_and_invalid_mapping(self):
        self.assertIn("hb", get_nto_cube_routine_config("state_010_nto.mwfn", "hb"))
        with self.assertRaises(ValueError):
            compare(orbital(), orbital(), [0] * 20)

    def test_cu13_matched_hole_particle_pair(self):
        hole = orbital(0, "Cu13CO")
        particle = orbital(1, "Cu13CO")
        result = compare_nto_pair(hole, particle, orbital(0, "Cu13CO"), orbital(1, "Cu13CO"))
        self.assertAlmostEqual(result["paired_overlap"], 1.0)

    def test_weighted_nto_density_is_phase_insensitive(self):
        reference = [{"weight": 0.6, "hole": orbital(0, "Cu13CO"), "particle": orbital(1, "Cu13CO")}]
        candidate = [{"weight": 0.6, "hole": orbital(0, "Cu13CO"), "particle": orbital(1, "Cu13CO")}]
        candidate[0]["hole"]["data"] *= -1
        result = compare_nto_density_sets(reference, candidate)
        self.assertAlmostEqual(result["paired_density_overlap"], 1.0)

    def test_cross_pair_order_flip_resolved(self):
        from cats.multiwfn.state_tracker import StateTracker
        tracker = StateTracker(root_state=25)

        h1, p1 = orbital(0, "Cu13CO"), orbital(1, "Cu13CO")
        h2, p2 = orbital(2, "Cu13CO"), orbital(0, "Cu13CO")

        # Ref has pair 1 = (h1, p1), pair 2 = (h2, p2)
        ref_cubes = {
            "nto_hole": h1, "nto_particle": p1,
            "multi_pairs": [
                {"hole": h1, "particle": p1, "weight": 0.6},
                {"hole": h2, "particle": p2, "weight": 0.4},
            ],
            "cdd": None,
        }
        # Candidate flipped order: pair 1 = (h2, p2), pair 2 = (h1, p1)
        cand_cubes = {
            "nto_hole": h2, "nto_particle": p2,
            "multi_pairs": [
                {"hole": h2, "particle": p2, "weight": 0.6},
                {"hole": h1, "particle": p1, "weight": 0.4},
            ],
            "cdd": None,
        }

        res = tracker.score_candidate(ref_cubes, cand_cubes, 25, 23)
        # Should resolve pair 1 of ref matching pair 2 of candidate -> overlap near 1.0!
        self.assertAlmostEqual(res.paired_score, 1.0, places=5)
        self.assertAlmostEqual(res.spatial_score, 1.0, places=5)

    def test_spin_resolved_nto_subspace_projection_and_parentage(self):
        from ase.io.cube import write_cube
        from cats.multiwfn.nto_overlap import compute_nto_parentage, nto_subspace_projection

        h_cluster = orbital(0, "Au20")
        p_cluster = orbital(1, "Au20")
        for c in (h_cluster, p_cluster):
            c["atoms"].set_cell([6.0, 6.0, 6.0])
        ref_pairs = [{"spin": "restricted", "weight": 0.9, "hole": h_cluster, "particle": p_cluster}]
        cand_pairs = [
            {"spin": "alpha", "weight": 0.6, "hole": h_cluster, "particle": p_cluster},
            {"spin": "beta", "weight": 0.3, "hole": orbital(2, "Au20"), "particle": orbital(0, "Au20")},
        ]
        proj = nto_subspace_projection(ref_pairs, cand_pairs)
        self.assertAlmostEqual(proj["hole_proj"], 0.9 * 0.6, places=6)
        self.assertAlmostEqual(proj["hole_by_spin"]["alpha"], 0.9 * 0.6, places=6)
        self.assertAlmostEqual(proj["hole_by_spin"]["beta"], 0.0, places=6)

        orca_txt = (
            "Program Version 6.1.1\n"
            "STATE  1:  E=   0.088200 au      2.400 eV   19357.0 cm**-1\n"
            "    0a -> 1a  :     0.990000 (c= 0.994987)\n"
            "STATE  2:  E=   0.090000 au      2.449 eV   19750.0 cm**-1\n"
            "    0a -> 2a  :     0.990000 (c= 0.994987)\n"
            "ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS\n"
            "  0-1A -> 1-1A   2.400   19357.0   516.6   0.020000000   0.1  0.1  0.1  0.1\n"
            "  0-1A -> 2-1A   2.449   19750.0   506.3   0.005000000   0.1  0.1  0.1  0.1\n"
            "ABSORPTION SPECTRUM VIA TRANSITION VELOCITY DIPOLE MOMENTS\n"
        )
        mo2_cube = orbital(2, "Au20")
        mo2_cube["atoms"].set_cell([6.0, 6.0, 6.0])
        molden_txt = (
            "[Molden Format]\n[MO]\n"
            " Sym= 1a\n Ene= -0.5\n Spin= Alpha\n Occup= 2.0\n 1 1.0\n"
            " Sym= 2a\n Ene=  0.1\n Spin= Alpha\n Occup= 0.0\n 1 0.0\n"
            " Sym= 3a\n Ene=  0.2\n Spin= Alpha\n Occup= 0.0\n 1 0.0\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cdir, fdir = t / "complex", t / "frozen"
            cdir.mkdir(); fdir.mkdir()
            (cdir / "orca.out").write_text(orca_txt, encoding="utf-8")
            (cdir / "orca.molden.input").write_text(molden_txt, encoding="utf-8")
            (cdir / "IFCTmajor.txt").write_text("  1  0.0200  516.6:  Redis(1) 85.0 %  1->2 15.0 %\n", encoding="utf-8")
            (fdir / "orca.out").write_text(orca_txt, encoding="utf-8")
            (fdir / "orca.molden.input").write_text(molden_txt, encoding="utf-8")

            def fake_runner(cfg, log):
                lines = Path(cfg).read_text().splitlines()
                if cfg.endswith("nto_config.txt"):
                    Path(lines[6]).write_text("mwfn", encoding="utf-8")
                    if "complex" in lines[0]:
                        log_txt = "The highest 2 eigenvalues of alpha NTO pairs:\n 0.60 0.00\nSum of all alpha eigenvalues: 0.60\nThe highest 2 eigenvalues of beta NTO pairs:\n 0.30 0.00\nSum of all beta eigenvalues: 0.30\n"
                    else:
                        log_txt = "The highest 1 eigenvalues of NTO pairs:\n 0.90\nSum of all eigenvalues: 0.90\n"
                    Path(log).write_text(log_txt, encoding="utf-8")
                else:
                    sel = lines[3].strip().lower()
                    if "state_002" in lines[0] and sel.startswith("l"):
                        cube = mo2_cube
                    elif sel == "l+1":
                        cube = mo2_cube
                    else:
                        cube = h_cluster if sel.startswith("h") else p_cluster
                    with open("MOvalue.cub", "w", encoding="utf-8") as fh:
                        write_cube(fh, cube["atoms"], cube["data"], origin=cube["origin"])

            out = compute_nto_parentage(cdir, {"frozen_cluster": fdir}, complex_states=[1], output_dir=t / "out", max_pairs=2, workers=1, runner=fake_runner)
            link = out["references"]["frozen_cluster"][0]
            self.assertEqual(link["top_hole_parent"], 1)
            self.assertEqual(link["top_paired_parent"], 1)
            self.assertEqual(link["top_mo_root_window"], 1)
            self.assertTrue(link["method_comparison"]["top1_match_paired_vs_coherent_window"])
            self.assertGreater(link["parents"][0]["particle_proj_metal_renorm"], link["parents"][0]["particle_proj"])
            self.assertGreater(link["top_mo_coherent_global"], 0.8)
            self.assertTrue(link["top_hole_mos"])
            self.assertAlmostEqual(link["top_hole_mos"][0]["ene_ev"], -0.5 * 27.211386245988, places=4)
            self.assertTrue(link["mo_roots_top10"][0]["top_transitions"])
            self.assertEqual(link["mo_roots_top10"][0]["top_transitions"][0]["from"], "0a")

    def test_pristine_frozen_mo_overlap_chaining_and_plot(self):
        from ase.io.cube import write_cube
        from cats.multiwfn.nto_overlap import _parse_molden_mo_info, chain_nto_mo_to_pristine, map_mo_overlaps
        from cats.multiwfn.nto_overlap_viz import plot_mo_overlap_correlation

        h_pris, p_pris = orbital(0, "Au20"), orbital(1, "Au20")
        h_froz, p_froz = orbital(0, "Au20"), orbital(1, "Au20")
        rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        shift = np.array([1.5, -0.5, 0.8])
        for c in (h_pris, p_pris):
            c["atoms"].set_cell([6.0, 6.0, 6.0])
        for c in (h_froz, p_froz):
            c["atoms"].positions = c["atoms"].positions @ rot + shift
            c["atoms"].set_cell(np.diag([6.0, 6.0, 6.0]) @ rot)
            c["origin"] = c["origin"] @ rot + shift
            c["spacing"] = c["spacing"] @ rot

        molden_pris = "[Molden Format]\n[MO]\nEne= -0.22\nSpin= Alpha\nOccup= 2.0\nEne= -0.04\nSpin= Alpha\nOccup= 0.0\n"
        molden_froz = "[Molden Format]\n[MO]\nEne= -0.20\nSpin= Alpha\nOccup= 2.0\nEne= -0.05\nSpin= Alpha\nOccup= 0.0\n"

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            pdir, fdir = t / "pristine", t / "frozen"
            pdir.mkdir(); fdir.mkdir()
            (pdir / "orca.molden.input").write_text(molden_pris, encoding="utf-8")
            (fdir / "orca.molden.input").write_text(molden_froz, encoding="utf-8")

            info = _parse_molden_mo_info(pdir / "orca.molden.input")
            self.assertAlmostEqual(info["0a"]["ene_ev"], -0.22 * 27.211386245988, places=4)
            self.assertEqual(info["0a"]["selector"], "h")

            def fake_runner(cfg, log):
                lines = Path(cfg).read_text().splitlines()
                is_froz = "frozen" in lines[0] or "cand_mos" in str(Path(cfg).parent)
                sel = lines[3].strip().lower()
                cube = (h_froz if sel.startswith("h") else p_froz) if is_froz else (h_pris if sel.startswith("h") else p_pris)
                with open("MOvalue.cub", "w", encoding="utf-8") as fh:
                    write_cube(fh, cube["atoms"], cube["data"], origin=cube["origin"])

            mapping = map_mo_overlaps(pdir, fdir, t / "mo_map", extra_cand_orbs=["0a"], workers=1, runner=fake_runner)
            self.assertLess(mapping["cluster_rmsd_A"], 1e-5)
            self.assertEqual([m["orb"] for m in mapping["cand_mos"]], ["0a", "1a"])

            from cats.multiwfn.nto import select_nto_pairs
            log_p = t / "nto_log.txt"
            log_p.write_text("The highest 4 eigenvalues of NTO pairs:\n 0.70 0.20 0.05 0.005\nSum of all eigenvalues: 1.00\n", encoding="utf-8")
            pairs = select_nto_pairs(log_p, min_weight=0.01)
            self.assertEqual([p["weight"] for p in pairs], [0.70, 0.20, 0.05])
            self.assertAlmostEqual(mapping["sq_matrix"][0][0], 1.0, places=5)
            self.assertAlmostEqual(mapping["sq_matrix"][1][1], 1.0, places=5)
            self.assertAlmostEqual(mapping["sq_matrix"][0][1], 0.0, places=5)

            chained = chain_nto_mo_to_pristine([{"orb": "0a", "weight": 0.75}], mapping)
            self.assertEqual(chained[0]["orb"], "0a")
            self.assertEqual(chained[0]["via_frozen"], "0a")
            self.assertAlmostEqual(chained[0]["weight"], 0.75, places=5)

            png = plot_mo_overlap_correlation(
                mapping,
                t / "mo_corr.png",
                top_hole_mos=[{"orb": "0a", "weight": 0.75}],
                top_particle_mos=[{"orb": "1a", "weight": 0.80}],
            )
            self.assertTrue(png.is_file() and png.stat().st_size > 1000)

    def test_reverse_cluster_to_complex_ct_filter(self):
        from ase.io.cube import write_cube
        from cats.multiwfn.nto_overlap import map_cluster_roots_to_complex

        h_c, p_c = orbital(0, "Au20"), orbital(1, "Au20")
        for c in (h_c, p_c):
            c["atoms"].set_cell([6.0, 6.0, 6.0])
        orca_txt = (
            "Program Version 6.1.1\n"
            "STATE  1:  E=   0.088200 au      2.400 eV   19357.0 cm**-1\n"
            "    0a -> 1a  :     0.990000 (c= 0.994987)\n"
            "STATE  2:  E=   0.090000 au      2.449 eV   19750.0 cm**-1\n"
            "    0a -> 1a  :     0.990000 (c= 0.994987)\n"
            "ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS\n"
            "  0-1A -> 1-1A   2.400   19357.0   360.0   0.500000000   0.1  0.1  0.1  0.1\n"
            "  0-1A -> 2-1A   2.449   19750.0   355.0   0.400000000   0.1  0.1  0.1  0.1\n"
            "ABSORPTION SPECTRUM VIA TRANSITION VELOCITY DIPOLE MOMENTS\n"
        )
        molden_txt = "[Molden Format]\n[MO]\n Sym= 1a\n Ene= -0.2\n Spin= Alpha\n Occup= 2.0\n 1 1.0\n Sym= 2a\n Ene= -0.05\n Spin= Alpha\n Occup= 0.0\n 1 0.0\n"
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            rdir, cdir = t / "cluster", t / "complex"
            rdir.mkdir(); cdir.mkdir()
            for d in (rdir, cdir):
                (d / "orca.out").write_text(orca_txt, encoding="utf-8")
                (d / "orca.molden.input").write_text(molden_txt, encoding="utf-8")
            (cdir / "IFCTmajor.txt").write_text(
                "  1  0.5000  360.0:  Redis(1) 99.0 %\n"
                "  2  0.4000  355.0:  Redis(1) 85.0 %  1->2 15.0 %\n",
                encoding="utf-8",
            )

            def fake_runner(cfg, log):
                lines = Path(cfg).read_text().splitlines()
                if cfg.endswith("nto_config.txt"):
                    Path(lines[6]).write_text("mwfn", encoding="utf-8")
                    Path(log).write_text("The highest 1 eigenvalues of NTO pairs:\n 0.95\nSum of all eigenvalues: 0.95\n", encoding="utf-8")
                else:
                    sel = lines[3].strip().lower()
                    cube = h_c if sel.startswith("h") else p_c
                    with open("MOvalue.cub", "w", encoding="utf-8") as fh:
                        write_cube(fh, cube["atoms"], cube["data"], origin=cube["origin"])

            out = map_cluster_roots_to_complex(rdir, cdir, output_dir=t / "rev", cluster_states=[1], min_complex_ct_pct=5.0, workers=1, runner=fake_runner)
            coupled = out["results"][0]["adsorbate_coupled_roots_top10"]
            self.assertEqual([r["complex_state"] for r in coupled], [2])


if __name__ == "__main__":
    unittest.main()
