from __future__ import annotations

import ase.db
from ase import Atoms

from cats.geometry import _main, analyze_adsorbate_geometry, summarize_structures


def test_analyze_adsorbate_geometry_classifies_bimetallic_and_unbound():
    # Minimal 4-atom Au3Cu tetrahedron with NO2 nitro bound on Cu(CN=3) + detached H2.
    atoms = Atoms(
        symbols=["Au", "Au", "Au", "Cu", "N", "O", "O"],
        positions=[
            [0.0, 0.0, 0.0],
            [2.8, 0.0, 0.0],
            [1.4, 2.4, 0.0],
            [1.4, 0.8, 2.2],
            [1.4, 0.8, 4.15],
            [0.5, 0.8, 5.05],
            [2.3, 0.8, 5.05],
        ],
    )
    res = analyze_adsorbate_geometry(atoms)
    assert res["support_indices"] == [0, 1, 2, 3]
    assert res["support_cn"][3] == 3
    assert res["support_symbol_neighbors"][3] == {"Au": 3, "Cu": 0}
    assert res["fragments"] == [{"formula": "NO2", "indices": [4, 5, 6]}]
    assert res["binding_motif"] == "NO2:N@atop-Cu(3)"

    bare = analyze_adsorbate_geometry(Atoms("Au2", positions=[[0, 0, 0], [2.8, 0, 0]]))
    assert bare["binding_motif"] == "bare"

    unbound = analyze_adsorbate_geometry(
        Atoms("Au2N2", positions=[[0, 0, 0], [2.8, 0, 0], [0, 0, 5.0], [0, 0, 6.1]])
    )
    assert unbound["binding_motif"] == "N2:unbound"


def test_summarize_structures_db_and_cli(tmp_path, capsys):
    db_path = tmp_path / "candidates.db"
    db = ase.db.connect(str(db_path))
    high = Atoms("Cu2NO", positions=[[0, 0, 0], [2.5, 0, 0], [0, 0, 5.0], [0, 0, 6.15]])
    low = Atoms("Cu2NO", positions=[[0, 0, 0], [2.5, 0, 0], [0, 0, 1.9], [0, 0, 3.05]])
    db.write(high, data={"energy_eV": -10.0, "coadsorption_interaction_energy_eV": 0.2})
    db.write(low, data={"energy_eV": -12.5, "coadsorption_interaction_energy_eV": -0.4})

    summary = summarize_structures(db_path)
    assert [row["best_id"] for row in summary] == [2, 1]
    assert summary[0]["binding_motif"] == "NO:N@atop-Cu(1)"
    assert summary[0]["min_energy_eV"] == -12.5
    assert summary[1]["binding_motif"] == "NO:unbound"

    assert _main([str(db_path), "--top", "2"]) == 0
    assert "NO:N@atop-Cu(1)" in capsys.readouterr().out
