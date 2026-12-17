from pathlib import Path

from ase import Atoms
import pytest

from cats.orca.tddft.ct import extract_state_transition_vectors, get_ct_info, pick_iroot
from cats.working_directory.tddft_active_learning_workflow import (
    IROOT_FOLLOWUP_SCORE_WEIGHTS,
    _effective_iroot_weights,
    build_fragments,
)


_SAMPLE_ORCA_OUT = """\
Program Version 6.1.1

STATE  1:  E=   0.088200 au      2.400 eV   19357.0 cm**-1
    49a -> 50a  :     0.950000 (c= 0.974679)

STATE  2:  E=   0.095500 au      2.599 eV   20960.0 cm**-1
    48a -> 51a  :     0.900000 (c= 0.948683)

ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS
--------------------------------------------------------------------------------
State   Energy    Wavelength   fosc         T2        TX        TY        TZ
        (cm-1)      (nm)                 (au**2)     (au)      (au)      (au)
--------------------------------------------------------------------------------
  0-1A -> 1-1A   2.400   19357.0   516.6   0.025000000   0.4200   0.1000   0.2000   0.3000
  0-1A -> 2-1A   2.599   20960.0   477.1   0.000100000   0.0020   0.0100   0.0100   0.0100
ABSORPTION SPECTRUM VIA TRANSITION VELOCITY DIPOLE MOMENTS
"""


def test_build_fragments_single_fragment_allow_empty():
    cluster = Atoms("Au2Cu2", positions=[[0, 0, 0], [2.7, 0, 0], [0, 2.7, 0], [2.7, 2.7, 0]])
    assert build_fragments(cluster, allow_empty=True) == {}
    with pytest.raises(ValueError, match="No non-cluster atoms"):
        build_fragments(cluster)


def test_single_fragment_get_ct_info_and_nto_pick_iroot(tmp_path: Path):
    orca_out = tmp_path / "orca.out"
    orca_out.write_text(_SAMPLE_ORCA_OUT, encoding="utf-8")

    df = get_ct_info(tmp_path, {}, min_oscillator_strength=5.0e-4, keep_states={2})
    assert list(df["state"]) == [1, 2]

    vectors = extract_state_transition_vectors(orca_out)
    weights = _effective_iroot_weights(IROOT_FOLLOWUP_SCORE_WEIGHTS, {})
    assert weights["ct"] == 0.0

    choice, scored = pick_iroot(
        df,
        target_wavelength_nm=520.0,
        previous_state=1,
        score_weights=weights,
        wavelength_sigma_nm=20.0,
        similarity_sigma_nm=15.0,
        similarity_sigma_ct=0.40,
        min_ct_similarity=0.0,
        state_vectors=vectors,
    )
    assert choice is not None
    assert choice.state == 1
    assert {c.state for c in scored} == {1, 2}


def test_parse_absorption_df_wavenumbers_cm_fallback(tmp_path: Path):
    orca_out = tmp_path / "orca.out"
    # Omit wavelength column match (e.g. ORCA 5 table without nm or shifted nm) so wavenumbers_cm fallback runs.
    orca_out.write_text(
        "Program Version 5.0.4\n"
        "ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS\n"
        "  1   20000.0   0.000   0.0500\n"
        "ABSORPTION SPECTRUM VIA TRANSITION VELOCITY DIPOLE MOMENTS\n",
        encoding="utf-8",
    )
    df = get_ct_info(tmp_path, {}, min_oscillator_strength=5.0e-4)
    assert list(df["state"]) == [1]
    assert pytest.approx(df.iloc[0]["nm"], rel=1e-6) == 500.0
