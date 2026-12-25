"""Check the website's simulator against the original solver in Workspace/commands.py."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from OpticSimProj import simulator
from OpticSimProj.Workspace import commands

SIZE = 12
R = 10e-6
BASE = dict(
    inner_radius=1e-6, outer_radius=R, n1=3.5, n2=1.0, number_of_modes=SIZE,
    glass_index=1.4949, glass_cladding_index=1.4533, glass_size=1.8e-6,
    glass_distance=2e-7, wavelength=950e-9, taper_angle=20, n_ar=1.9,
    thickness_of_ar_coating=1.2e-7,
)


def run(structure, **changes):
    args = {**BASE, "return_image": False, **changes}
    return simulator.simulate_optical_structure(structure, **args)["efficiency"]


def stack(structure):
    keys = ("inner_radius", "n1", "n2", "taper_angle", "n_ar", "thickness_of_ar_coating",
            "glass_distance", "glass_index", "glass_cladding_index", "glass_size")
    return simulator.build_stack(structure, **{key: BASE[key] for key in keys})


def original_solver(n1list, n2list, Rvalues, hlist, k):
    """getEffectivity from Workspace/Finaldata.py, without its on-disk cache."""
    start = np.zeros(SIZE)
    start[0] = 1
    k_ml = commands.k_mlFind(SIZE, R)
    N_lm = commands.N_lmmatrix(SIZE, k_ml, R)
    bclist = []
    for n1, n2, rWG in zip(n1list, n2list, Rvalues):
        beta, c = commands.getabetaclist(0, SIZE, n1, n2, rWG, R, k_ml, N_lm, k)
        bclist.append([commands.sqrtbeta(beta), c])
    P = commands.getpropagationmatrices(bclist, hlist)
    T, Rf, bT, bR = commands.get_T_R_list(bclist)
    ST, SR, _, SRrev = commands.getSTSR1_Q(P, T, Rf, bT, bR)
    a_q = ST[-1] @ P[0] @ start
    efficiency = abs(a_q[0])**2 * simulator.Pcalc(bclist[-1]) / simulator.Pcalc(bclist[0])
    _, _, _, SRrev2 = commands.getSTSR1_Q(P[::-1], bT[::-1], bR[::-1], T[::-1], Rf[::-1])
    a, b = commands.ABlist(P, SR, ST, SRrev2[::-1], start, SRrev)
    field = commands.xzgraph(100, a, b, 0, bclist, k_ml, R, hlist, SIZE, R)
    return efficiency, field


@pytest.mark.parametrize("structure", ["flat", "ar_coating", "taper"])
def test_matches_original_solver(structure):
    n1list, n2list, Rvalues, hlist = stack(structure)
    k = 2*np.pi/BASE["wavelength"]
    expected, expected_field = original_solver(n1list, n2list, Rvalues, hlist, k)
    efficiency, solution = simulator.solve_stack(n1list, n2list, Rvalues, hlist, R, SIZE, k)
    assert efficiency == pytest.approx(expected, rel=1e-8)
    field = simulator.field_distribution(100, solution, hlist, R)
    assert np.allclose(field, expected_field, rtol=1e-6, atol=1e-8*abs(expected_field).max())


def test_ar_coating_thickness_matters():
    assert run("ar_coating", thickness_of_ar_coating=0) != pytest.approx(
        run("ar_coating", thickness_of_ar_coating=1.2e-7), rel=1e-3)


def test_zero_thickness_coating_is_flat():
    assert run("ar_coating", thickness_of_ar_coating=0) == pytest.approx(run("flat"), rel=1e-6)


@pytest.mark.parametrize("structure", ["flat", "ar_coating", "taper"])
def test_glass_distance_matters(structure):
    assert run(structure, glass_distance=1e-9) != pytest.approx(
        run(structure, glass_distance=3e-7), rel=1e-3)


@pytest.mark.parametrize("structure", ["flat", "ar_coating", "taper"])
def test_image(structure):
    result = simulator.simulate_optical_structure(structure, **BASE)
    assert result["heatmap"].startswith("data:image/png;base64,")
    assert 0 < result["efficiency"] <= 100


@pytest.mark.parametrize("structure", ["flat", "ar_coating", "taper"])
def test_drawn_lengths_do_not_change_the_efficiency(structure, monkeypatch):
    def efficiency():
        return simulator.simulate_optical_structure(
            structure, outer_radius=10e-6, number_of_modes=30, taper_angle=10, n_ar=1.9,
            thickness_of_ar_coating=1.2e-7, inner_radius=1e-6, n1=3.5, return_image=False
        )["efficiency"]
    longer = efficiency()
    monkeypatch.setattr(simulator, "LEAD_IN", 0)
    assert efficiency() == pytest.approx(longer, rel=1e-6)
