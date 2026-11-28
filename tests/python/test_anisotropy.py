# SPDX-License-Identifier: LGPL-2.1-or-later
"""Orthotropic and anisotropic elasticity, material axes, and Hill creep and plasticity."""

from __future__ import annotations

import dualmesh
import numpy
import pytest
from dualmesh._core import InputError

size = 1e-3
E = [140e9, 10e9, 12e9]
Poisson_ratios = [0.3, 0.25, 0.45]
G = [5e9, 6e9, 3.5e9]


far, middle = f"{size * (1 - 1e-9)} m", f"{size / 2} m"
orthotropic = {
    "Young_modulus": [f"{value} Pa" for value in E],
    "Poisson_ratio": Poisson_ratios,
    "shear_modulus": [f"{value} Pa" for value in G],
}
sides = ("left", "right", "bottom", "top", "back", "front")
hardening = "[250 MPa] + [1 GPa]*equivalent_plastic_strain"


def cube(orientation=None, **properties):
    """The cube of side 1 mm on one cell, of the given material and material axes."""
    body = dualmesh.Problem({"mesh": {"box": {"size": [f"{size} m"] * 3, "cells": [1, 1, 1]}}})
    if orientation is None:
        body.physics("solid_mechanics")
    else:
        body.physics("solid_mechanics", orientation=orientation)
    body.properties(**properties)
    return body


def uniaxial(body, axis, stress):
    """Rollers on the three faces at 0, a traction along `axis` on the opposite face, and the
    displacements along x, y and z sampled 1e-9 inside the far faces."""
    body.boundary_conditions("left", displacement_x="0 m")
    body.boundary_conditions("bottom", displacement_y="0 m")
    body.boundary_conditions("back", displacement_z="0 m")
    face = {"x": "right", "y": "top", "z": "front"}[axis]
    traction = ["0 Pa"] * 3
    traction["xyz".index(axis)] = f"{stress} Pa"
    body.boundary_conditions(face, traction=traction)
    body.postprocessors("far_x", value="displacement_x", point=[far, middle, middle])
    body.postprocessors("far_y", value="displacement_y", point=[middle, far, middle])
    body.postprocessors("far_z", value="displacement_z", point=[middle, middle, far])
    return body


def strains(solution):
    """The strains along x, y and z of a uniaxial cube."""
    return numpy.array([solution.postprocessor(f"far_{c}")[-1] for c in "xyz"]) / size


@pytest.mark.parametrize("axis, column", [("x", 0), ("y", 1), ("z", 2)])
def test_an_orthotropic_cube_has_the_compliance_of_its_axes(axis, column):
    """Uniaxial stress along each material axis: the strains are the column of the compliance,
    eps_i = S_ij sigma, with S_12 = -nu12/E1, S_13 = -nu13/E1, S_23 = -nu23/E2."""
    S = numpy.array(
        [
            [1 / E[0], -Poisson_ratios[0] / E[0], -Poisson_ratios[1] / E[0]],
            [-Poisson_ratios[0] / E[0], 1 / E[1], -Poisson_ratios[2] / E[1]],
            [-Poisson_ratios[1] / E[0], -Poisson_ratios[2] / E[1], 1 / E[2]],
        ]
    )
    solution = uniaxial(cube(**orthotropic), axis, 50e6).solve(report="none")
    assert strains(solution) == pytest.approx(50e6 * S[:, column], rel=1e-8)


def rotated_tensor_stiffness(C, R):
    """C_ijkl = R_ip R_jq R_kr R_ls C_pqrs, from the 6 x 6 matrix, as 4th-order tensors."""
    pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    index = numpy.zeros((3, 3), dtype=int)
    for position, (i, j) in enumerate(pairs):
        index[i, j] = index[j, i] = position
    tensor = numpy.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for m in range(3):
                    tensor[i, j, k, m] = C[index[i, j], index[k, m]]
    return numpy.einsum("ip,jq,kr,ls,pqrs->ijkl", R, R, R, R, tensor)


def test_orientation_rotate_the_stiffness_as_a_fourth_order_tensor():
    """A homogeneous strain imposed on every face: the stress is C_ijkl eps_kl with the tensor
    of the material axes rotated to the global ones, computed here independently."""
    a1, a2 = numpy.array([1.0, 2.0, 0.5]), numpy.array([-2.0, 1.0, 0.3])
    body = cube(orientation=[a1.tolist(), a2.tolist()], **orthotropic)
    strain = numpy.array([[1e-4, 3e-5, -2e-5], [3e-5, -5e-5, 4e-5], [-2e-5, 4e-5, 2e-4]])
    for side in sides:
        body.boundary_conditions(
            side,
            **{
                f"displacement_{c}": " + ".join(
                    f"{float(strain[i, j])!r}*{d}" for j, d in enumerate("xyz")
                )
                for i, c in enumerate("xyz")
            },
        )
    names = ["xx", "yy", "zz", "yz", "xz", "xy"]
    for name in names:
        body.postprocessors(name, value=f"stress_{name}", point=[middle] * 3)
    solution = body.solve(report="none")
    # The local stiffness, rotated as a tensor.
    S = numpy.zeros((6, 6))
    S[0, 0], S[1, 1], S[2, 2] = 1 / E[0], 1 / E[1], 1 / E[2]
    S[0, 1] = S[1, 0] = -Poisson_ratios[0] / E[0]
    S[0, 2] = S[2, 0] = -Poisson_ratios[1] / E[0]
    S[1, 2] = S[2, 1] = -Poisson_ratios[2] / E[1]
    S[3, 3], S[4, 4], S[5, 5] = 1 / G[2], 1 / G[1], 1 / G[0]
    e1 = a1 / numpy.linalg.norm(a1)
    e2 = a2 - (a2 @ e1) * e1
    e2 /= numpy.linalg.norm(e2)
    R = numpy.column_stack([e1, e2, numpy.cross(e1, e2)])
    C = rotated_tensor_stiffness(numpy.linalg.inv(S), R)
    expected = numpy.einsum("ijkl,kl->ij", C, strain)
    stress = [solution.postprocessor(name)[-1] for name in names]
    Voigt_pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    assert stress == pytest.approx(
        [expected[i, j] for i, j in Voigt_pairs], rel=1e-8, abs=1e-6 * numpy.abs(expected).max()
    )


def test_an_isotropic_stiffness_matrix_is_the_isotropic_material():
    """The 6 x 6 stiffness of E and nu, given as a stiffness, and von Mises given as Hill's F =
    G = H = 1/2, L = M = N = 3/2: the plastic cube is the same to round-off."""
    E_v, nu = 200e9, 0.3
    lam, mu = E_v * nu / ((1 + nu) * (1 - 2 * nu)), E_v / (2 * (1 + nu))
    C = numpy.zeros((6, 6))
    C[:3, :3] = lam
    C[range(3), range(3)] += 2 * mu
    C[range(3, 6), range(3, 6)] = mu
    isotropic = {"Young_modulus": f"{E_v} Pa", "Poisson_ratio": nu, "yield_stress": hardening}
    results = []
    for material in (
        isotropic,
        {"elastic_stiffness": C.tolist(), "yield_stress": hardening},
        {**isotropic, "Hill_coefficients": [0.5, 0.5, 0.5, 1.5, 1.5, 1.5]},
    ):
        results.append(strains(uniaxial(cube(**material), "z", 300e6).solve(report="none")))
    assert results[0][2] == pytest.approx(300e6 / E_v + 0.05, rel=1e-8)
    for other in results[1:]:
        assert other == pytest.approx(results[0], rel=1e-8)


def test_hill_plasticity_yields_at_the_stress_of_its_coefficients():
    """Along axis 3, Hill's equivalent stress is sqrt(F + G) sigma, and the plastic strain along
    it is p sqrt(F + G): with sigma_y = 250 MPa + 1 GPa p, eps = sigma/E + p sqrt(F + G)."""
    F, G_h, H = 0.3, 0.9, 0.5
    sigma = 300e6
    body = cube(
        Young_modulus="200 GPa",
        Poisson_ratio=0.3,
        yield_stress=hardening,
        Hill_coefficients=[F, G_h, H, 1.5, 1.5, 1.5],
    )
    strain = strains(uniaxial(body, "z", sigma).solve(report="none"))
    root = numpy.sqrt(F + G_h)
    plastic = (root * sigma - 250e6) / 1e9
    assert strain[2] == pytest.approx(sigma / 200e9 + plastic * root, rel=1e-8)
    # The lateral plastic strains follow the normal P sigma / q: -G and -F over sqrt(F + G).
    assert strain[0] == pytest.approx(-0.3 * sigma / 200e9 - plastic * G_h / root, rel=1e-8)


# Hill's F, G, H, L, M, N, all different, with linear hardening on an isotropic elastic cube.
Hill = [0.3, 0.9, 0.5, 1.2, 2.0, 0.9]
mu = 200e9 / (2 * (1 + 0.3))


# The tests of simple shear read the equivalent plastic strain, which the results of the input
# do not hold, so they build the cube on the engine.
def engine_cube(**solid):
    mesh = dualmesh.generate_box_mesh(0, size, 0, size, 0, size, 1, 1, 1)
    problem = dualmesh.engine.Problem(mesh)
    body = problem.add_physics("solid_mechanics", **solid)
    return problem, body


def engine_uniaxial(problem, body, axis, stress):
    """Rollers on the three faces at 0 and a traction along `axis` on the opposite face."""
    for name, side in (
        ("displacement_x", "left"),
        ("displacement_y", "bottom"),
        ("displacement_z", "back"),
    ):
        body.add_boundary_condition(f"{name} = 0", boundary=side)
    face = {"x": "right", "y": "top", "z": "front"}[axis]
    traction = {"x": [stress, 0, 0], "y": [0, stress, 0], "z": [0, 0, stress]}[axis]
    body.add_boundary_condition(f"traction = {traction}", boundary=face)


def engine_strains(problem):
    edge = size * (1 - 1e-9)
    return (
        numpy.array(
            [
                problem.sample("displacement_x", [[edge, size / 2, size / 2]])[0],
                problem.sample("displacement_y", [[size / 2, edge, size / 2]])[0],
                problem.sample("displacement_z", [[size / 2, size / 2, edge]])[0],
            ]
        )
        / size
    )


def hill_cube(hill, **solid):
    return engine_cube(
        Young_modulus=200e9,
        Poisson_ratio=0.3,
        plasticity={
            "yield_stress": "250e6 + 1e9*equivalent_plastic_strain",
            "Hill_coefficients": hill,
        },
        **solid,
    )


def uniaxial_x_strains(F, G_h, H, sigma):
    """The strains of uniaxial stress sigma along x for Hill's F, G, H in the global axes."""
    root = numpy.sqrt(G_h + H)
    plastic = (root * sigma - 250e6) / 1e9
    elastic = sigma / 200e9
    return numpy.array(
        [
            elastic + plastic * root,
            -0.3 * elastic - plastic * H / root,
            -0.3 * elastic - plastic * G_h / root,
        ]
    )


def simple_shear(problem, body, plane, shear):
    """Every face displaced as the simple shear u_i = shear x_j of the plane (i, j)."""
    i, j = plane
    conditions = [
        f"displacement_{a} = {shear!r}*{'xyz'[j]}" if k == i else f"displacement_{a} = 0"
        for k, a in enumerate("xyz")
    ]
    body.add_boundary_condition(conditions, boundary=list(problem.mesh.sideset_names()))


def shear_response(coefficient, shear):
    """The shear stress and the equivalent plastic strain of simple shear for the Hill
    coefficient of its plane."""
    root = numpy.sqrt(2 * coefficient)
    plastic = (root * mu * shear - 250e6) / (1e9 + mu * root**2)
    return mu * (shear - root * plastic), plastic


def test_hill_plasticity_along_x_yields_at_the_stress_of_G_and_H():
    """Uniaxial stress sigma along x, with F, G and H all different.  In the scale of the code,
    where F = G = H = 1/2 and L = M = N = 3/2 is von Mises, Hill's equivalent stress is q^2 =
    F (s_yy - s_zz)^2 + G (s_zz - s_xx)^2 + H (s_xx - s_yy)^2 + 2 L s_yz^2 + 2 M s_xz^2 +
    2 N s_xy^2 (Hill 1948, Proc. R. Soc. A 193, 281).  Along x, q = sqrt(G + H) sigma, so the
    material yields at sigma_y / sqrt(G + H).  The plastic strain p dq/dsigma has the components
    sqrt(G + H), -H / sqrt(G + H) and -G / sqrt(G + H) along x, y and z, and with sigma_y =
    250 MPa + 1 GPa p the yield q = sigma_y gives p = (sqrt(G + H) sigma - 250 MPa) / 1 GPa.
    Each strain is the elastic one plus its plastic part."""
    F, G_h, H = Hill[:3]
    body = cube(
        Young_modulus="200 GPa", Poisson_ratio=0.3, yield_stress=hardening, Hill_coefficients=Hill
    )
    solution = uniaxial(body, "x", 300e6).solve(report="none")
    assert strains(solution) == pytest.approx(uniaxial_x_strains(F, G_h, H, 300e6), rel=1e-8)


@pytest.mark.parametrize(
    "plane, voigt", [((1, 2), 3), ((0, 2), 4), ((0, 1), 5)], ids=["yz_L", "xz_M", "xy_N"]
)
def test_hill_plasticity_yields_in_shear_at_the_stress_of_L_M_and_N(plane, voigt):
    """Simple shear gamma = 1e-2 in the plane of the Hill coefficient c (L for yz, M for xz, N
    for xy): the stress is the shear tau alone, and Hill's equivalent stress of the previous test
    is q = sqrt(2 c) tau, so the shear yield stress is sigma_y / sqrt(2 c) (sigma_y / sqrt(3)
    for von Mises).  The plastic engineering shear is p dq/dtau = sqrt(2 c) p, so tau =
    mu (gamma - sqrt(2 c) p), with mu the shear modulus, and the yield sqrt(2 c) tau =
    250 MPa + h p, h = 1 GPa, gives p = (sqrt(2 c) mu gamma - 250 MPa) / (h + 2 c mu)."""
    problem, body = hill_cube(Hill)
    simple_shear(problem, body, plane, 1e-2)
    problem.solve(report="none")
    tau, plastic = shear_response(Hill[voigt], 1e-2)
    expected = numpy.zeros(6)
    expected[voigt] = tau
    assert problem.property_at_centroids("stress")[0] == pytest.approx(expected, abs=1e-8 * tau)
    assert problem.property_at_centroids("equivalent_plastic_strain")[0][0] == pytest.approx(
        plastic, rel=1e-8
    )


def test_the_orientation_turns_the_hill_coefficients_with_the_material_axes():
    """The material axes turned by 90 degrees about z, axis 1 along y and axis 2 along -x: the
    material stresses are s_11 = s_yy, s_22 = s_xx, s_33 = s_zz, s_23 = -s_xz, s_13 = s_yz and
    s_12 = -s_xy, so Hill's q of F, G, H, L, M, N in the material axes is the q of G, F, H, M,
    L, N in the global ones.  Uniaxial stress along x then has the strains of the previous
    uniaxial test with F and G swapped, and yields at sigma_y / sqrt(F + H), and simple shear in
    xz yields at the stress of L instead of M."""
    F, G_h, H, L = Hill[:4]
    turned = dict(orientation=[[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    problem, body = hill_cube(Hill, **turned)
    engine_uniaxial(problem, body, "x", 300e6)
    problem.solve(report="none")
    assert engine_strains(problem) == pytest.approx(uniaxial_x_strains(G_h, F, H, 300e6), rel=1e-8)
    problem, body = hill_cube(Hill, **turned)
    simple_shear(problem, body, (0, 2), 1e-2)
    problem.solve(report="none")
    tau, plastic = shear_response(L, 1e-2)
    assert problem.property_at_centroids("stress")[0][4] == pytest.approx(tau, rel=1e-8)
    assert problem.property_at_centroids("equivalent_plastic_strain")[0][0] == pytest.approx(
        plastic, rel=1e-8
    )


def test_hill_creep_flows_along_its_normal():
    """Constant uniaxial stress along axis 3 with Hill creep at A q^n: the axial creep strain is
    A q^n sqrt(F + G) t, q = sqrt(F + G) sigma."""
    F, G_h, H = 0.4, 0.8, 0.5
    A, n, sigma = 1e-30, 3.0, 50e6
    body = cube(
        Young_modulus="200 GPa",
        Poisson_ratio=0.3,
        creep_rate=f"[{A!r} 1/s]*(von_Mises_stress/[1 Pa])^{n!r}",
        Hill_coefficients=[F, G_h, H, 1.5, 1.5, 1.5],
    )
    body.physics("solid_mechanics", inertia="neglected")
    body.time(end_time="1e6 s", time_step="2.5e5 s")
    solution = uniaxial(body, "z", sigma).solve(report="none")
    root = numpy.sqrt(F + G_h)
    expected = sigma / 200e9 + A * (root * sigma) ** n * root * 1e6
    assert strains(solution)[2] == pytest.approx(expected, rel=1e-8)


def test_the_input_of_anisotropy_is_checked():
    with pytest.raises(InputError, match="not a stable material"):
        engine_cube(Young_modulus=E, Poisson_ratio=[0.9, 0.9, 0.9], shear_modulus=G)[0].initialize()
    with pytest.raises(InputError, match="three numbers each"):
        engine_cube(Young_modulus=E, Poisson_ratio=0.3, shear_modulus=G)[0].initialize()
    with pytest.raises(InputError, match="anisotropy act on the continua"):
        mesh = dualmesh.generate_line_mesh(start=0.0, end=1.0, num_elements=2)
        dualmesh.engine.Problem(mesh).add_physics(
            "solid_mechanics",
            formulation="beam",
            Young_modulus=E,
            Poisson_ratio=Poisson_ratios,
            shear_modulus=G,
            cross_section={"width": 0.1, "height": 0.1},
        )


def test_a_fully_anisotropic_plate_in_plane_stress_has_the_compliance_of_the_material():
    """Plane stress sets sigma_zz = sigma_yz = sigma_xz = 0, so a uniform sigma_xx gives the
    in-plane strains of the full compliance S = C^-1: eps_xx = S_11 sigma, eps_yy = S_21 sigma and
    gamma_xy = S_61 sigma, also for a stiffness that couples the out-of-plane shears to zz.  The
    displacement u = (eps_xx x, eps_yy y + gamma_xy x) is linear, so the elements hold it."""
    rng = numpy.random.default_rng(3)
    A = rng.normal(size=(6, 6))
    C = (A @ A.T + 6.0 * numpy.eye(6)) * 1e10
    assert abs(C[2, 3]) > 1e8 and abs(C[2, 4]) > 1e8
    S = numpy.linalg.inv(C)
    sigma = 50e6
    plate = dualmesh.Problem({"mesh": {"rectangle": {"size": [f"{size} m"] * 2, "cells": [2, 2]}}})
    plate.physics("solid_mechanics", formulation="plane_stress")
    plate.properties(elastic_stiffness=C.tolist())
    plate.boundary_conditions("left", displacement_x="0 m")
    # The plate is held against its rigid motion along y at one corner.
    plate.boundary_conditions("corner", point=["0 m", "0 m"], displacement_y="0 m")
    plate.boundary_conditions("right", traction=[f"{sigma} Pa", "0 Pa"])
    far = size * (1 - 1e-9)
    for name, component, point in (
        ("stretch", "displacement_x", (far, size / 2)),
        ("lateral", "displacement_y", (0.0, far)),
        ("shear", "displacement_y", (far, 0.0)),
    ):
        plate.postprocessors(name, value=component, point=[f"{c!r} m" for c in point])
    solution = plate.solve(report="none")
    stretch, lateral, shear = (
        solution.postprocessor(name)[-1] / far for name in ("stretch", "lateral", "shear")
    )
    assert [stretch, lateral, shear] == pytest.approx(
        [S[0, 0] * sigma, S[1, 0] * sigma, S[5, 0] * sigma], rel=1e-8
    )
