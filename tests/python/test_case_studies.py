# SPDX-License-Identifier: LGPL-2.1-or-later
"""The studies, the functions of your own and the options of the flow, the heat and the time steps
of the input tree, each against the closed form or the answer of the engine-level test of the same
problem: the Euler loads of a pinned column (test_buckling), the eigenvalues of the Laplacian
(test_eigenvalue_study), the sensitivities of conduction and of a model against the difference of
two solves (test_adjoint), the time schemes and the step controls of a cooling slab and of a
radiating wall (test_time_stepping), the penalty formulation (test_fluids), the start of a transient
flow (test_start_projection), a conductivity that a function gives and a model whose diffusivity
a function gives (test_general_form), each with its Kirchhoff transform. Each key that does not
apply is refused at its path."""

from __future__ import annotations

import dualmesh
import numpy
import pytest
from dualmesh._core import InputError

# Buckling


E, B, H, L, P = 200e9, 0.02, 0.01, 1.0, 1000.0


def pinned_column(theory: str, cells: int, end_force: float = -P):
    """The column of test_buckling: a beam pinned at both ends, held along its axis at the left,
    and pressed by the force end_force at the right."""
    column = dualmesh.Problem({"mesh": {"segment": {"length": f"{L} m", "cells": cells}}})
    column.physics(
        "solid_mechanics",
        formulation="beam",
        theory=theory,
        kinematics="von_Karman",
        cross_section={"width": f"{B} m", "height": f"{H} m"},
    )
    column.properties(Young_modulus=f"{E} Pa", Poisson_ratio=0.3)
    column.boundary_conditions("left", displacement_x="0 m", displacement_z="0 m")
    column.boundary_conditions("right", displacement_z="0 m")
    column.loads(point_loads=[{"point": [f"{L} m"], "force": [f"{end_force} N", "0 N"]}])
    return column


@pytest.mark.parametrize("theory", ["Euler-Bernoulli", "Timoshenko"])
def test_a_pinned_column_buckles_at_the_Euler_load(theory):
    """test_buckling: P_k = k^2 pi^2 E I / L^2, and P_k / (1 + P_k / (kappa G A)) for
    Timoshenko with kappa = 5/6. The load factors converge at second order in the cell size,
    and the fields are those of the steady solve, the shortening P L / (E A) of the column."""
    second_moment_of_area = B * H**3 / 12
    loads = numpy.pi**2 * E * second_moment_of_area / L**2 * numpy.array([1.0, 4.0])
    if theory == "Timoshenko":
        shear = 5.0 / 6.0 * E / (2 * 1.3) * B * H
        loads = loads / (1 + loads / shear)
    exact = loads / P
    errors = []
    for cells in (16, 32):
        column = pinned_column(theory, cells)
        column.buckling(count=2)
        solution = column.solve(report="none")
        assert solution.load_factors == pytest.approx(exact, rel=0.02)
        errors.append(abs(solution.load_factors[0] - exact[0]))
        shortening = solution.field("displacement")[:, 0].min()
        assert shortening == pytest.approx(-P * L / (E * B * H), rel=1e-6)
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.1)
    with pytest.raises(InputError, match="load factors"):
        _ = solution.eigenvalues


def test_a_buckling_study_needs_the_nonlinear_kinematics_of_its_solid():
    column = pinned_column("Euler-Bernoulli", 4)
    column.physics(
        "solid_mechanics",
        formulation="beam",
        cross_section={"width": f"{B} m", "height": f"{H} m"},
    )
    with pytest.raises(InputError, match=r"^buckling: .*kinematics: von_Karman, and it has small"):
        column.buckling(count=1)
    plate = dualmesh.Problem({"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [2, 2]}}})
    plate.physics("solid_mechanics", formulation="plane_strain")
    with pytest.raises(InputError, match=r"^buckling: .*kinematics: finite"):
        plate.buckling()
    rod = dualmesh.Problem({"mesh": {"segment": {"length": "1 m", "cells": 4}}})
    rod.physics("heat_conduction")
    with pytest.raises(InputError, match=r"^buckling: .*solid_mechanics, which the problem"):
        rod.buckling()
    with pytest.raises(InputError, match=r"^buckling\.count: expects an integer of at least 1"):
        pinned_column("Euler-Bernoulli", 4).buckling(count=0)


def test_a_problem_takes_one_study():
    column = pinned_column("Euler-Bernoulli", 4)
    column.buckling(count=1)
    for study, values in (
        ("time", {"end_time": "1 s", "time_step": "0.1 s"}),
        ("eigenvalues", {"count": 1}),
    ):
        with pytest.raises(InputError, match=rf"^{study}: a problem takes one study"):
            getattr(column, study)(**values)
    with pytest.raises(InputError, match=r"^sensitivities: a problem takes one study"):
        column.sensitivities(objective="stored", parameters=["Young_modulus"])


# Eigenvalues


def test_the_Laplacian_eigenvalues_are_found_to_the_tolerance_of_the_iteration():
    """test_eigenvalue_study: the storage and the flux -D grad(c) of a model on the unit square,
    held at zero on its sides, have the eigenvalues D pi^2 (m^2 + n^2), 2, 5, 5 and 8 times D
    pi^2, within the error lambda h^2 / 8 of linear elements, and the double one twice."""
    square = dualmesh.Problem({"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [32, 32]}}})
    square.models(
        "diffusion",
        unknown={"solute": {"unit": "mol/m^3"}},
        storage="solute",
        flux="-[1 m^2/s]*grad(solute)",
    )
    for side in ("left", "right", "bottom", "top"):
        square.boundary_conditions(side, solute="0 mol/m^3")
    square.eigenvalues(count=4, relative_tolerance=1e-12)
    values = numpy.sort(numpy.real(square.solve(report="none").eigenvalues))
    exact = numpy.pi**2 * numpy.array([2.0, 5.0, 5.0, 8.0])
    assert numpy.all(numpy.abs(values - exact) < exact * (1.0 / 32) ** 2 / 8 * exact)
    assert values[1] == pytest.approx(values[2], rel=1e-8)
    with pytest.raises(InputError, match=r"^eigenvalues\.relative_tolerance: expects a number"):
        square.eigenvalues(count=4, relative_tolerance=0)


def test_the_tolerance_of_an_eigenvalue_study_reaches_the_iteration(monkeypatch):
    """The relative_tolerance of the section is the tolerance of the Arnoldi iteration, and a
    section without it takes the iteration's own."""
    received = []
    solve = dualmesh.engine.Problem.solve_eigenvalue

    def recording(self, *arguments, **options):
        received.append(options.get("relative_tolerance"))
        return solve(self, *arguments, **options)

    monkeypatch.setattr(dualmesh.engine.Problem, "solve_eigenvalue", recording)
    square = dualmesh.Problem({"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [8, 8]}}})
    square.models(
        "diffusion",
        unknown={"solute": {"unit": "mol/m^3"}},
        storage="solute",
        flux="-[1 m^2/s]*grad(solute)",
    )
    for side in ("left", "right", "bottom", "top"):
        square.boundary_conditions(side, solute="0 mol/m^3")
    square.eigenvalues(count=2, relative_tolerance=1e-4)
    square.solve(report="none")
    square.eigenvalues(count=2)
    square.solve(report="none")
    assert received == [1e-4, None]


# Sensitivities


def heated_square(conductivity: float = 2.0, source: float = 6.0):
    """test_adjoint: conduction on the unit square with the source q and the conductivity k, held
    at 0 K on the left and at 0.5 K on the right, and the integral of its temperature."""
    square = dualmesh.Problem({"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [12, 12]}}})
    square.physics("heat_conduction")
    square.properties(thermal_conductivity=conductivity, volumetric_heat_source=source)
    square.boundary_conditions("left", temperature="0 K")
    square.boundary_conditions("right", temperature="0.5 K")
    square.postprocessors("stored", integral="temperature")
    return square


def central_difference(build, value: float) -> float:
    """The derivative of the objective of build(value), its stored postprocessor, by the
    central difference of two solves, the definition that the adjoint is checked against."""
    step = 1e-6 * max(1.0, abs(value))
    plus = build(value + step).solve(report="none").postprocessor("stored")[-1]
    minus = build(value - step).solve(report="none").postprocessor("stored")[-1]
    return (plus - minus) / (2 * step)


def agree(derivative: float, reference: float) -> bool:
    return abs(derivative - reference) <= 1e-5 * max(1.0, abs(reference))


def test_the_sensitivities_of_conduction_match_the_solves():
    square = heated_square()
    square.sensitivities(
        objective="stored", parameters=["thermal_conductivity", "volumetric_heat_source"]
    )
    solution = square.solve(report="none")
    derivatives = solution.sensitivities
    assert agree(
        derivatives["thermal_conductivity"],
        central_difference(lambda k: heated_square(conductivity=k), 2.0),
    )
    assert agree(
        derivatives["volumetric_heat_source"],
        central_difference(lambda q: heated_square(source=q), 6.0),
    )
    # The derivatives come after the steady solve, whose postprocessors the results hold.
    assert solution.postprocessor("stored")[-1] == pytest.approx(
        heated_square().solve(report="none").postprocessor("stored")[-1], rel=1e-12
    )


def diffusing_bar(diffusivity: float = 1e-3, production: float = 2.0):
    """A model on a bar of 1 m, the steady diffusion of a concentration with the flux -D grad(c)
    and the production s, held at zero at its ends, with the integral of the concentration."""
    bar = dualmesh.Problem({"mesh": {"segment": {"length": "1 m", "cells": 20}}})
    bar.models(
        "diffusion",
        unknown={"solute": {"unit": "mol/m^3"}},
        flux="-diffusivity*grad(solute)",
        source="production",
    )
    bar.properties(
        diffusivity=diffusivity,
        production={"unit": "mol/(m^3*s)", "value": production},
    )
    bar.boundary_conditions("left", solute="0 mol/m^3")
    bar.boundary_conditions("right", solute="0 mol/m^3")
    bar.postprocessors("stored", integral="solute")
    return bar


def test_the_sensitivities_of_a_model_match_the_solves_and_the_closed_form():
    """c = s x (L - x) / (2 D) stores s L^3 / (12 D), whose derivatives are -s L^3 / (12 D^2) and
    L^3 / (12 D), which linear elements integrate exactly at the nodes (the trapezoidal error
    h^2 of the parabola aside), and the difference of two solves agrees to 1e-5."""
    bar = diffusing_bar()
    bar.sensitivities(objective="stored", parameters=["diffusivity", "production"])
    derivatives = bar.solve(report="none").sensitivities
    assert agree(
        derivatives["diffusivity"], central_difference(lambda d: diffusing_bar(diffusivity=d), 1e-3)
    )
    assert agree(
        derivatives["production"], central_difference(lambda s: diffusing_bar(production=s), 2.0)
    )
    assert derivatives["production"] == pytest.approx(1 / (12 * 1e-3), rel=1e-2)


def test_a_sensitivity_study_refuses_what_the_adjoint_does_not_differentiate():
    square = heated_square()
    with pytest.raises(InputError, match=r"^sensitivities\.objective: unknown postprocessor"):
        square.sensitivities(objective="store", parameters=["thermal_conductivity"])
    square.postprocessors("hottest", maximum="temperature")
    with pytest.raises(InputError, match=r"^sensitivities\.objective: .*not an integral"):
        square.sensitivities(objective="hottest", parameters=["thermal_conductivity"])
    with pytest.raises(InputError, match=r"^sensitivities\.parameters\[0\]: unknown property"):
        square.sensitivities(objective="stored", parameters=["density"])
    with pytest.raises(InputError, match=r"^sensitivities\.parameters: .*appears twice"):
        square.sensitivities(objective="stored", parameters=["thermal_conductivity"] * 2)
    square.properties(thermal_conductivity="2 + 0.01*temperature")
    with pytest.raises(InputError, match=r"^sensitivities\.parameters\[0\]: .*one constant value"):
        square.sensitivities(objective="stored", parameters=["thermal_conductivity"])
    plate = dualmesh.Problem({"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [2, 2]}}})
    plate.physics("solid_mechanics", formulation="plane_stress")
    plate.properties(Young_modulus="200 GPa", Poisson_ratio=0.3)
    plate.boundary_conditions("left", displacement_x="0 m", displacement_y="0 m")
    plate.boundary_conditions("right", displacement_x="1 mm")
    plate.postprocessors("stretch", integral="displacement_x")
    plate.sensitivities(objective="stretch", parameters=["Young_modulus"])
    with pytest.raises(InputError, match=r"^sensitivities\.parameters\[0\]: the physics take"):
        plate.solve(report="none")


# Time schemes and step controls


def cooling_slab(cells: int = 100):
    """test_time_stepping: dT/dt = d^2 T / dx^2 on a slab of 1 m, T = 0 at its faces, from
    T = sin(pi x), whose solution is exp(-pi^2 t) sin(pi x)."""
    slab = dualmesh.Problem({"mesh": {"segment": {"length": "1 m", "cells": cells}}})
    slab.physics("heat_conduction")
    slab.properties(thermal_conductivity=1.0, density=1.0, specific_heat_capacity=1.0)
    slab.initial_conditions(temperature="[1 K]*sin(pi*x/[1 m])")
    slab.boundary_conditions("left", temperature="0 K")
    slab.boundary_conditions("right", temperature="0 K")
    return slab


@pytest.mark.parametrize("time_scheme, order", [("backward_Euler", 1.0), ("Crank-Nicolson", 2.0)])
def test_the_time_schemes_converge_at_their_order(time_scheme, order):
    """test_time_stepping: the error in time alone, against a step of 1e-5 s, falls at the order
    of the scheme."""

    def final(time_step: float):
        slab = cooling_slab()
        slab.time(
            end_time="0.02 s",
            time_step=f"{time_step} s",
            time_scheme=time_scheme,
            step_control={"by": "fixed"},
        )
        return slab.solve(report="none").field("temperature")[:, 0]

    reference = final(1e-5)
    errors = [numpy.abs(final(step) - reference).max() for step in (0.002, 0.001, 0.0005)]
    rates = [numpy.log2(errors[i] / errors[i + 1]) for i in range(2)]
    assert min(rates) > order - 0.2
    assert max(rates) < order + 0.3


def test_a_step_that_is_too_inaccurate_is_rejected_and_retried():
    """test_time_stepping: a first step far larger than the error tolerance accepts is cut back,
    and the run ends within 1e-4 of the closed form."""
    slab = cooling_slab(cells=80)
    slab.time(
        end_time="0.1 s",
        time_step="0.05 s",
        time_scheme="Crank-Nicolson",
        step_control={"by": "error", "error_tolerance": 1e-8},
    )
    solution = slab.solve(report="none")
    assert solution.times[0] < 0.05
    x = solution.coordinates("temperature")[:, 0]
    exact = numpy.exp(-(numpy.pi**2) * 0.1) * numpy.sin(numpy.pi * x)
    assert numpy.abs(solution.field("temperature")[:, 0] - exact).max() < 1e-4


def test_a_nonlinear_step_that_will_not_converge_is_cut_back():
    """test_time_stepping: a steel wall of 5 cm at 300 K, its left face at 3000 K and its right
    face radiating with the emissivity 0.9 to 300 K. A step of 400 s does not converge in the two
    iterations that the solver allows, so the iterations control cuts it by a quarter and goes
    on to the end."""
    wall = dualmesh.Problem({"mesh": {"segment": {"length": "0.05 m", "cells": 20}}})
    wall.physics("heat_conduction")
    wall.properties(
        thermal_conductivity="20 W/(m*K)",
        density="7800 kg/m^3",
        specific_heat_capacity="460 J/(kg*K)",
    )
    wall.initial_conditions(temperature="300 K")
    wall.boundary_conditions("left", temperature="3000 K")
    wall.boundary_conditions("right", radiation={"emissivity": 0.9, "ambient_temperature": "300 K"})
    wall.time(
        end_time="400 s",
        time_step="400 s",
        time_scheme="backward_Euler",
        step_control={"by": "iterations", "cutback_factor": 0.25},
    )
    wall.solver(maximum_iterations=2)
    solution = wall.solve(report="none")
    assert solution.times[-1] == pytest.approx(400.0)
    assert len(solution.times) > 1
    temperature = solution.field("temperature")[:, 0]
    assert numpy.isfinite(temperature).all()
    assert temperature.max() == pytest.approx(3000.0, rel=1e-6)


def test_the_time_keys_that_do_not_apply_are_refused():
    slab = cooling_slab(cells=4)
    with pytest.raises(InputError, match=r"^time\.time_scheme: .*no second time derivative"):
        slab.time(end_time="1 s", time_step="0.1 s", time_scheme="Newmark")
    with pytest.raises(InputError, match=r"^time\.spectral_radius: .*generalized_alpha"):
        slab.time(end_time="1 s", time_step="0.1 s", spectral_radius=0.5)
    with pytest.raises(InputError, match=r"^time\.time_scheme: unknown value 'Crank_Nicolson'"):
        slab.time(end_time="1 s", time_step="0.1 s", time_scheme="Crank_Nicolson")
    with pytest.raises(InputError, match=r"^time\.step_control\.maximum_time_step: a fixed step"):
        slab.time(
            end_time="1 s",
            time_step="0.1 s",
            step_control={"by": "fixed", "maximum_time_step": "1 s"},
        )
    with pytest.raises(InputError, match=r"^time\.step_control: unknown key 'iteration_window'"):
        slab.time(
            end_time="1 s",
            time_step="0.1 s",
            step_control={"by": "error", "iteration_window": 2},
        )
    with pytest.raises(InputError, match=r"^time\.step_control\.minimum_time_step: the smallest"):
        slab.time(
            end_time="1 s",
            time_step="0.1 s",
            step_control={"by": "error", "minimum_time_step": "1 s", "maximum_time_step": "0.5 s"},
        )
    bar = dualmesh.Problem({"mesh": {"rectangle": {"size": ["1 m", "0.1 m"], "cells": [4, 1]}}})
    bar.physics("solid_mechanics", formulation="plane_stress")
    with pytest.raises(InputError, match=r"^time\.time_scheme: .*has inertia"):
        bar.time(end_time="1 s", time_step="0.1 s", time_scheme="Crank-Nicolson")
    bar.time(
        end_time="1 s", time_step="0.1 s", time_scheme="generalized_alpha", spectral_radius=0.5
    )


def test_the_solver_keys_take_their_choices():
    slab = cooling_slab(cells=4)
    with pytest.raises(InputError, match=r"^solver\.nonlinear_solver: unknown value 'newton'"):
        slab.solver(nonlinear_solver="newton")
    with pytest.raises(InputError, match=r"^solver\.relaxation: .*below 1"):
        slab.solver(relaxation=1.0)
    with pytest.raises(InputError, match=r"^solver\.relaxation: .*backtracking"):
        slab.solver(relaxation=0.5, line_search="backtracking")
    with pytest.raises(InputError, match=r"^solver\.error_on_divergence: expects true or false"):
        slab.solver(error_on_divergence="yes")


# Flows


def driven_channel(**options):
    """test_projection and test_fluids: a channel of 2 m by 1 m, periodic along x, between walls,
    driven by the weight 3 N/m^3 of a fluid of density 1 kg/m^3 and viscosity 1 Pa*s, whose
    steady flow is the Poiseuille profile u = f y (1 - y) / (2 mu)."""
    channel = dualmesh.Problem({"mesh": {"rectangle": {"size": ["2 m", "1 m"], "cells": [8, 6]}}})
    channel.physics("fluid_dynamics", **options)
    channel.properties(density="1 kg/m^3", dynamic_viscosity="1 Pa*s")
    channel.gravity(["3 m/s^2", "0 m/s^2"])
    channel.interfaces("ends", periodic={}, primary="left", secondary="right")
    for wall in ("bottom", "top"):
        channel.boundary_conditions(wall, velocity_x="0 m/s", velocity_y="0 m/s")
    return channel


def test_the_penalty_formulation_gives_the_Poiseuille_profile():
    """test_fluids: the penalty formulation eliminates the pressure by p = -gamma div v. The
    developed flow has no divergence, so every penalty parameter gives the profile 1.5 y (1 - y)
    at the nodes, which the linear elements of a flow along x hold."""
    for gamma in ("1e8 Pa*s", "1e4 Pa*s"):
        channel = driven_channel(formulation="penalty", penalty_parameter=gamma)
        solution = channel.solve(report="none")
        y = solution.coordinates("velocity")[:, 1]
        velocity = solution.field("velocity")
        assert numpy.abs(velocity[:, 0] - 1.5 * y * (1 - y)).max() < 1e-8
        assert numpy.abs(velocity[:, 1]).max() < 1e-8


def test_the_start_of_a_transient_flow_is_that_of_the_engine():
    """test_start_projection: a parabolic inflow into a channel at rest, open at its right end,
    starts from its initial velocity projected onto a field without divergence, and four
    backward Euler steps of 0.01 s end where the engine-level run of the same problem ends."""
    from test_start_projection import channel_from_rest, velocities

    engine, _ = channel_from_rest("DMCDM", formulation="equal_order")
    engine.solve_transient(
        end_time=0.04, time_step=0.01, step_control={"by": "fixed"}, report="none"
    )
    channel = dualmesh.Problem(
        {"mesh": {"rectangle": {"size": ["3 m", "1 m"], "cells": [24, 8]}}, "method": "DMCDM"}
    )
    channel.physics("fluid_dynamics", formulation="equal_order")
    channel.properties(density="1 kg/m^3", dynamic_viscosity="0.1 Pa*s")
    channel.initial_conditions(velocity=["0 m/s", "0 m/s"], pressure="0 Pa")
    channel.boundary_conditions("left", velocity_x="6*y*(1 - y)", velocity_y="0 m/s")
    for wall in ("bottom", "top"):
        channel.boundary_conditions(wall, velocity_x="0 m/s", velocity_y="0 m/s")
    channel.time(
        end_time="0.04 s",
        time_step="0.01 s",
        time_scheme="backward_Euler",
        step_control={"by": "fixed"},
    )
    velocity = channel.solve(report="none").field("velocity").T
    assert numpy.abs(velocity - velocities(engine)).max() < 1e-10


def test_the_flow_and_heat_options_that_do_not_apply_are_refused():
    channel = driven_channel()
    with pytest.raises(InputError, match=r"^physics\.fluid_dynamics\.penalty_parameter: .*penalty"):
        channel.physics("fluid_dynamics", formulation="equal_order", penalty_parameter="1e8 Pa*s")
    with pytest.raises(
        InputError, match=r"^physics\.fluid_dynamics\.penalty_parameter: .*needs the unit \"Pa\*s\""
    ):
        channel.physics("fluid_dynamics", formulation="penalty", penalty_parameter="1e8 Pa")
    with pytest.raises(InputError, match=r"^physics\.fluid_dynamics\.time_order: .*projection"):
        channel.physics("fluid_dynamics", time_order=2)
    with pytest.raises(
        InputError, match=r"^physics\.fluid_dynamics\.time_order: expects an integer from 1 to 3"
    ):
        channel.physics("fluid_dynamics", time_integration="projection", time_order=4)
    with pytest.raises(InputError, match=r"^physics\.fluid_dynamics\.time_integration: .*penalty"):
        channel.physics(
            "fluid_dynamics",
            formulation="penalty",
            penalty_parameter="1e8 Pa*s",
            time_integration="projection",
        )
    with pytest.raises(
        InputError, match=r"^physics\.fluid_dynamics: .*needs its penalty_parameter"
    ):
        channel.physics("fluid_dynamics", formulation="penalty")
    with pytest.raises(InputError, match=r"^physics\.fluid_dynamics\.viscous_form: unknown value"):
        channel.physics("fluid_dynamics", viscous_form="Laplacian")
    channel.physics("fluid_dynamics", time_integration="projection")
    with pytest.raises(
        InputError, match=r"^physics\.fluid_dynamics\.time_integration: .*time section"
    ):
        channel.solve(report="none")
    slab = cooling_slab(cells=4)
    with pytest.raises(
        InputError, match=r"^physics\.heat_conduction\.advection_scheme: .*no fluid"
    ):
        slab.physics("heat_conduction", advection_scheme="SUPG")
    heated = driven_channel(formulation="penalty", penalty_parameter="1e8 Pa*s")
    with pytest.raises(
        InputError, match=r"^physics\.heat_conduction\.advection_scheme: upwind .*FEM"
    ):
        heated.physics("heat_conduction", advection_scheme="upwind")
    with pytest.raises(InputError, match=r"^time\.step_control\.by: .*projection"):
        driven_channel().time(end_time="1 s", time_step="0.1 s", step_control={"by": "Courant"})


# Functions of your own


def Kirchhoff_slab(**functions):
    """A slab of 1 m between 300 K and 400 K whose conductivity k = 15 + 0.01 T W/(m*K) a
    function gives. The Kirchhoff transform F(T) = 15 T + 0.005 T^2 is linear in x, so
    T = (-15 + sqrt(225 + 0.02 F)) / 0.01 with F linear between F(300 K) and F(400 K)."""
    slab = dualmesh.Problem({"mesh": {"segment": {"length": "1 m", "cells": 40}}})
    slab.physics("heat_conduction")
    for head, entry in (functions or {"k(T)": ("15 + 0.01*T", "W/(m*K)")}).items():
        slab.functions(head, formula=entry[0], unit=entry[1])
    slab.properties(thermal_conductivity="k(temperature)")
    slab.boundary_conditions("left", temperature="300 K")
    slab.boundary_conditions("right", temperature="400 K")
    return slab


def Kirchhoff_error(solution) -> float:
    def F(T):
        return 15 * T + 0.005 * T**2

    x = solution.coordinates("temperature")[:, 0]
    transform = F(300.0) + (F(400.0) - F(300.0)) * x
    exact = (-15 + numpy.sqrt(225 + 0.02 * transform)) / 0.01
    return numpy.abs(solution.field("temperature")[:, 0] - exact).max()


def test_a_conductivity_that_a_function_gives_follows_the_Kirchhoff_transform():
    """The Galerkin solution of a one-dimensional conduction is exact at the nodes, so it meets the
    closed form to the tolerance of Newton's method. A function that calls another one, with a
    quantity in brackets, gives the same temperature."""
    assert Kirchhoff_error(Kirchhoff_slab().solve(report="none")) < 1e-6
    nested = Kirchhoff_slab(
        **{
            "g(s)": ("[0.01 W/(m*K^2)]*s", "W/(m*K)"),
            "k(T)": ("[15 W/(m*K)] + g(T)", "W/(m*K)"),
        }
    )
    assert Kirchhoff_error(nested.solve(report="none")) < 1e-6


def test_a_model_whose_diffusivity_a_function_gives_follows_the_Kirchhoff_transform():
    """test_general_form: the steady diffusion div(-D(c) grad c) = 0 of a model with D = D_0 (1 +
    c / c_0) between c = 0 and c = c_0 has the Kirchhoff transform c + c^2 / (2 c_0) linear in
    x, so c = c_0 (-1 + sqrt(1 + 3 x)) on a bar of 1 m."""
    bar = dualmesh.Problem({"mesh": {"segment": {"length": "1 m", "cells": 40}}})
    bar.functions("D(c)", formula="[1e-9 m^2/s]*(1 + c/[2 mol/m^3])", unit="m^2/s")
    bar.models(
        "diffusion",
        unknown={"solute": {"unit": "mol/m^3"}},
        flux="-D(solute)*grad(solute)",
    )
    bar.boundary_conditions("left", solute="0 mol/m^3")
    bar.boundary_conditions("right", solute="2 mol/m^3")
    solution = bar.solve(report="none")
    x = solution.coordinates("solute")[:, 0]
    exact = 2.0 * (-1 + numpy.sqrt(1 + 3 * x))
    assert numpy.abs(solution.field("solute")[:, 0] - exact).max() < 1e-6


def test_a_source_that_a_function_of_x_gives_has_its_closed_form():
    """A slab of 1 m held at 0 K with k = 1 W/(m*K) and the source q(x) = q_0 sin(pi x / L) has the
    temperature q_0 L^2 sin(pi x / L) / (k pi^2), within the error of linear elements, and a
    function without arguments that reads x gives the same."""
    for head, call in (("q(s)", "q(x)"), ("q()", "q()")):
        slab = dualmesh.Problem({"mesh": {"segment": {"length": "1 m", "cells": 100}}})
        slab.physics("heat_conduction")
        argument = "s" if head == "q(s)" else "x"
        slab.functions(head, formula=f"[1 kW/m^3]*sin(pi*{argument}/[1 m])", unit="W/m^3")
        slab.properties(thermal_conductivity="1 W/(m*K)", volumetric_heat_source=call)
        slab.boundary_conditions("left", temperature="0 K")
        slab.boundary_conditions("right", temperature="0 K")
        solution = slab.solve(report="none")
        x = solution.coordinates("temperature")[:, 0]
        exact = 1e3 * numpy.sin(numpy.pi * x) / numpy.pi**2
        assert numpy.abs(solution.field("temperature")[:, 0] - exact).max() < 1e-3 * exact.max()


def test_a_function_goes_through_the_files(tmp_path):
    """A YAML file and a TOML file write the head of a function as its key, and read it back to
    the same temperature."""
    slab = Kirchhoff_slab()
    expected = slab.solve(report="none").field("temperature")
    for name in ("slab.yaml", "slab.toml"):
        path = tmp_path / name
        (slab.to_YAML if name.endswith("yaml") else slab.to_TOML)(str(path))
        again = dualmesh.Problem(str(path))
        assert again.to_tree()["functions"] == {
            "k(T)": {"formula": "15 + 0.01*T", "unit": "W/(m*K)"}
        }
        assert again.solve(report="none").field("temperature") == pytest.approx(expected)


@pytest.mark.parametrize(
    "functions, conductivity, message",
    [
        (
            {},
            "k(temperature)",
            r"^properties\.thermal_conductivity: formula 'k\(temperature\)', column 1: unknown "
            r"function 'k'",
        ),
        (
            {"k(T)": ("15 + 0.01*T", "W/(m*K)")},
            "k(temperature, 2)",
            r"^properties\.thermal_conductivity: formula 'k\(temperature, 2\)', column 1: the "
            r"call k\(temperature, 2\) gives 2 arguments, and the function k\(T\) takes 1",
        ),
        (
            {"k(T)": ("[15 Pa] + 0*T", "Pa")},
            "k(temperature)",
            r"^properties\.thermal_conductivity: the formula gives the unit Pa",
        ),
        (
            {"k(T)": ("[15 W/(m*K)] + [0.01 W/(m*K^2)]*T", "W/(m*K)")},
            "k(x)",
            r"^properties\.thermal_conductivity: formula 'k\(x\)', column 1: the call k\(x\): "
            r"formula '\[15 W/\(m\*K\)\] \+ \[0\.01 W/\(m\*K\^2\)\]\*T': .*equal dimension",
        ),
        (
            {"k(T)": ("15 + 0.01*T", "W/(m*K)")},
            "k(temperature)/x",
            r"^properties\.thermal_conductivity: the formula gives the unit",
        ),
    ],
)
def test_a_wrong_call_is_refused_at_its_key(functions, conductivity, message):
    """A call of an unknown function, with the wrong number of arguments, of a unit other than
    that of its key, or whose arguments give its formula another unit, is refused at the key of
    the formula that holds it."""
    slab = dualmesh.Problem({"mesh": {"segment": {"length": "1 m", "cells": 4}}})
    slab.physics("heat_conduction")
    for head, (formula, unit) in functions.items():
        slab.functions(head, formula=formula, unit=unit)
    with pytest.raises(InputError, match=message):
        slab.properties(thermal_conductivity=conductivity)


@pytest.mark.parametrize(
    "head, formula, unit, message",
    [
        ("k", "15", "W/(m*K)", r"^functions\.k: a function is named by its head"),
        ("k(T, T)", "15*T", "W/(m*K)", r"^functions\.k\(T, T\): the argument 'T' appears twice"),
        ("k(x)", "15*x", "W/(m*K)", r"^functions\.k\(x\): the argument 'x' is the position"),
        ("exp(T)", "15*T", "W/(m*K)", r"^functions\.exp\(T\): 'exp' names a quantity"),
        (
            "temperature(s)",
            "s",
            "K",
            r"^functions\.temperature\(s\): 'temperature' names a quantity",
        ),
        ("k(T)", "k(T) + 1", "W/(m*K)", r"^functions\.k\(T\)\.formula: .*through k -> k"),
        (
            "k(T)",
            "15 + 0.01*temperature",
            "W/(m*K)",
            r"^functions\.k\(T\)\.formula: .*reads temperature",
        ),
        ("k(T)", "15 + 0.01*T", "kW/(m*K)", r"^functions\.k\(T\)\.unit: .*SI unit"),
        ("k(T)", "15 + 0.01*T", "W/(m*Q)", r"^functions\.k\(T\)\.unit: "),
        ("k(T)", "[15 W/(m*K)]", "Pa", r"^functions\.k\(T\)\.formula: the formula gives"),
    ],
)
def test_a_wrong_function_is_refused_at_its_key(head, formula, unit, message):
    slab = dualmesh.Problem({"mesh": {"segment": {"length": "1 m", "cells": 4}}})
    with pytest.raises(InputError, match=message):
        slab.functions(head, formula=formula, unit=unit)


def test_a_recursion_through_two_functions_is_refused():
    tree = {
        "mesh": {"segment": {"length": "1 m", "cells": 4}},
        "physics": {"heat_conduction": {}},
        "functions": {
            "k(T)": {"formula": "1 + g(T)", "unit": "W/(m*K)"},
            "g(s)": {"formula": "k(s)", "unit": "W/(m*K)"},
        },
        "properties": {"thermal_conductivity": "k(temperature)"},
    }
    with pytest.raises(InputError, match=r"^functions\.k\(T\)\.formula: .*k -> g -> k"):
        dualmesh.input.schema.validate(tree)


def test_an_input_file_keeps_the_place_of_its_output(tmp_path, monkeypatch):
    """The output of an input written to a file in another folder goes where it went: its path,
    as those of the mesh and the tables, is rewritten relative to the folder of the file."""
    monkeypatch.chdir(tmp_path)
    slab = Kirchhoff_slab()
    slab.output(file="results/slab", fields=["temperature"])
    (tmp_path / "sub").mkdir()
    for name in ("slab.yaml", "slab.toml"):
        path = tmp_path / "sub" / name
        (slab.to_YAML if name.endswith("yaml") else slab.to_TOML)(str(path))
        again = dualmesh.Problem(str(path))
        again.solve(report="none")
        assert (tmp_path / "results" / "slab.vtu").is_file()
        assert not (tmp_path / "sub" / "results").exists()
        (tmp_path / "results" / "slab.vtu").unlink()
