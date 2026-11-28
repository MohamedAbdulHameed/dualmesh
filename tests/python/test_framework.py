# SPDX-License-Identifier: LGPL-2.1-or-later
"""Tests of the framework itself: meshes, parameters, solvers, examples.

These complement the verification suite (which checks published results) by
exercising the machinery: mesh generation and file input/output, parameter
validation and its error messages, blocks, point sources, transient
integration, three-dimensional elements, spherical coordinates, objects
written in Python, the examples and the command-line tools.
"""

from __future__ import annotations

import math

import dualmesh
import numpy
import pytest
from dualmesh import units


# ---------------------------------------------------------------------------
# parameters and error messages
# ---------------------------------------------------------------------------
def test_unknown_parameter_is_reported_with_the_accepted_names():
    mesh = dualmesh.generate_line_mesh(start=0.0, end=1.0, num_elements=2)
    problem = dualmesh.engine.Problem(mesh, method="DMCDM")
    problem.add_variable("u")
    with pytest.raises(ValueError, match="Unknown parameter 'conductivity'"):
        problem.add_kernel("diffusion", variable="u", conductivity=1.0)


def test_missing_required_parameter_is_reported():
    mesh = dualmesh.generate_line_mesh(start=0.0, end=1.0, num_elements=2)
    problem = dualmesh.engine.Problem(mesh, method="DMCDM")
    problem.add_variable("u")
    with pytest.raises(ValueError, match="Missing required parameter 'variable'"):
        problem.add_kernel("diffusion")


def test_unknown_variable_and_boundary_are_reported():
    mesh = dualmesh.generate_line_mesh(start=0.0, end=1.0, num_elements=2)
    problem = dualmesh.engine.Problem(mesh, method="DMCDM")
    problem.add_variable("u")
    problem.add_kernel("diffusion", variable="u")
    with pytest.raises(ValueError, match="the mesh has no boundary 'norht'"):
        problem.add_boundary_condition("Dirichlet", "norht", variable="u", value=0.0)


# ---------------------------------------------------------------------------
# physics of the framework objects
# ---------------------------------------------------------------------------
def test_blocks_allow_different_materials_in_one_mesh():
    """Two-layer wall: the flux is continuous and the interface value is known."""
    left_conductivity, right_conductivity = 1.0, 3.0
    mesh = dualmesh.generate_line_mesh(coordinates=numpy.linspace(0.0, 2.0, 21))
    # Block 0 for x < 1, block 1 for x > 1
    layered = dualmesh.Mesh(1)
    for point in numpy.asarray(mesh.points()):
        layered.add_node([float(point[0]), 0.0, 0.0])
    for element in range(mesh.num_elements):
        nodes = mesh.element_nodes(element)
        centre = 0.5 * sum(float(numpy.asarray(mesh.points())[n][0]) for n in nodes)
        layered.add_element("Edge2", list(nodes), 0 if centre < 1.0 else 1)
    layered.add_bounding_box_sidesets()
    layered.add_nodeset("left", [0])
    layered.add_nodeset("right", [layered.num_nodes - 1])

    problem = dualmesh.engine.Problem(layered, method="DMCDM")
    problem.add_variable("temperature")
    problem.add_kernel(
        "diffusion",
        variable="temperature",
        diffusivity=left_conductivity,
        block=["0"],
    )
    problem.add_kernel(
        "diffusion",
        variable="temperature",
        diffusivity=right_conductivity,
        block=["1"],
    )
    problem.add_boundary_condition("Dirichlet", "left", variable="temperature", value=100.0)
    problem.add_boundary_condition("Dirichlet", "right", variable="temperature", value=0.0)
    problem.solve()

    # Series resistance: T_interface = 100 * R_right / (R_left + R_right)
    resistance_left, resistance_right = 1.0 / left_conductivity, 1.0 / right_conductivity
    expected = 100.0 * resistance_right / (resistance_left + resistance_right)
    assert problem.sample("temperature", [[1.0]])[0] == pytest.approx(expected, rel=1e-12)


def test_point_source_and_reaction_balance():
    """A point heat source in a bar leaves through the two fixed ends."""
    mesh = dualmesh.generate_line_mesh(start=0.0, end=1.0, num_elements=10)
    problem = dualmesh.engine.Problem(mesh, method="DMCDM")
    problem.add_variable("temperature")
    problem.add_kernel("diffusion", variable="temperature")
    problem.add_point_source(variable="temperature", source=2.0, points=[0.5])
    problem.add_boundary_condition(
        "Dirichlet",
        ["left", "right"],
        variable="temperature",
        value=0.0,
    )
    problem.solve()
    # Symmetric: half the source leaves through each end
    assert -problem.boundary_flux("temperature", "left") == pytest.approx(-1.0, rel=1e-12)
    assert -problem.boundary_flux("temperature", "right") == pytest.approx(-1.0, rel=1e-12)
    # Peak value: q L / 4 for a unit conductivity
    assert problem.sample("temperature", [[0.5]])[0] == pytest.approx(0.5, rel=1e-12)


def test_radiative_boundary_condition_is_nonlinear_and_converges():
    mesh = dualmesh.generate_line_mesh(start=0.0, end=0.1, num_elements=10)
    problem = dualmesh.engine.Problem(mesh, method="DMCDM")
    problem.add_variable("temperature", initial_condition=1000.0)
    problem.add_kernel("diffusion", variable="temperature", diffusivity=20.0)
    problem.add_boundary_condition("Dirichlet", "left", variable="temperature", value=1000.0)
    # Grey-body radiation, e sigma (T^4 - T_a^4) leaving the body, with the emissivity e = 0.8.
    sigma = units.standard_names()["Stefan_Boltzmann_constant"].value
    problem.add_boundary_condition(
        "Neumann",
        "right",
        variable="temperature",
        inflow=f"-{sigma!r}*0.8*(temperature^4 - 300^4)",
    )
    result = problem.solve()
    assert result.converged
    temperature = problem.values("temperature")
    assert 300.0 < temperature[-1] < 1000.0
    # The heat conducted to the surface must equal the heat radiated away
    radiated = 0.8 * sigma * (temperature[-1] ** 4 - 300.0**4)
    conducted = 20.0 * (temperature[-2] - temperature[-1]) / 0.01
    assert conducted == pytest.approx(radiated, rel=1e-3)


def test_spherical_coordinates_reproduce_the_analytical_solution():
    """Conduction in a sphere with uniform generation: T = T0 + g (R^2 - r^2) / (6k)."""
    radius, conductivity, generation, surface = 0.2, 5.0, 1.0e5, 50.0
    mesh = dualmesh.generate_line_mesh(start=0.0, end=radius, num_elements=20)
    problem = dualmesh.engine.Problem(mesh, method="DMCDM", coordinate_system="spherical")
    problem.add_variable("temperature")
    problem.add_kernel("diffusion", variable="temperature", diffusivity=conductivity)
    problem.add_kernel("body_force", variable="temperature", source=generation)
    problem.add_boundary_condition(
        "Dirichlet",
        "right",
        variable="temperature",
        value=surface,
    )
    problem.solve()
    r = numpy.linspace(0.0, radius, 21)
    exact = surface + generation * (radius**2 - r**2) / (6 * conductivity)
    assert problem.values("temperature") == pytest.approx(exact, rel=1e-3)
    # The heat leaving the surface is the heat generated in the sphere
    generated = generation * 4.0 / 3.0 * math.pi * radius**3
    assert -problem.boundary_flux("temperature", "right") == pytest.approx(-generated, rel=1e-12)


def test_three_dimensional_conduction_and_elasticity():
    mesh = dualmesh.generate_box_mesh(
        x_min=0.0,
        x_max=1.0,
        y_min=0.0,
        y_max=0.5,
        z_min=0.0,
        z_max=0.5,
        num_x_elements=6,
        num_y_elements=3,
        num_z_elements=3,
    )
    conduction = dualmesh.engine.Problem(mesh, method="DMCDM")
    conduction.add_variable("temperature")
    conduction.add_kernel("diffusion", variable="temperature", diffusivity=2.0)
    conduction.add_boundary_condition("Dirichlet", "left", variable="temperature", value=100.0)
    conduction.add_boundary_condition("Dirichlet", "right", variable="temperature", value=0.0)
    conduction.solve()
    # The exact solution is linear in x, which the method reproduces exactly
    points = numpy.asarray(mesh.points())
    assert conduction.values("temperature") == pytest.approx(100.0 * (1.0 - points[:, 0]), abs=1e-9)
    # And the heat flow is k A dT/dx = 2 * 0.25 * 100 / 1
    assert -conduction.boundary_flux("temperature", "left") == pytest.approx(50.0, rel=1e-9)

    bar = dualmesh.engine.Problem(mesh, method="DMCDM")
    bar.add_physics(
        "solid_mechanics",
        Young_modulus=1000.0,
        Poisson_ratio=0.3,
        formulation="three_dimensional",
    )
    bar.add_boundary_condition("Dirichlet", "left", variable="displacement_x", value=0.0)
    bar.add_boundary_condition("Dirichlet", "bottom", variable="displacement_y", value=0.0)
    bar.add_boundary_condition("Dirichlet", "back", variable="displacement_z", value=0.0)
    bar.add_boundary_condition("traction", "right", variable="displacement_x", value=10.0)
    bar.solve()
    # Uniaxial tension: u(L) = sigma L / E, and the lateral strain is -nu times it
    assert bar.values("displacement_x").max() == pytest.approx(10.0 * 1.0 / 1000.0, rel=1e-9)
    assert bar.values("displacement_y").min() == pytest.approx(-0.3 * 10.0 / 1000.0 * 0.5, rel=1e-9)


def test_transient_conduction_against_the_Fourier_series():
    length, diffusivity, end_time = 1.0, 1.0, 0.05
    mesh = dualmesh.generate_line_mesh(start=0.0, end=length, num_elements=40)
    problem = dualmesh.engine.Problem(mesh, method="DMCDM")
    problem.add_variable("temperature", initial_condition=1.0)
    problem.add_kernel("diffusion", variable="temperature", diffusivity=diffusivity)
    problem.add_kernel("time_derivative", variable="temperature")
    problem.add_boundary_condition(
        "Dirichlet",
        ["left", "right"],
        variable="temperature",
        value=0.0,
    )
    problem.solve_transient(end_time=end_time, time_step=0.001, time_scheme="Crank-Nicolson")

    x = numpy.linspace(0.05, 0.95, 10)
    exact = numpy.zeros_like(x)
    for n in range(1, 400, 2):
        exact += (
            (4.0 / (n * math.pi))
            * numpy.sin(n * math.pi * x / length)
            * math.exp(-((n * math.pi / length) ** 2) * diffusivity * end_time)
        )
    assert problem.sample("temperature", x.reshape(-1, 1)) == pytest.approx(exact, abs=1e-3)


@pytest.mark.parametrize("method", ["fem", "dmcdm"])
def test_anisotropic_diffusion_with_a_rotated_tensor_keeps_its_linear_field(method):
    r"""The tensor $K = R(\theta) \mathrm{diag}(k_1, k_2) R(\theta)^T$ of an orthotropic
    conductor whose principal axes are turned by $\theta$ (Carslaw and Jaeger, Conduction of
    Heat in Solids, 2nd ed., Chapter 1), with $k_1 = 4$, $k_2 = 1$ and $\theta = \pi/6$.  On
    the unit square with $u$ given on the left and right sides and no condition on the bottom
    and top, the linear field $u = x + b y$ solves $\nabla \cdot (K \nabla u) = 0$.  The bottom
    and top carry no flux when $K_{yx} + K_{yy} b = 0$, so $b = -K_{xy}/K_{yy}$.  The flux
    $-K \nabla u$ then has the $x$ component $-(K_{xx} + K_{xy} b) = -\det K / K_{yy}
    = -k_1 k_2 / K_{yy}$, the outflow through the right side of unit length.  A tensor
    without its off-diagonal entries, or with them of the other sign, would bend the field."""
    k1, k2, angle = 4.0, 1.0, math.pi / 6
    c, s = math.cos(angle), math.sin(angle)
    kxx, kxy, kyy = k1 * c * c + k2 * s * s, (k1 - k2) * c * s, k1 * s * s + k2 * c * c
    slope = -kxy / kyy
    mesh = dualmesh.generate_rectangle_mesh(
        x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0, num_x_elements=4, num_y_elements=4
    )
    problem = dualmesh.engine.Problem(mesh, method=method)
    problem.add_variable("u")
    problem.add_kernel("anisotropic_diffusion", variable="u", diffusivity=[kxx, kxy, kxy, kyy])
    problem.add_boundary_condition(
        "Dirichlet", ["left", "right"], variable="u", value=f"x + ({slope!r})*y"
    )
    problem.solve()
    points = numpy.asarray(mesh.points())
    exact = points[:, 0] + slope * points[:, 1]
    assert problem.values("u") == pytest.approx(exact, abs=1e-10)
    assert problem.boundary_flux("u", "right") == pytest.approx(-k1 * k2 / kyy, rel=1e-9)


@pytest.mark.parametrize("method", ["fem", "dmcdm"])
def test_coupled_force_drives_one_equation_by_another_variable(method):
    r"""Two equations on $0 < x < 1$: $-v'' = 0$ with $v(0) = 0$ and $v(1) = 1$ gives $v = x$,
    and $-u'' = c v$ with $u(0) = u(1) = 0$, the source of coupled_force with the coefficient
    $c = 3$, gives $u = c (x - x^3) / 6$.  Linear elements reproduce this cubic at the nodes,
    because the source is integrated exactly and the error of each element flux is the same
    constant $-c h^2 / 24$, with $h$ the element length.  The flow leaving through the two ends
    is the total source $\int_0^1 c v dx = c/2$."""
    coefficient = 3.0
    mesh = dualmesh.generate_line_mesh(start=0.0, end=1.0, num_elements=8)
    problem = dualmesh.engine.Problem(mesh, method=method)
    problem.add_variable("u")
    problem.add_variable("v")
    problem.add_kernel("diffusion", variable="v")
    problem.add_kernel("diffusion", variable="u")
    problem.add_kernel("coupled_force", variable="u", coupled_variable="v", coefficient=coefficient)
    problem.add_boundary_condition("Dirichlet", "left", variable=["u", "v"], value=0.0)
    problem.add_boundary_condition("Dirichlet", "right", variable="u", value=0.0)
    problem.add_boundary_condition("Dirichlet", "right", variable="v", value=1.0)
    problem.solve()
    x = numpy.asarray(mesh.points())[:, 0]
    assert problem.values("u") == pytest.approx(coefficient * (x - x**3) / 6, abs=1e-10)
    leaving = problem.boundary_flux("u", "left") + problem.boundary_flux("u", "right")
    assert leaving == pytest.approx(coefficient / 2, rel=1e-9)


def test_point_Dirichlet_holds_the_node_nearest_to_its_point():
    r"""A bar $0 < x < 1$ with $-u'' = 0$, the inflow $q = 2$ at $x = 1$ and the outflow $q$ at
    $x = 0$, has the slope $u' = q$ and a free level: $u = q x + C$.  Holding $u = g = 5$ at the
    point $x_p = 0.52$ holds the nearest node, $x = 0.5$, so $C = g - q/2$.  A value
    interpolated at $x_p$ itself would give $C = g - 0.52 q$."""
    inflow, held = 2.0, 5.0
    mesh = dualmesh.generate_line_mesh(start=0.0, end=1.0, num_elements=10)
    problem = dualmesh.engine.Problem(mesh, method="DMCDM")
    problem.add_variable("u")
    problem.add_kernel("diffusion", variable="u")
    problem.add_boundary_condition("Neumann", "right", variable="u", inflow=inflow)
    problem.add_boundary_condition("Neumann", "left", variable="u", inflow=-inflow)
    problem.add_boundary_condition("point_Dirichlet", variable="u", point=[0.52], value=held)
    problem.solve()
    x = numpy.asarray(mesh.points())[:, 0]
    assert problem.values("u") == pytest.approx(inflow * (x - 0.5) + held, abs=1e-10)


def test_property_scaling_multiplies_a_property_computed_before_it():
    r"""A bar $0 < x < 1$ with the conductivity $k = 2$ of a constant property, scaled by the
    factor $f = 1.5$ of a property_scaling object, $u(0) = 0$ and the inflow $q = 3$ at $x = 1$.
    The flux $k f u'$ equals $q$ everywhere, so $u = q x / (k f)$, which is $x$ here and would
    be $1.5 x$ without the scaling."""
    conductivity, factor, inflow = 2.0, 1.5, 3.0
    mesh = dualmesh.generate_line_mesh(start=0.0, end=1.0, num_elements=4)
    problem = dualmesh.engine.Problem(mesh, method="DMCDM")
    problem.add_variable("temperature")
    problem.add_property("constant", properties={"thermal_conductivity": conductivity})
    problem.add_property("property_scaling", property_factors={"thermal_conductivity": factor})
    problem.add_kernel("diffusion", variable="temperature", diffusivity="thermal_conductivity")
    problem.add_boundary_condition("Dirichlet", "left", variable="temperature", value=0.0)
    problem.add_boundary_condition("Neumann", "right", variable="temperature", inflow=inflow)
    problem.solve()
    x = numpy.asarray(mesh.points())[:, 0]
    exact = inflow * x / (conductivity * factor)
    assert problem.values("temperature") == pytest.approx(exact, abs=1e-10)


# ---------------------------------------------------------------------------
# objects written in Python
# ---------------------------------------------------------------------------
class exponential_source(dualmesh.PythonKernel):
    """S = -a exp(-b u): a nonlinear source written in Python."""

    def compute_source(self, ctx):
        return -self.magnitude * dualmesh.exp(-self.rate * ctx.value(self.variable))


def test_the_power_operator_takes_an_AD_number_on_either_side():
    """For the AD number a = 3, the values of 2.0**a, a**2.0 and a**a are 8, 9 and 27."""
    three = dualmesh.ADReal(3.0)
    assert (2.0**three).value == pytest.approx(8.0, rel=1e-14)
    assert (three**2.0).value == pytest.approx(9.0, rel=1e-14)
    assert (three**three).value == pytest.approx(27.0, rel=1e-14)


class recording_source(dualmesh.PythonKernel):
    """A zero source that records the linearisation and the boundary flag it is called with."""

    seen: set = set()

    def compute_source(self, ctx):
        recording_source.seen.add(("kernel", ctx.is_picard, ctx.on_boundary))
        return 0.0 * ctx.value(self.variable)


def _three_dimensional_problem(method, n=8):
    """A nonsymmetric 3D problem with a variable coefficient."""
    mesh = dualmesh.generate_box_mesh(
        x_min=0.0,
        x_max=1.0,
        y_min=0.0,
        y_max=1.0,
        z_min=0.0,
        z_max=1.0,
        num_x_elements=n,
        num_y_elements=n,
        num_z_elements=n,
        element_type="Tet4",
    )
    problem = dualmesh.engine.Problem(mesh, method=method)
    problem.add_variable("u")
    problem.add_kernel("diffusion", variable="u", diffusivity="1 + x*y")
    problem.add_kernel("advection", variable="u", velocity=[1.0, 0.5, 0.0])
    problem.add_kernel("body_force", variable="u", source="sin(pi*x)*z")
    problem.add_boundary_condition(
        "Dirichlet",
        list(mesh.sideset_names()),
        variable="u",
        value="x*y",
    )
    return problem


@pytest.mark.parametrize("method", ["fem", "dmcdm"])
@pytest.mark.parametrize(
    "PETSc_options",
    [
        None,
        "-ksp_type bcgs -pc_type ilu",
        "-ksp_type gmres -ksp_gmres_restart 100 -pc_type ilu",
        "-ksp_type gmres -ksp_gmres_restart 100 -pc_type hypre -pc_hypre_type boomeramg",
        "-ksp_type gmres -pc_type jacobi -ksp_max_it 20000",
    ],
)
def test_the_iterative_solvers_agree_with_the_direct_solver(method, PETSc_options):
    """Every combination reaches the direct solution to the linear tolerance,
    on a nonsymmetric system (advection) of each discretisation."""
    direct = _three_dimensional_problem(method)
    direct.solve(PETSc_options="-ksp_type preonly -pc_type lu")
    iterative = _three_dimensional_problem(method)
    result = iterative.solve(PETSc_options=PETSc_options)
    assert numpy.allclose(iterative.values("u"), direct.values("u"), rtol=0, atol=1e-9)
    assert result.linear_iterations > 0 or PETSc_options is None


def test_divergence_is_reported():
    mesh = dualmesh.generate_line_mesh(start=0.0, end=1.0, num_elements=10)
    problem = dualmesh.engine.Problem(mesh, method="DMCDM")
    problem.add_variable("u", initial_condition=1.0)
    problem.add_kernel("diffusion", variable="u")
    # An exponentially growing source with no solution nearby
    problem.add_kernel(exponential_source(variable="u", magnitude=1.0e8, rate=-5.0))
    problem.add_boundary_condition("Dirichlet", ["left", "right"], variable="u", value=0.0)
    with pytest.raises(RuntimeError, match="did not converge"):
        problem.solve(maximum_iterations=3)
    result = problem.solve(maximum_iterations=3, error_on_divergence=False)
    assert not result.converged


def test_a_python_callable_parameter_forces_serial_assembly():
    """A Python callable can be given straight to a parameter, as in
    ``value=lambda x, y, z, t: ...``.  It is then held inside the object's
    parameters rather than registered as a named function, but it still calls
    back into the interpreter, so it still has to switch the assembly onto one
    thread.  Without this the threaded element loop deadlocks on the global
    interpreter lock as soon as the mesh is large enough to be split between
    threads.
    """
    mesh = dualmesh.generate_rectangle_mesh(
        x_min=0.0, x_max=1.0, y_min=0.0, y_max=1.0, num_x_elements=30, num_y_elements=30
    )
    problem = dualmesh.engine.Problem(mesh, method="DMCDM")
    problem.add_variable("u")
    problem.add_kernel("diffusion", variable="u")
    assert problem.thread_safe  # Nothing from Python yet

    problem.add_kernel("body_force", variable="u", source=lambda x, y, z, t: x + y)
    assert not problem.thread_safe
    problem.set_num_threads(2)
    assert problem.effective_threads() == 1

    problem.add_boundary_condition(
        "Dirichlet",
        mesh.sideset_names(),
        variable="u",
        value=0.0,
    )
    problem.solve()  # Must finish rather than hang
    assert numpy.isfinite(problem.values("u")).all()
