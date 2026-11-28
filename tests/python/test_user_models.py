# SPDX-License-Identifier: LGPL-2.1-or-later
"""A model of your own solves to the exact answer of its balance law: a model of heat conduction
equals heat_conduction, a state of a held concentration follows its exact rate law in time, a
diffusing species with fast linear trapping diffuses with the effective diffusivity of Oriani,
a term of the wrong unit is refused with its key, and the amount that a saturable trap and the
solute store equals the amount that enters through the boundary."""

import dualmesh
import numpy
import pytest
from dualmesh import units
from dualmesh._core import InputError
from dualmesh.input import schema


def conduction(method, as_model):
    """A steel slab held at 400 K on the left and heated by 5 kW/m^2 on the right, from 300 K."""
    slab = dualmesh.Problem(
        {"mesh": {"segment": {"length": "0.1 m", "cells": 10}}, "method": method}
    )
    if as_model:
        slab.models(
            "conduction",
            unknown="temperature",
            storage="density*specific_heat_capacity*temperature",
            flux="-thermal_conductivity*grad(temperature)",
            flux_name="heat_flux",
        )
    else:
        slab.physics("heat_conduction")
    slab.properties(
        thermal_conductivity="45 W/(m*K)",
        density="7850 kg/m^3",
        specific_heat_capacity="490 J/(kg*K)",
    )
    slab.initial_conditions(temperature="300 K")
    slab.boundary_conditions("left", temperature="400 K")
    slab.boundary_conditions("right", heat_flux="-5 kW/m^2")
    slab.time(end_time="40 s", time_step="4 s", step_control={"by": "fixed"})
    return slab


@pytest.mark.parametrize("method", ["FEM", "DMCDM"])
def test_a_model_of_heat_conduction_equals_heat_conduction(method):
    """The model holds the energy balance of heat_conduction, written as its storage and its flux,
    so the two give the same temperatures to round-off."""
    built_in = conduction(method, as_model=False).solve(report="none")
    model = conduction(method, as_model=True).solve(report="none")
    assert model.times == pytest.approx(built_in.times, rel=1e-14)
    assert model.field("temperature") == pytest.approx(
        built_in.field("temperature"), rel=1e-10, abs=1e-10
    )


def trapping_model(storage="solute + trapped", rate="trapping_rate*solute - release_rate*trapped"):
    """A solute c in mol/m^3 that diffuses and is trapped with the linear rate law
    dq/dt = k c - p q of the trapped concentration q in mol/m^3."""
    return {
        "unknown": {"solute": {"unit": "mol/m^3"}},
        "states": {"trapped": {"unit": "mol/m^3", "initial": 0, "rate": rate}},
        "storage": storage,
        "flux": "-diffusivity*grad(solute)",
        "flux_name": "solute_flux",
    }


def test_a_state_at_a_held_concentration_follows_its_exact_rate_law():
    """The solute starts at c0 and both faces hold it there, and the trap does not take from its
    storage, so the solute stays at c0 and every point traps at the same rate. Backward Euler
    gives q_n = q_e + (q_0 - q_e) (1 + p dt)^(-n), with q_e = k c0 / p, which tends to the
    exponential q(t) = q_e + (q_0 - q_e) exp(-p t) as p dt -> 0."""
    c0, k, p, dt = 1.0, 2.0, 0.5, 0.01
    cell = dualmesh.Problem({"mesh": {"segment": {"length": "1 m", "cells": 4}}})
    cell.models("trapping", **trapping_model(storage="solute"))
    cell.properties(
        diffusivity="1e-3 m^2/s",
        trapping_rate={"unit": "1/s", "value": "2 1/s"},
        release_rate={"unit": "1/s", "value": "0.5 1/s"},
    )
    cell.initial_conditions(solute="1 mol/m^3")
    cell.boundary_conditions("left", solute="1 mol/m^3")
    cell.boundary_conditions("right", solute="1 mol/m^3")
    cell.time(end_time="2 s", time_step="0.01 s", step_control={"by": "fixed"})
    cell.postprocessors("trapped_average", average="trapped")
    cell.postprocessors("trapped_maximum", maximum="trapped")
    solution = cell.solve(report="none")
    # The postprocessors hold the start of the run and every accepted step.
    times = numpy.asarray(solution.output_times)
    assert times == pytest.approx(dt * numpy.arange(times.size), abs=1e-12)
    assert times[-1] == pytest.approx(2.0, rel=1e-12)
    steps = numpy.arange(times.size)
    equilibrium = k * c0 / p
    backward_Euler = equilibrium * (1.0 - (1.0 + p * dt) ** (-steps))
    trapped = solution.postprocessor("trapped_average")
    assert trapped == pytest.approx(backward_Euler, rel=1e-12, abs=1e-14)
    assert solution.postprocessor("trapped_maximum") == pytest.approx(
        backward_Euler, rel=1e-12, abs=1e-14
    )
    exact = equilibrium * (1.0 - numpy.exp(-p * times))
    assert trapped == pytest.approx(exact, abs=p * dt * equilibrium)
    assert solution.field("solute")[:, 0] == pytest.approx(c0, rel=1e-12)


def oriani_slab(method):
    """A slab of length 1 m in 20 cells, emptied through both faces from c0 = 1 mol/m^3, with a
    trap in equilibrium at the start, q0 = (k/p) c0."""
    slab = dualmesh.Problem({"mesh": {"segment": {"length": "1 m", "cells": 20}}, "method": method})
    model = trapping_model()
    model["states"]["trapped"]["initial"] = 9.0
    slab.models("trapping", **model)
    slab.properties(
        diffusivity="1 m^2/s",
        trapping_rate={"unit": "1/s", "value": "9e9 1/s"},
        release_rate={"unit": "1/s", "value": "1e9 1/s"},
    )
    slab.initial_conditions(solute="1 mol/m^3")
    slab.boundary_conditions("left", solute="0 mol/m^3")
    slab.boundary_conditions("right", solute="0 mol/m^3")
    slab.time(end_time="0.02 s", time_step="1e-3 s", step_control={"by": "fixed"})
    return slab


def lumped_steps(steps, cells, dt, D, k, p, q0, length=1.0):
    """The solute at the interior nodes after each step of backward Euler with the lumped storage
    of linear elements: h (c - c_old) + h (q - q_old) + dt (D/h) A c = 0 at each interior node,
    with A the second difference, and q = (q_old + dt k c) / (1 + dt p) at each node."""
    h = length / cells
    n = cells - 1
    A = 2.0 * numpy.eye(n) - numpy.eye(n, k=1) - numpy.eye(n, k=-1)
    c, q = numpy.ones(n), numpy.full(n, q0)
    for _ in range(steps):
        capacity = h * (1.0 + dt * k / (1.0 + dt * p))
        right = h * c + h * q - h * q / (1.0 + dt * p)
        c = numpy.linalg.solve(capacity * numpy.eye(n) + dt * D / h * A, right)
        q = (q + dt * k * c) / (1.0 + dt * p)
    return c


@pytest.mark.parametrize("method", ["FEM", "DMCDM"])
def test_a_trap_in_local_equilibrium_diffuses_with_the_effective_diffusivity_of_Oriani(method):
    """Linear trapping with k = 9e9 1/s and p = 1e9 1/s exchanges far faster than a step of 1 ms,
    so the trap stays at its local equilibrium q = (k/p) c and the solute diffuses with the
    effective diffusivity D/(1 + k/p) of Oriani (1970). The solute follows the exact steps of
    the discrete balance to round-off, and the steps of a storage (1 + k/p) c with no trap to
    the relative difference of order 1/(p dt)."""
    cells, dt, steps, D, k, p = 20, 1e-3, 20, 1.0, 9e9, 1e9
    solution = oriani_slab(method).solve(report="none")
    assert len(solution.times) == steps
    x = solution.coordinates("solute")[:, 0]
    order = numpy.argsort(x)
    solute = solution.field("solute")[order, 0]
    assert solute[0] == 0.0 and solute[-1] == 0.0
    exact = lumped_steps(steps, cells, dt, D, k, p, q0=k / p)
    assert solute[1:-1] == pytest.approx(exact, rel=1e-9, abs=1e-12)
    # The limit of local equilibrium: (1 + k/p) h (c - c_old) + dt (D/h) A c = 0.
    effective = lumped_steps(steps, cells, dt, D / (1.0 + k / p), 0.0, 1.0, q0=0.0)
    assert solute[1:-1] == pytest.approx(effective, rel=1e-4)


def test_a_flux_of_the_wrong_unit_is_refused_with_its_key():
    slab = dualmesh.Problem({"mesh": {"segment": {"length": "1 m", "cells": 4}}})
    model = trapping_model()
    model["flux"] = "-grad(solute)"
    slab.models("trapping", **model)
    slab.properties(
        diffusivity="1 m^2/s",
        trapping_rate={"unit": "1/s", "value": "1 1/s"},
        release_rate={"unit": "1/s", "value": "1 1/s"},
    )
    slab.boundary_conditions("left", solute="1 mol/m^3")
    with pytest.raises(
        dualmesh.InputError, match=r"^models\.trapping: .*the terms disagree in dimension"
    ):
        slab.solve(report="none")


def test_a_flux_of_bare_numbers_takes_the_unit_that_the_storage_fixes():
    """The flux -2 grad(c) of a concentration c in mol/m^3 holds a bare 2, which takes the unit
    m^2/s that the storage c fixes, so the flux c_flux is in mol/(m^2 s) and not in the mol/m^4
    of the formula alone: a boundary value in mol/(m^2 s) is accepted and one in mol/m^4 is
    refused."""
    model = {
        "unknown": {"c": {"unit": "mol/m^3"}},
        "storage": "c",
        "flux": "-2*grad(c)",
        "flux_name": "c_flux",
    }
    mesh = {"segment": {"length": "1 m", "cells": 4}}
    tree = {"mesh": mesh, "models": {"diffusion": model}}
    declared = schema.context(tree, complete=True).quantity_of("c_flux", "c_flux")[0]
    assert declared == units.parse_unit("mol/(m^2*s)")[1]

    accepted = dualmesh.Problem({"mesh": mesh})
    accepted.models("diffusion", **model)
    accepted.boundary_conditions("right", c_flux="[1 mol/(m^2*s)]")

    refused = dualmesh.Problem({"mesh": mesh})
    refused.models("diffusion", **model)
    with pytest.raises(
        dualmesh.InputError, match=r"boundary_conditions\.right\.c_flux: the formula gives the unit"
    ):
        refused.boundary_conditions("right", c_flux="[1 mol/m^4]")
        refused.solve(report="none")


def test_a_rate_of_the_wrong_unit_is_refused_with_its_key():
    slab = dualmesh.Problem({"mesh": {"segment": {"length": "1 m", "cells": 4}}})
    slab.models("trapping", **trapping_model(rate="trapping_rate*solute*release_rate"))
    slab.properties(
        diffusivity="1 m^2/s",
        trapping_rate={"unit": "1/s", "value": "1 1/s"},
        release_rate={"unit": "1/s", "value": "1 1/s"},
    )
    slab.boundary_conditions("left", solute="1 mol/m^3")
    with pytest.raises(
        dualmesh.InputError, match=r"^models\.trapping: .*the rate of state 'trapped'"
    ):
        slab.solve(report="none")


def test_the_stored_amount_equals_the_amount_that_enters_through_the_boundary():
    """A solute enters a slab at J = 1e-3 mol/(m^2 s) through the left face and fills a
    saturable trap of density N, dq/dt = k c (1 - q) - p q with the occupancy q. The right face
    is closed, so the amount stored, the integral of c + N q, is J t at every accepted step,
    whatever the steps. The storage of DMCDM is lumped at the nodes, where the states live, and
    the integral of an expression takes the average of the points of each cell, so on a uniform
    segment the two sum the same values with the same weights."""
    inflow = 1e-3
    slab = dualmesh.Problem(
        {"mesh": {"segment": {"length": "1 m", "cells": 10}}, "method": "DMCDM"}
    )
    slab.models(
        "saturable_trapping",
        unknown={"solute": {"unit": "mol/m^3"}},
        states={
            "occupancy": {
                "unit": "1",
                "initial": 0,
                "rate": "trapping_rate*solute*(1 - occupancy) - release_rate*occupancy",
            }
        },
        expressions={"stored": {"unit": "mol/m^3", "value": "solute + trap_density*occupancy"}},
        storage="stored",
        flux="-diffusivity*grad(solute)",
        flux_name="solute_flux",
    )
    slab.properties(
        trap_density={"unit": "mol/m^3", "value": "10 mol/m^3"},
        trapping_rate={"unit": "m^3/(mol*s)", "value": "1 m^3/(mol*s)"},
        release_rate={"unit": "1/s", "value": "0.1 1/s"},
        diffusivity="0.01 m^2/s",
    )
    slab.initial_conditions(solute="0 mol/m^3")
    slab.boundary_conditions("left", solute_flux="-1e-3 mol/(m^2*s)")
    slab.time(end_time="100 s", time_step="5 s")
    slab.postprocessors("amount", integral="stored")
    slab.postprocessors("solute_amount", integral="solute")
    solution = slab.solve(report="none")
    # The postprocessors hold the start of the run and every accepted step.
    times = numpy.asarray(solution.output_times)
    assert times[0] == 0.0 and times[-1] == pytest.approx(100.0, rel=1e-12)
    assert times.size > 3
    amount = solution.postprocessor("amount")
    assert amount == pytest.approx(inflow * times, rel=1e-8, abs=1e-15)
    assert solution.unit("amount") == solution.unit("solute_amount")
    # The trap holds part of the amount.
    assert solution.postprocessor("solute_amount")[-1] < 0.9 * amount[-1]


def test_a_number_of_the_input_is_a_bare_number_of_a_formula():
    """A number written as a YAML or Python number is the bare number of a formula: an SI value
    that takes the unit of its term. A source of 5 and of "5" solve the same problem, and so do
    an expression {unit: 1/s, value: 2} and {unit: 1/s, value: "2"} that the source reads."""

    def solved(source, rate=None):
        square = dualmesh.Problem(
            {"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [4, 4]}}}
        )
        model = {
            "unknown": {"solute": {"unit": "mol/m^3"}},
            "storage": "solute",
            "flux": "-[1 m^2/s]*grad(solute)",
            "source": source,
        }
        if rate is not None:
            model["expressions"] = {"decay": {"unit": "1/s", "value": rate}}
        square.models("diffusion", **model)
        for side in ("left", "right", "bottom", "top"):
            square.boundary_conditions(side, solute="0 mol/m^3")
        return numpy.asarray(square.solve(report="none").field("solute"))

    assert numpy.array_equal(solved(5), solved("5"))
    decaying = solved("5 - decay*solute", 2)
    assert numpy.array_equal(decaying, solved("5 - decay*solute", "2"))
    assert 0 < numpy.max(decaying) < numpy.max(solved(5))


def test_a_model_declares_SI_units_where_it_is_given():
    """The unknown of a model in mol/L is refused at its unit when the model is given, before a
    boundary condition reads the unknown, since the values of a model are SI."""
    square = dualmesh.Problem({"mesh": {"rectangle": {"size": ["1 m", "1 m"], "cells": [2, 2]}}})
    with pytest.raises(InputError, match=r"^models\.diffusion\.unknown\.solute\.unit: 'mol/L'"):
        square.models(
            "diffusion",
            unknown={"solute": {"unit": "mol/L"}},
            storage="solute",
            flux="-[1 m^2/s]*grad(solute)",
        )
