"""Tests for the SURFF energy model in avogadro-surff.

Everything that runs ORCA is marked `requires_orca` and is skipped, with the
reason shown, when OPI cannot find an ORCA installation. Point OPI at one with
the OPI_ORCA environment variable (or put orca on the PATH) to run them all.
"""

import copy
import io
import json
import subprocess

import numpy as np
import pytest

from avogadro.energy import (
    FLAG_REQUEST_ENERGY_AND_GRADIENT,
    FLAG_REQUEST_GRADIENT,
    FLAG_RESPONSE_ERROR,
    read_frame,
)

from conftest import (
    _LAUNCH,
    DATA,
    IDENTIFIER,
    NOISY_LAUNCH,
    ORCA,
    coordinates,
    exchange,
    request_frame,
    requires_orca,
    with_options,
)

HARTREE_TO_KJ_MOL = 2625.4996394798254

# ORCA 7.0.0's analytic SURFF gradient is not exactly the derivative of its
# energy: components differ from central differences by up to about 2e-5
# Eh/Bohr (0.1 kJ/mol/A), and that does not shrink with the step or with
# tighter SURFF thresholds. So the tolerance is looser than for a smooth
# model, yet still tight enough to catch a sign error or a unit mistake,
# which change a component by 100% or by a factor of thousands.
FD_TOLERANCE = {"rel": 5e-3, "abs": 0.15}

# FINAL SINGLE POINT ENERGY of caffeine (ORCA example exmp068, ORCA 7.0.0).
CAFFEINE_ENERGY = {
    0: -680.048591582891,
    1: -679.746521699521,
}


def hartree(kj_mol):
    return kj_mol / HARTREE_TO_KJ_MOL


# --- Without ORCA ----------------------------------------------------------


def test_a_bad_orca_path_is_a_protocol_error_not_a_crash(water, tmp_path):
    bad = with_options(water, orca_executable=str(tmp_path / "no" / "orca"))

    with pytest.raises(AssertionError, match="ORCA"):
        exchange(bad, [(coordinates(water), 0)])
    # The failure came back as a well-formed error frame on the protocol
    # stream, and the process then exited normally (exchange() checks both).


def run_raw(bootstrap, requests, launch=None):
    """Run the model and return (stdout frames reader, stderr text).

    Unlike exchange() this does not decode the responses, so it can look at
    error frames and at exactly what reached stdout.
    """
    stdin = json.dumps(bootstrap).encode() + b"\n"
    for coords in requests:
        stdin += request_frame(coords, 0)
    done = subprocess.run(
        (launch or _LAUNCH) + [IDENTIFIER, "--protocol", "binary-v1"],
        input=stdin,
        capture_output=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    return io.BytesIO(done.stdout), done.stderr.decode("utf-8", "replace")


def test_the_model_keeps_answering_after_an_orca_error(water, tmp_path):
    """One failed request must not take the session down."""
    bad = with_options(water, orca_executable=str(tmp_path / "orca"))
    coords = coordinates(water)

    stream, _ = run_raw(bad, [coords, coords])
    for _ in range(2):
        frame = read_frame(stream)
        assert frame is not None
        assert frame.flags & FLAG_RESPONSE_ERROR
        assert b"ORCA" in frame.payload
    assert not stream.read()


def test_noise_is_diverted_even_when_orca_is_missing(water, tmp_path):
    """A dependency printing on import must not corrupt the error frame."""
    bad = with_options(water, orca_executable=str(tmp_path / "orca"))

    stream, stderr = run_raw(bad, [coordinates(water)], launch=NOISY_LAUNCH)
    frame = read_frame(stream)  # raises unless the AVB1 magic comes first
    assert frame.flags & FLAG_RESPONSE_ERROR
    assert not stream.read()
    assert "Downloading model weights" in stderr


def test_the_temporary_directory_is_removed_on_exit(water, tmp_path, monkeypatch):
    for variable in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(variable, str(tmp_path))
    bad = with_options(water, orca_executable=str(tmp_path / "orca"))

    with pytest.raises(AssertionError):
        exchange(bad, [(coordinates(water), 0)])
    assert not list(tmp_path.glob("avogadro-surff-*"))


def test_solvent_menu_matches_the_orca_names():
    from avogadro_surff.surff import SOLVENTS

    options = json.loads(
        (
            DATA.parent.parent
            / "src"
            / "avogadro_surff"
            / "customization"
            / "surff_options.json"
        ).read_text(encoding="utf-8")
    )
    values = options["solvent"]["values"]
    assert values[0] == "None"
    assert options["solvent"]["default"] == 0
    assert sorted(values[1:]) == sorted(SOLVENTS)
    assert options["orca_executable"]["type"] == "filePath"
    assert options["orca_executable"]["default"] == ""


def test_mol_file_has_the_bootstrap_bonds_and_charges(tmp_path):
    from avogadro_surff.molfile import (
        bonds_from_cjson,
        formal_charges,
        write_mol_v3000,
    )

    cjson = {
        "atoms": {
            "elements": {"number": [7, 1, 1, 1, 1]},
            "coords": {"3d": [0.0] * 15},
            "formalCharges": [1, 0, 0, 0, 0],
        },
        # A duplicate (reversed) bond, a self bond and an out-of-range bond
        # are all dropped; a missing order becomes a single bond.
        "bonds": {
            "connections": {"index": [0, 1, 0, 2, 3, 0, 4, 4, 0, 9, 1, 0]},
            "order": [1, 2, 1],
        },
    }
    pairs, orders = bonds_from_cjson(cjson)
    assert pairs == [(0, 1), (0, 2), (3, 0)]
    assert orders == [1, 2, 1]

    path = tmp_path / "t.mol"
    write_mol_v3000(
        path, [7, 1, 1, 1, 1], np.zeros((5, 3)), pairs, orders, formal_charges(cjson)
    )
    text = path.read_text(encoding="utf-8")
    assert "V3000" in text
    assert "M  V30 COUNTS 5 3 0 0 0" in text
    assert "M  V30 1 N 0.000000 0.000000 0.000000 0 CHG=1" in text
    assert "M  V30 2 2 1 3" in text


def test_a_molecule_over_999_atoms_can_be_written(tmp_path):
    """V2000 cannot hold this; V3000 can."""
    from avogadro_surff.molfile import write_mol_v3000

    count = 1500
    pairs = [(i, i + 1) for i in range(count - 1)]
    path = tmp_path / "big.mol"
    write_mol_v3000(path, [6] * count, np.zeros((count, 3)), pairs)
    assert f"COUNTS {count} {count - 1} 0 0 0" in path.read_text(encoding="utf-8")


# --- With ORCA -------------------------------------------------------------


@requires_orca
def test_energy_request_returns_a_finite_number(water):
    (energy,) = exchange(water, [(coordinates(water), 0)])

    assert isinstance(energy, float)
    assert np.isfinite(energy)


@requires_orca
def test_stray_stdout_output_does_not_corrupt_the_protocol(water):
    # exchange() decodes frames strictly, so this fails if any of the noise,
    # or anything ORCA itself writes to stdout, reaches the protocol stream
    # before, between or after the frames. The model then runs real ORCA jobs.
    coords = coordinates(water)
    energy, fused = exchange(
        water,
        [(coords, 0), (coords, FLAG_REQUEST_ENERGY_AND_GRADIENT)],
        launch=NOISY_LAUNCH,
    )

    assert np.isfinite(energy)
    assert fused[0] == pytest.approx(energy)
    # The noise was diverted to stderr rather than dropped.
    assert "Downloading model weights" in exchange.stderr


@requires_orca
def test_gradient_has_one_vector_per_atom(water):
    coords = coordinates(water)
    (gradient,) = exchange(water, [(coords, FLAG_REQUEST_GRADIENT)])

    assert gradient.shape == coords.shape
    assert np.all(np.isfinite(gradient))


@requires_orca
def test_fused_request_agrees_with_the_separate_ones(water):
    coords = coordinates(water)
    energy, gradient, fused = exchange(
        water,
        [
            (coords, 0),
            (coords, FLAG_REQUEST_GRADIENT),
            (coords, FLAG_REQUEST_ENERGY_AND_GRADIENT),
        ],
    )

    assert fused[0] == pytest.approx(energy)
    assert fused[1] == pytest.approx(gradient)


@requires_orca
def test_the_model_stays_up_across_requests(water):
    """Avogadro reuses one process for a whole optimization."""
    coords = coordinates(water)
    stretched = coords.copy()
    stretched[1] *= 1.1

    first, second, again = exchange(
        water, [(coords, 0), (stretched, 0), (coords, 0)]
    )

    assert first != pytest.approx(second)
    # No state leaks between requests: the same geometry gives the same energy.
    assert first == pytest.approx(again)


@requires_orca
def test_energy_is_translation_invariant(water):
    coords = coordinates(water)
    here, there = exchange(water, [(coords, 0), (coords + 3.0, 0)])

    assert here == pytest.approx(there, abs=1e-6)


@requires_orca
@pytest.mark.parametrize("charge", [0, 1])
def test_absolute_energy_of_caffeine(caffeine, charge):
    """Guards the unit conversion, which a finite-difference test cannot see.

    SURFF energies sit on a scale close to DFT total energies, so caffeine is
    about -680 Eh, not a few hundred kJ/mol.
    """
    caffeine["charge"] = charge
    (energy,) = exchange(caffeine, [(coordinates(caffeine), 0)])

    assert hartree(energy) == pytest.approx(CAFFEINE_ENERGY[charge], abs=1e-5)


@requires_orca
def test_absolute_energy_without_bonds_matches_the_bonded_one(caffeine):
    """SURFF's own perception of the equilibrium geometry is the same molecule."""
    bonded = coordinates(caffeine)
    bondless = copy.deepcopy(caffeine)
    del bondless["cjson"]["bonds"]

    (with_bonds,) = exchange(caffeine, [(bonded, 0)])
    (without,) = exchange(bondless, [(bonded, 0)])

    assert with_bonds == pytest.approx(without, abs=1e-6)


def _finite_difference(bootstrap, components, step=1.0e-3):
    """Analytic and central-difference gradients for chosen coordinates."""
    coords = coordinates(bootstrap)
    requests = [(coords, FLAG_REQUEST_GRADIENT)]
    for atom, axis in components:
        for sign in (+1, -1):
            displaced = coords.copy()
            displaced[atom, axis] += sign * step
            requests.append((displaced, 0))

    results = exchange(bootstrap, requests)
    analytic = np.array([results[0][atom, axis] for atom, axis in components])
    energies = results[1:]
    numerical = np.array(
        [
            (energies[2 * k] - energies[2 * k + 1]) / (2.0 * step)
            for k in range(len(components))
        ]
    )
    return analytic, numerical


# Atoms that matter: a carbonyl C and O, a ring N, a methyl H.
CAFFEINE_COMPONENTS = [(6, 0), (7, 1), (12, 2), (14, 0), (14, 2)]


@requires_orca
def test_gradient_matches_finite_differences(caffeine):
    """The gradient is dE/dx, not the force. A sign error shows up here."""
    analytic, numerical = _finite_difference(caffeine, CAFFEINE_COMPONENTS)

    assert np.all(np.abs(analytic) > 1.0)  # a meaningful comparison
    assert analytic == pytest.approx(numerical, **FD_TOLERANCE)


@requires_orca
def test_gradient_matches_finite_differences_with_water_alpb(caffeine):
    solvated = with_options(caffeine, solvent="Water")

    analytic, numerical = _finite_difference(solvated, CAFFEINE_COMPONENTS)
    assert analytic == pytest.approx(numerical, **FD_TOLERANCE)

    # The solvent is really in the calculation: it lowers the energy.
    (gas,) = exchange(caffeine, [(coordinates(caffeine), 0)])
    (wet,) = exchange(solvated, [(coordinates(caffeine), 0)])
    assert wet < gas


@requires_orca
def test_water_gradient_matches_finite_differences_in_full(water):
    coords = coordinates(water)
    analytic, numerical = _finite_difference(
        water, [(a, x) for a in range(len(coords)) for x in range(3)]
    )
    assert analytic == pytest.approx(numerical, **FD_TOLERANCE)


@requires_orca
def test_net_force_is_zero(caffeine):
    """SURFF is translation invariant, so the gradient sums to zero."""
    (gradient,) = exchange(caffeine, [(coordinates(caffeine), FLAG_REQUEST_GRADIENT)])

    assert gradient.sum(axis=0) == pytest.approx(0.0, abs=1e-3)


@requires_orca
def test_an_unknown_solvent_is_a_protocol_error(water):
    with pytest.raises(AssertionError, match="Unknown solvent"):
        exchange(with_options(water, solvent="Mercury"), [(coordinates(water), 0)])


@requires_orca
def test_every_menu_solvent_is_accepted_by_orca(water):
    """Each ALPB name in the options menu runs, and each changes the energy."""
    from avogadro_surff.surff import SOLVENTS

    coords = coordinates(water)
    (gas,) = exchange(water, [(coords, 0)])
    for label in SOLVENTS:
        (wet,) = exchange(with_options(water, solvent=label), [(coords, 0)])
        assert wet != pytest.approx(gas, abs=1e-9), label


# --- Topology --------------------------------------------------------------


@requires_orca
def test_the_topology_is_fixed_by_the_bonds_avogadro_sent(caffeine):
    """A strongly distorted caffeine keeps the caffeine force field.

    Perceiving bonds from coordinates stretched by 40% would build a force
    field for a different molecule. With the bonds Avogadro sent the energy is
    the one of caffeine, distorted.
    """
    distorted = coordinates(caffeine) * 1.4
    bondless = copy.deepcopy(caffeine)
    del bondless["cjson"]["bonds"]

    (with_topology,) = exchange(caffeine, [(distorted, 0)])
    (perceived,) = exchange(bondless, [(distorted, 0)])

    assert with_topology != pytest.approx(perceived, abs=1.0)
    # The same caffeine force field the undistorted geometry perceives.
    assert hartree(with_topology) == pytest.approx(-674.866453777829, abs=1e-5)
    assert hartree(perceived) == pytest.approx(-669.985940589391, abs=1e-5)


@requires_orca
def test_without_bonds_the_first_perceived_topology_is_reused(caffeine):
    """No bonds: SURFF's own topology file is kept for the whole session."""
    equilibrium = coordinates(caffeine)
    distorted = equilibrium * 1.4
    bondless = copy.deepcopy(caffeine)
    del bondless["cjson"]["bonds"]

    first, second, third = exchange(
        bondless, [(equilibrium, 0), (distorted, 0), (equilibrium, 0)]
    )

    # The distorted geometry now uses the caffeine topology perceived from the
    # first call, not a topology perceived from the distorted geometry.
    assert hartree(first) == pytest.approx(CAFFEINE_ENERGY[0], abs=1e-5)
    assert hartree(second) == pytest.approx(-674.866453777829, abs=1e-5)
    assert third == pytest.approx(first)


@requires_orca
def test_bond_orders_and_formal_charges_do_not_change_the_energy(caffeine):
    """Documents what SURFF does with the mol file: connectivity only.

    The orders and formal charges are written for completeness, but SURFF
    derives its own bond types from the connectivity and the total charge.
    """
    coords = coordinates(caffeine)

    single = copy.deepcopy(caffeine)
    single["cjson"]["bonds"]["order"] = [1] * len(single["cjson"]["bonds"]["order"])
    charged = copy.deepcopy(caffeine)
    charged["cjson"]["atoms"]["formalCharges"] = [0, 1] + [0] * 22

    reference, one, two = (
        exchange(caffeine, [(coords, 0)])[0],
        exchange(single, [(coords, 0)])[0],
        exchange(charged, [(coords, 0)])[0],
    )
    assert one == pytest.approx(reference, abs=1e-6)
    assert two == pytest.approx(reference, abs=1e-6)


@requires_orca
def test_removing_a_bond_does_change_the_energy(caffeine):
    """The control for the test above: connectivity is what SURFF reads."""
    coords = coordinates(caffeine)
    fewer = copy.deepcopy(caffeine)
    fewer["cjson"]["bonds"]["connections"]["index"] = fewer["cjson"]["bonds"][
        "connections"
    ]["index"][2:]
    fewer["cjson"]["bonds"]["order"] = fewer["cjson"]["bonds"]["order"][1:]

    (full,) = exchange(caffeine, [(coords, 0)])
    (partial,) = exchange(fewer, [(coords, 0)])
    assert partial != pytest.approx(full, abs=1.0)


# --- The ORCA path option --------------------------------------------------


@requires_orca
def test_the_orca_option_is_used_when_nothing_else_finds_orca(
    water, monkeypatch, tmp_path
):
    """A path from the options dialog is enough on its own."""
    monkeypatch.delenv("OPI_ORCA", raising=False)
    # An empty PATH, so that `orca` cannot be found any other way. A config
    # file with ORCA_PATH would still win over the PATH, which is OPI's order.
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("OPI_CONFIG", str(tmp_path / "none"))

    # Running the interpreter by its full path, as conftest does, still works
    # with an empty PATH.
    good = with_options(water, orca_executable=ORCA)
    (energy,) = exchange(good, [(coordinates(water), 0)])
    assert np.isfinite(energy)
