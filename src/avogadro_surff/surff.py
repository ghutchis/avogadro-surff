#  This source file is part of the Avogadro project
#  This source code is released under the BSD-3-Clause License, (see "LICENSE").
#  https://github.com/ghutchis/avogadro-surff/

"""SURFF energy model, over the binary-v1 protocol.

The file has two halves. Everything above "the protocol loop" is the model:
it drives ORCA's SURFF force field through the OPI Python package (`orca-pi`),
one `! SURFF ENGRAD` job per request. Everything below is the plumbing every
Avogadro energy plugin shares.

Avogadro works in kJ/mol and Angstrom, and wants the *gradient* dE/dx, not the
force. ORCA reports Hartree and Hartree/Bohr, converted below.
"""

import atexit
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from avogadro.energy import EnergyServer

from .molfile import bonds_from_cjson, formal_charges, write_mol_v3000

# =========================================================================
# The model
# =========================================================================

# CODATA 2018, the values ORCA and OPI use.
_HARTREE_TO_KJ_MOL = 2625.4996394798254
_BOHR_TO_ANGSTROM = 0.529177210903
_GRADIENT_FACTOR = _HARTREE_TO_KJ_MOL / _BOHR_TO_ANGSTROM  # Eh/Bohr -> kJ/mol/A

# ORCA writes <basename>.* and <basename>_* in the working directory, and OPI
# deletes exactly those before every run. The topology file therefore has a
# name that can never match that pattern.
_BASENAME = "surff"
_TOPOLOGY = "topology.mol"

# The friendly labels in customization/surff_options.json, mapped to the ALPB
# names ORCA 7 accepts for SURFF. Every one was checked against ORCA 7.0.0.
SOLVENTS = {
    "Water": "WATER",
    "Acetone": "ACETONE",
    "Acetonitrile": "ACETONITRILE",
    "Aniline": "ANILINE",
    "Benzaldehyde": "BENZALDEHYDE",
    "Benzene": "BENZENE",
    "Chloroform": "CHCL3",
    "Dichloromethane": "CH2CL2",
    "Carbon disulfide": "CS2",
    "Dioxane": "DIOXANE",
    "DMF": "DMF",
    "DMSO": "DMSO",
    "Diethyl ether": "DIETHYLETHER",
    "Ethanol": "ETHANOL",
    "Ethyl acetate": "ETHYLACETATE",
    "Furan": "FURAN",
    "Hexadecane": "HEXADECANE",
    "Hexane": "HEXANE",
    "Methanol": "METHANOL",
    "Nitromethane": "NITROMETHANE",
    "Octanol": "OCTANOL",
    "Octanol (water-saturated)": "WOCTANOL",
    "Phenol": "PHENOL",
    "THF": "THF",
    "Toluene": "TOLUENE",
}


def _make_task(solvent_label):
    """The OPI task for one job: SURFF energy and gradient, optionally ALPB."""
    from opi.simple_tasks.tasks.engrad_task import EngradTask

    if solvent_label and solvent_label != "None":
        orca_name = SOLVENTS.get(solvent_label)
        if orca_name is None:
            raise ValueError(f"Unknown solvent: {solvent_label!r}")
        return EngradTask(
            method="SURFF", solvation_model="ALPB", solvent=orca_name
        )
    return EngradTask(method="SURFF")


def _locate_orca(options, workdir):
    """Point OPI at ORCA and return an error message, or None if it is found.

    A path from the options dialog goes into OPI_ORCA, the first place OPI
    looks. Without one OPI uses its own lookup: OPI_ORCA already in the
    environment, the OPI config file, then `orca` on the PATH. Constructing a
    Runner is what makes OPI resolve (and validate) the installation.
    """
    path = str(options.get("orca_executable") or "").strip()
    if path:
        os.environ["OPI_ORCA"] = os.path.expanduser(path)

    try:
        from opi.execution.core import Runner

        Runner(working_dir=workdir)
    except Exception as error:  # noqa: BLE001
        where = f" at {path}" if path else ""
        return (
            f"Could not find or use ORCA{where}: {error}. Install ORCA 7 or "
            "later, then set the 'ORCA executable' option, the OPI_ORCA "
            "environment variable, or put orca on the PATH."
        )
    return None


def _prepare(mol_cjson, options, charge=0):
    """Everything that does not change as the geometry moves."""
    numbers = [int(z) for z in mol_cjson["atoms"]["elements"]["number"]]
    coords = np.array(
        mol_cjson["atoms"]["coords"]["3d"], dtype=float
    ).reshape(-1, 3)
    num_atoms = len(numbers)

    # A temporary directory per process, removed when the process ends.
    tmp = tempfile.TemporaryDirectory(prefix="avogadro-surff-")
    atexit.register(tmp.cleanup)
    workdir = Path(tmp.name)

    model = {
        "numbers": numbers,
        "num_atoms": num_atoms,
        "charge": int(round(float(charge))),
        "tmp": tmp,
        "workdir": workdir,
        "topology": None,
        "error": None,
        "task": None,
    }

    # SURFF builds its force field from the connectivity. Take it from the
    # bonds Avogadro has, so that it describes the molecule the user built and
    # does not change when a geometry is stretched or compressed. Without
    # bonds the first evaluation lets SURFF perceive them (see _evaluate).
    pairs, orders = bonds_from_cjson(mol_cjson)
    if pairs:
        topology = workdir / _TOPOLOGY
        write_mol_v3000(
            topology,
            numbers,
            coords,
            pairs,
            orders,
            formal_charges(mol_cjson),
        )
        model["topology"] = topology

    model["error"] = _locate_orca(options, workdir)
    if model["error"] is None:
        try:
            model["task"] = _make_task(options.get("solvent"))
        except Exception as error:  # noqa: BLE001
            model["error"] = str(error)
    return model


def _multiplicity(numbers, charge):
    """Lowest multiplicity consistent with the electron count.

    SURFF ignores the spin, but OPI still warns when the multiplicity has the
    wrong parity for the number of electrons.
    """
    return 1 if (sum(numbers) - charge) % 2 == 0 else 2


def _failure(calculator):
    """A readable reason an ORCA job produced no result."""
    try:
        message = calculator.get_output().error_message()
    except Exception:  # noqa: BLE001
        message = None
    return "ORCA SURFF calculation failed" + (f": {message}" if message else "")


def _read_engrad(path):
    """Energy (Eh) and flat gradient (Eh/Bohr) from an ORCA .engrad file."""
    try:
        with open(path, encoding="utf-8") as handle:
            numbers = [
                line.split()[0]
                for line in handle
                if line.strip() and not line.lstrip().startswith("#")
            ]
        values = [float(word) for word in numbers]
        count = int(values[0])
        energy = values[1]
        gradient = np.array(values[2 : 2 + 3 * count], dtype=np.float64)
    except (OSError, ValueError, IndexError) as error:
        raise RuntimeError(f"Could not read the ORCA result: {error}") from error
    if gradient.size != 3 * count or not np.all(np.isfinite(gradient)):
        raise RuntimeError("ORCA returned an incomplete or non-finite gradient")
    if not np.isfinite(energy):
        raise RuntimeError("ORCA returned a non-finite energy")
    return energy, gradient


def _evaluate(model, coords):
    """Energy and dE/dx, in kJ/mol and kJ/mol/Angstrom.

    coords has shape (num_atoms, 3) in Angstrom.
    """
    if model["error"]:
        raise RuntimeError(model["error"])

    from opi.input.blocks import BlockSurff
    from opi.input.structures import Structure

    task = model["task"]
    numbers = model["numbers"]
    charge = model["charge"]

    structure = Structure.from_lists(
        numbers,
        [(float(x), float(y), float(z)) for x, y, z in coords],
        charge=charge,
        multiplicity=_multiplicity(numbers, charge),
    )

    # Removes the previous <basename>.* files; the topology file survives.
    workdir = task.prepare_working_dir(model["workdir"], basename=_BASENAME)
    # The ORCA version check costs about as much as the calculation itself.
    calculator = task.make_calculator(
        _BASENAME, structure, workdir, 1, version_check=False
    )
    if model["topology"] is not None:
        # A relative name: ORCA runs in the working directory, and the path of
        # a temporary directory may contain characters ORCA cannot read.
        calculator.input.add_blocks(BlockSurff(topofile=_TOPOLOGY))

    # SURFF has no orbitals, so the property and gbw JSON files OPI asks ORCA
    # for are useless here, and orca_2json crashes on large molecules.
    calculator.json_via_input = False

    if not task.execute(calculator):
        raise RuntimeError(_failure(calculator))

    # ORCA prints no SURFF gradient in the .out file past 5000 atoms, so read
    # the .engrad file, which always has it (and 12 decimals of it).
    energy, gradient = _read_engrad(workdir / f"{_BASENAME}.engrad")
    if gradient.size != 3 * model["num_atoms"]:
        raise RuntimeError(
            f"ORCA returned {gradient.size // 3} gradient rows for "
            f"{model['num_atoms']} atoms"
        )

    if model["topology"] is None:
        # No bonds came from Avogadro: keep SURFF's own perception from this
        # first geometry for the rest of the session. Copying it under a
        # stable name also keeps it out of the per-call cleanup.
        perceived = workdir / f"{_BASENAME}.topo.mol"
        if perceived.exists():
            shutil.copyfile(perceived, workdir / _TOPOLOGY)
            model["topology"] = workdir / _TOPOLOGY

    return (
        float(energy) * _HARTREE_TO_KJ_MOL,
        gradient.reshape(-1, 3) * _GRADIENT_FACTOR,
    )


# =========================================================================
# The protocol loop
# =========================================================================


def _respond(model, request):
    """Answer one request with exactly one response frame."""
    # Every request costs one ORCA job, so the energy and the gradient always
    # come from the same evaluation; the plain energy request just drops the
    # gradient.
    energy, gradient = _evaluate(model, request.coords)
    if request.wants_energy_and_gradient:
        request.send_energy_and_gradient(energy, gradient)
    elif request.wants_gradient:
        request.send_gradient(gradient)
    else:
        request.send_energy(energy)


def run(protocol_out):
    """Serve requests, writing response frames to `protocol_out`."""
    # Avogadro sends one compact JSON line, then switches the same pipe to
    # binary frames. Read it from sys.stdin.buffer rather than sys.stdin: the
    # text wrapper reads ahead, and would swallow the first binary frame.
    bootstrap = json.loads(sys.stdin.buffer.readline())
    mol_cjson = bootstrap["cjson"]
    # Option keys are the JSON keys of customization/surff_options.json;
    # normalizing them also accepts the display labels.
    options = {
        str(key).strip().lower().replace(" ", "_"): value
        for key, value in (bootstrap.get("options") or {}).items()
    }

    # SURFF depends on the total charge; the spin is ignored by the force
    # field. bootstrap["selectedAtoms"] is not used.
    model = _prepare(mol_cjson, options, bootstrap.get("charge", 0) or 0)

    try:
        # The loop ends when Avogadro closes stdin, which is how the model gets
        # unloaded. Only frames are written to protocol_out; stdout itself now
        # points at stderr, which is where ORCA's output goes too.
        with EnergyServer(
            sys.stdin.buffer, protocol_out, model["num_atoms"]
        ) as server:
            for request in server.requests():
                try:
                    _respond(model, request)
                except Exception as error:  # noqa: BLE001
                    # Report the failure in-band and keep serving. Letting the
                    # exception escape kills the process, and Avogadro sees
                    # only a model that stopped answering.
                    request.send_error(str(error))
    finally:
        model["tmp"].cleanup()
