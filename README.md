# avogadro-surff

The SURFF force field of [ORCA](https://www.faccts.de/orca/) as an energy model
for Avogadro 2. SURFF (Simple, Universal and Robust Force Field) builds its
parameters automatically from the bonds and the total charge, covers the whole
periodic table (elements 1-118), and is fast enough for optimizing proteins:
ORCA 7 takes about 0.3 s for a 640-atom protein and 3 s for 10,000 atoms.

The plugin runs `! SURFF ENGRAD` through the
[OPI](https://github.com/faccts/opi) Python package (`orca-pi`, `import opi`)
and hands the energy and gradient to Avogadro.

## Requirements

**ORCA must be installed separately.** It is free for academic use from
[FACCTs](https://www.faccts.de/orca/) and is not bundled or downloaded by this
plugin. The plugin was written and tested with ORCA 7.0.0.

Tell the plugin where ORCA is in any one of these ways, in OPI's order:

1. The **ORCA executable** option in the model's options dialog in Avogadro.
   It is put in `OPI_ORCA` before OPI looks for ORCA, so it wins over the rest.
2. The `OPI_ORCA` environment variable, set before starting Avogadro.
3. `ORCA_PATH` in the OPI configuration file.
4. `orca` on the `PATH`.

If ORCA cannot be found or does not run, Avogadro shows the reason as an
error from the force field instead of failing silently.

## Options

- **Solvent**: `None` (gas phase) or one of the ALPB implicit solvents that
  ORCA 7 accepts for SURFF: water, acetone, acetonitrile, aniline,
  benzaldehyde, benzene, chloroform, dichloromethane, carbon disulfide,
  dioxane, DMF, DMSO, diethyl ether, ethanol, ethyl acetate, furan,
  hexadecane, hexane, methanol, nitromethane, octanol, water-saturated
  octanol, phenol, THF and toluene.
- **ORCA executable**: see above. Leave empty to use OPI's own lookup.

Total charge comes from the molecule. The spin multiplicity is ignored by
SURFF. Each evaluation is a single-core ORCA job in a private temporary
directory that is removed when the force field is closed.

## Things to know

- **Compare relative energies only.** SURFF energies sit on a total-energy
  scale close to DFT total energies (caffeine is about -680 Eh), not on the
  small scale of most force fields. Differences between conformers or
  geometries of the *same* molecule are meaningful; absolute values are not
  comparable with other force fields.
- **The bonds are fixed when the force field is opened.** SURFF needs the
  connectivity to build its parameters. The plugin writes the bonds Avogadro
  has at that moment to a mol file and passes it to ORCA on every call, so
  the force field keeps describing the molecule you built, however far a
  geometry is stretched or compressed. **After changing bonds (drawing,
  deleting, or adding atoms), open the force field again** so that it picks
  up the new topology. If the molecule has no bonds, SURFF perceives them
  from the first geometry and the plugin keeps that topology for the rest of
  the session.
- Only the connectivity is used from the mol file. SURFF derives its own bond
  types from the connectivity and the total charge, so bond orders and formal
  charges in Avogadro make no difference to the energy (checked with ORCA
  7.0.0).
- ORCA's analytic SURFF gradient is not exactly the derivative of its own
  energy: components differ from finite differences by up to about 2e-5
  Eh/Bohr (0.1 kJ/mol/A). This is how ORCA 7.0.0 behaves, not something the
  plugin adds, and it is harmless for optimization.
- Periodic systems are not supported.

## Licenses

This plugin is released under the BSD-3-Clause license. It depends on
[`orca-pi`](https://pypi.org/project/orca-pi/) (OPI), which is **GPL-3.0**; OPI
is installed as a dependency when the plugin's environment is created and is
not bundled or copied into this package. ORCA itself is separately licensed by
FACCTs.

## Citation

ORCA's `<basename>.bibtex` output for a SURFF job lists only the general ORCA
papers (there is no SURFF-specific entry in ORCA 7.0.0's output). The paper it
marks as essential is:

> Neese, F. Software update: the ORCA program system, version 6.0.
> *WIREs Comput. Mol. Sci.* **2025**, 15(1), e70019.
> doi:[10.1002/wcms.70019](https://doi.org/10.1002/wcms.70019)

```bibtex
@article{RN277,
author = {Neese,F.},
title = {Software update: the ORCA program system, version 6.0},
journal = {WIRES Comput. Molec. Sci.},
volume = {15},
number = {1},
pages = {e70019},
DOI = {10.1002/wcms.70019},
year = {2025},
type = {journal Article}
}
```

ORCA also suggests Neese, *WIREs Comput. Mol. Sci.* **2012**, 2, 73-78
(doi:10.1002/wcms.81) and Neese, Wennmohs, Becker, Riplinger, *J. Chem. Phys.*
**2020**, 152, 224108 (doi:10.1063/5.0004608). Its banner calls the force
field "A Simple, Universal and Robust Force Field, version 1.0.0"; check
FACCTs' ORCA manual for a SURFF reference to cite alongside these.

## Development

```bash
pixi install
OPI_ORCA=/path/to/orca pixi run test
```

Without ORCA the tests that run a calculation are skipped, with the reason
shown; the protocol, option, error-path and mol-file tests still run.

Avogadro starts the model once, as
`pixi run avogadro-surff SURFF --protocol binary-v1`, sends one line of
bootstrap JSON, then exchanges binary frames with it for as long as the model
stays selected.

- **stdout is the protocol.** `_stdio.py` points file descriptor 1 at stderr
  before importing the model, so output from OPI or from ORCA lands on stderr
  instead of corrupting the stream.
- **Units.** Avogadro wants kJ/mol, Angstrom and the gradient dE/dx.
  ORCA's Hartree and Hartree/Bohr are converted in `surff.py`.
- **OPI overhead.** The per-call cost of the OPI path is a few milliseconds
  over a raw ORCA run: the ORCA version check and the JSON property files OPI
  requests by default are switched off (they roughly triple the time of a
  SURFF job), and the result is read from ORCA's `.engrad` file, because ORCA
  prints no SURFF gradient in its `.out` file past 5000 atoms.
- The tests compare caffeine against the ORCA reference energies (-680.0486 Eh
  at charge 0, -679.7465 Eh at +1), check the gradient against finite
  differences with and without solvent, and check that the topology file
  keeps the caffeine force field for a molecule stretched by 40 percent.

## Installing

In Avogadro: **Extensions → Plugin Manager → Install from directory**, and
choose this folder. Please file suggestions and bugs at
<https://github.com/ghutchis/avogadro-surff/issues>.
