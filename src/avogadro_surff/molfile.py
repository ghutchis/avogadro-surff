#  This source file is part of the Avogadro project
#  This source code is released under the BSD-3-Clause License, (see "LICENSE").
#  https://github.com/ghutchis/avogadro-surff/

"""Write the bootstrap molecule as an MDL V3000 mol file.

SURFF reads a mol file through `%surff topofile` to fix the connectivity, so
the force field keeps describing the molecule the user drew rather than
whatever bonds ORCA would perceive from the current geometry. V3000 is used
because V2000 cannot hold more than 999 atoms or bonds.
"""

import numpy as np

# Element symbols indexed by atomic number; index 0 is unused.
_SYMBOLS = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co "
    "Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb "
    "Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re "
    "Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es "
    "Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()


def symbol(atomic_number):
    """Element symbol for an atomic number, or "X" when out of range."""
    number = int(atomic_number)
    if 0 < number < len(_SYMBOLS):
        return _SYMBOLS[number]
    return "X"


def bonds_from_cjson(mol_cjson):
    """Return (pairs, orders) from a CJSON molecule.

    `pairs` is a list of (begin, end) 0-based atom indices and `orders` the
    matching bond orders. Bonds that reference a missing atom, join an atom to
    itself or are duplicated are dropped, and a missing or invalid order
    becomes a single bond. Both lists are empty for a molecule without bonds.
    """
    count = len(mol_cjson.get("atoms", {}).get("elements", {}).get("number", []))
    bonds = mol_cjson.get("bonds") or {}
    flat = (bonds.get("connections") or {}).get("index") or []
    orders = bonds.get("order") or []

    pairs, kept_orders, seen = [], [], set()
    for k in range(len(flat) // 2):
        begin, end = int(flat[2 * k]), int(flat[2 * k + 1])
        if begin == end or not (0 <= begin < count) or not (0 <= end < count):
            continue
        key = (min(begin, end), max(begin, end))
        if key in seen:
            continue
        seen.add(key)
        order = int(orders[k]) if k < len(orders) else 1
        pairs.append((begin, end))
        kept_orders.append(order if 1 <= order <= 3 else 1)
    return pairs, kept_orders


def formal_charges(mol_cjson):
    """Per-atom formal charges from `atoms.formalCharges`, or None."""
    charges = (mol_cjson.get("atoms") or {}).get("formalCharges")
    count = len(mol_cjson.get("atoms", {}).get("elements", {}).get("number", []))
    if not charges or len(charges) != count:
        return None
    if not any(int(c) for c in charges):
        return None
    return [int(c) for c in charges]


def write_mol_v3000(path, numbers, coords, pairs, orders=None, charges=None):
    """Write a V3000 mol file with atoms in the order given.

    `coords` is (N, 3) in Angstrom. The atom order must match the ORCA input,
    which is why the caller passes the same arrays to both.
    """
    numbers = [int(z) for z in numbers]
    coords = np.asarray(coords, dtype=float).reshape(-1, 3)
    if orders is None:
        orders = [1] * len(pairs)

    lines = [
        "",
        "  avogadro-surff topology",
        "",
        "  0  0  0     0  0            999 V3000",
        "M  V30 BEGIN CTAB",
        f"M  V30 COUNTS {len(numbers)} {len(pairs)} 0 0 0",
        "M  V30 BEGIN ATOM",
    ]
    for index, (z, xyz) in enumerate(zip(numbers, coords), start=1):
        line = (
            f"M  V30 {index} {symbol(z)} "
            f"{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f} 0"
        )
        if charges is not None and charges[index - 1]:
            line += f" CHG={charges[index - 1]}"
        lines.append(line)
    lines += ["M  V30 END ATOM", "M  V30 BEGIN BOND"]
    for index, ((begin, end), order) in enumerate(zip(pairs, orders), start=1):
        lines.append(f"M  V30 {index} {order} {begin + 1} {end + 1}")
    lines += ["M  V30 END BOND", "M  V30 END CTAB", "M  END", ""]

    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))
