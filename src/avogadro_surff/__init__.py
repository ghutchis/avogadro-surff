#  This source file is part of the Avogadro project
#  This source code is released under the BSD-3-Clause License, (see "LICENSE").
#  https://github.com/ghutchis/avogadro-surff/

"""Entry point for the avogadro-surff plugin.

Avogadro calls this as:
    avogadro-surff <identifier> --protocol binary-v1 [--lang <locale>] [--debug]

with the molecule bootstrap JSON on stdin as one compact line, followed by
binary coordinate frames for as long as the model stays loaded.
"""

import argparse

from . import _stdio


def main():
    parser = argparse.ArgumentParser("avogadro-surff")
    # Avogadro always passes the feature identifier as the first argument.
    parser.add_argument("feature")
    # Every plugin must accept these without crashing, even if it ignores them.
    parser.add_argument("--lang", nargs="?", default="en")
    parser.add_argument("--debug", action="store_true")
    # Sent for any energy model declaring protocol = "binary-v1".
    parser.add_argument("--protocol", nargs="?", default="binary-v1")
    args = parser.parse_args()

    # Handlers are imported inside each branch so that a slow dependency is
    # only loaded by the feature that actually needs it.
    match args.feature:
        case "SURFF":
            # Claim the protocol stream before importing the model, whose
            # dependencies may print as they load.
            protocol_out = _stdio.claim_stdout()
            from .surff import run

            run(protocol_out)
