#!/usr/bin/env python3
"""Custom Softstrip Tool - entry point.

    python main.py                 graphical interface (PySide6)
    python main.py encode ...      command line (also: decode, verify, stress, cli)
"""

import sys


def _main():
    # No arguments (or "gui") -> desktop app; any other sub-command -> the original CLI.
    if len(sys.argv) == 1 or sys.argv[1] == "gui":
        from softstrip.gui.app import run
        return run()
    from softstrip.cli import main
    return main()


if __name__ == "__main__":
    sys.exit(_main())
