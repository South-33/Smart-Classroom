"""Retired standalone AdaFace batch probe.

AdaFace batch timing is part of the canonical synthetic compute harness now.
Use, for example:

    dev.ps1 jetson compute benchmark --stages adaface --counts 1,2,3,4

Keeping this tiny tombstone makes old agent notes/search results self-explanatory
without preserving a second benchmark implementation.
"""

from __future__ import annotations


def main() -> None:
    raise SystemExit(
        "Retired: use 'dev.ps1 jetson compute benchmark --stages adaface --counts 1,2,3,4'."
    )


if __name__ == "__main__":
    main()
