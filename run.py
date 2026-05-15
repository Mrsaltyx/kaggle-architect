#!/usr/bin/env python3
from __future__ import annotations

import sys

from kaggle_architect.cli import main as kaggle_architect_main


def main(argv: list[str] | None = None) -> int:
    return kaggle_architect_main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
