"""Allow ``python -m cadelyt``."""

from cadelyt.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
