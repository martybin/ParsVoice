"""Allow ``python -m parsvoice`` to run the command-line interface."""

from parsvoice.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
