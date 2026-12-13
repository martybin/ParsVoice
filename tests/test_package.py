"""Package import checks."""

import parsvoice
from parsvoice.cli import build_parser


def test_version() -> None:
    assert parsvoice.__version__ == "0.0.1"


def test_doctor_command_is_registered() -> None:
    parser = build_parser()
    args = parser.parse_args(["doctor"])
    assert args.command == "doctor"
