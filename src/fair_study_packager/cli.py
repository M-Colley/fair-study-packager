"""Command-line interface for transcript scrubbing and FAIR package verification."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .packager import verify_fair_study_package
from .transcript_anonymizer import scrub_transcript_payload


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``fair-study-packager`` command-line interface."""
    parser = argparse.ArgumentParser(
        prog="fair-study-packager",
        description=(
            "De-identify study transcripts and verify FAIR RO-Crate, Frictionless, "
            "and DataCite v4.5 packages."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    scrub_cmd = sub.add_parser("scrub-transcript", help="Scrub PII from a transcript")
    scrub_cmd.add_argument("input", type=Path, help="Input .json/.vtt/.srt/.txt file")
    scrub_cmd.add_argument("-o", "--output", type=Path, required=True)
    scrub_cmd.add_argument(
        "--name",
        action="append",
        default=[],
        help="Participant or speaker name to pseudonymize (repeatable)",
    )
    scrub_cmd.add_argument(
        "--location",
        action="append",
        default=[],
        help="Custom location token to redact (repeatable)",
    )

    verify_cmd = sub.add_parser("verify", help="Verify an emitted FAIR study directory")
    verify_cmd.add_argument("package_dir", type=Path)

    args = parser.parse_args(list(argv) if argv is not None else sys.argv[1:])
    if args.command == "scrub-transcript":
        src: Path = args.input
        dst: Path = args.output
        cleaned, summary = scrub_transcript_payload(
            src.read_text(encoding="utf-8"),
            format_hint=src.suffix,
            known_names=args.name,
            custom_locations=args.location,
        )
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(cleaned, encoding="utf-8")
        print(json.dumps(summary.to_dict()))
        return 0

    if args.command == "verify":
        res = verify_fair_study_package(args.package_dir)
        print(json.dumps(res))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
