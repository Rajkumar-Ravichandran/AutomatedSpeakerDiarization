"""Score one diarization CSV against a reference RTTM file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from diarization_metrics import (
    read_pipeline_csv,
    read_rttm,
    read_uem,
    score_diarization,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure speaker diarization with duration-weighted DER."
    )
    parser.add_argument(
        "--reference", required=True, type=Path, help="Reference RTTM file."
    )
    parser.add_argument(
        "--hypothesis", required=True, type=Path, help="Pipeline CSV file."
    )
    parser.add_argument(
        "--uri", help="RTTM recording ID when the file has multiple recordings."
    )
    parser.add_argument(
        "--channel", help="RTTM/UEM channel when the recording has multiple channels."
    )
    parser.add_argument(
        "--collar-seconds",
        type=float,
        default=0.0,
        help="Total time excluded around each reference turn boundary (default: 0).",
    )
    parser.add_argument(
        "--uem", type=Path, help="Optional four-field UEM file to limit scored time."
    )
    parser.add_argument(
        "--output", type=Path, help="Write JSON to this path instead of stdout."
    )
    args = parser.parse_args()

    try:
        report = score_diarization(
            read_rttm(args.reference, uri=args.uri, channel=args.channel),
            read_pipeline_csv(args.hypothesis),
            collar_seconds=args.collar_seconds,
            scoring_regions=(
                read_uem(args.uem, uri=args.uri, channel=args.channel)
                if args.uem
                else None
            ),
        )
        report["recording_id_filter"] = args.uri
        report["channel_filter"] = args.channel
    except (OSError, UnicodeError, ValueError) as error:
        parser.error(str(error))
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
