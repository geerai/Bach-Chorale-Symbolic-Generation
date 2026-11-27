#!/usr/bin/env python3
"""Extract the embedded figures and WAV examples from the exported workbook.

The original course notebook was exported as a self-contained HTML file.  This
utility converts the base64 data URIs into normal, reviewable website assets.
The extraction order is fixed by the notebook and documented below.
"""

from __future__ import annotations

import argparse
import base64
import re
from pathlib import Path


IMAGE_NAMES = [
    "dataset-exploration.png",
    "task1-training-curves.png",
    "task1-generated-soprano.png",
    "task1-evaluation.png",
    "task2-training-curves.png",
    "task2-reference-vs-generated.png",
    "task2-evaluation.png",
    "full-pipeline-generated-chorale.png",
]

AUDIO_NAMES = [
    "bach-reference.wav",
    "task1-generated-soprano.wav",
    "task2-bach-reference.wav",
    "task2-generated-harmonization.wav",
    "pipeline-generated-soprano.wav",
    "pipeline-generated-chorale.wav",
]


def extract_data_uris(source: str, media_type: str, element: str) -> list[bytes]:
    pattern = (
        rf"<{element}[^>]+src=\"data:{re.escape(media_type)};base64,([^\"]+)\""
    )
    return [base64.b64decode(match) for match in re.findall(pattern, source)]


def write_assets(payloads: list[bytes], names: list[str], output_dir: Path) -> None:
    if len(payloads) != len(names):
        raise ValueError(
            f"Expected {len(names)} assets, found {len(payloads)} in workbook"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in zip(names, payloads, strict=True):
        path = output_dir / name
        path.write_bytes(payload)
        print(f"wrote {path} ({len(payload):,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--site-assets", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()

    html = args.workbook.read_text(encoding="utf-8", errors="replace")
    write_assets(
        extract_data_uris(html, "image/png", "img"),
        IMAGE_NAMES,
        args.site_assets / "images",
    )
    write_assets(
        extract_data_uris(html, "audio/x-wav", "source"),
        AUDIO_NAMES,
        args.site_assets / "audio",
    )


if __name__ == "__main__":
    main()
