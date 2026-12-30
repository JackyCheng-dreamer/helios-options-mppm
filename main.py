"""Sandbox entrypoint for helios-options-mppm (predicted-options-all-week-01, Python 3.13 stdlib).

Runs offline inside the make.fun grading container (`env_secrets: false`, no network).
Copies `PREDICTED.json` verbatim from the repository root (`MAKEFUN_BOT_DIR`, default `/bot`)
to `MAKEFUN_OUTPUT_DIR/PREDICTED.json` (default `/output/PREDICTED.json`) and verifies the
copied payload is non-empty valid UTF-8 JSON matching the source byte-for-byte.

Live trading executes externally via `python/main.py` (Black-Scholes IV / fair-value +
liquid momentum long-only US listed options bot).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

BIND_FILENAME = "PREDICTED.json"
MAX_BIND_BYTES = 16_384


def copy_bind_receipt(bot_dir: Path, output_dir: Path) -> Path:
    """Copy PREDICTED.json verbatim and verify byte-identical output."""
    src = bot_dir / BIND_FILENAME
    dst = output_dir / BIND_FILENAME
    raw = src.read_bytes()
    if not raw or len(raw) > MAX_BIND_BYTES:
        raise ValueError(f"{BIND_FILENAME} size out of bounds: {len(raw)} bytes")
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"{BIND_FILENAME} must contain a JSON object")
    output_dir.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(raw)
    if dst.read_bytes() != raw:
        raise OSError(f"{BIND_FILENAME} verification mismatch after copy")
    return dst


def main() -> int:
    bot_dir = Path(os.environ.get("MAKEFUN_BOT_DIR", "/bot"))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    try:
        copy_bind_receipt(bot_dir, output_dir)
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        print(f"helios-options-mppm: failed to copy {BIND_FILENAME} from {bot_dir}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
