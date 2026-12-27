"""Helpers for creating immutable dataset snapshot directories."""

from datetime import datetime, timezone
from pathlib import Path
import uuid


def reserve_snapshot_dir(parent, prefix, output_dir=None):
    parent = Path(parent)
    if output_dir is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_dir = parent / f"{prefix}_{timestamp}_{uuid.uuid4().hex[:8]}"
    snapshot_dir = Path(output_dir)
    snapshot_dir.parent.mkdir(parents=True, exist_ok=True)
    snapshot_dir.mkdir(parents=True, exist_ok=False)
    return snapshot_dir
