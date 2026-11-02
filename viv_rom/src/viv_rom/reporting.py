"""Writing the text report of a run (shared by all methods)."""
from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def save_summary(summary: str, output_dir: Path, filename: str) -> Path:
    """Log ``summary`` and write it to ``output_dir / filename``."""
    logger.info("\n%s", summary)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    path.write_text(summary, encoding="utf-8")
    return path
