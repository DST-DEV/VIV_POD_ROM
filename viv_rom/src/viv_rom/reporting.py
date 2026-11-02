"""Writing the text report of a run (shared by all methods)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def log_record(y: np.ndarray, t: np.ndarray, f_forcing: float
               ) -> tuple[float, float]:
    """Log the size of a force record and return ``(dt, n_periods)``.

    ``dt`` is the sampling interval [s] and ``n_periods`` the number of
    forcing periods the record spans.
    """
    dt = t[1] - t[0]
    n_periods = (t[-1] - t[0]) / (1.0 / f_forcing)
    logger.info("  %d snapshots, dt = %.6g s, spanning ~%.1f forcing periods",
                len(t), dt, n_periods)
    logger.info("  %d spanwise stations, y = %.1f to %.1f m",
                len(y), y[0], y[-1])
    return dt, n_periods


def save_summary(summary: str, output_dir: Path, filename: str) -> Path:
    """Log ``summary`` and write it to ``output_dir / filename``."""
    logger.info("\n%s", summary)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    path.write_text(summary, encoding="utf-8")
    return path
