"""Console output: optional progress messages (config.LOG) and printing of results."""

import time
from datetime import datetime

from . import config

# ==== Progress messages ====


def log(message):
    """Print a timestamped progress message and append it to the progress log when LOG is on."""
    if not config.LOG:
        return
    line = f"[{datetime.now():%H:%M:%S}] {message}"
    print(line, flush=True)
    config.PROGRESS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(config.PROGRESS_LOG, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def reset_log():
    """Start a fresh progress log file for a new execution."""
    if config.PROGRESS_LOG.exists():
        config.PROGRESS_LOG.unlink()


def elapsed(start):
    """Seconds since a start time, formatted for progress messages."""
    return f"{time.time() - start:.1f}s"


# ==== Result printing ====


def frame_lines(frame, float_format="{:.4f}"):
    """Render a DataFrame as plain-text lines."""
    return frame.to_string(float_format=lambda value: float_format.format(value)).splitlines()


def section(title, lines):
    """Print a titled block of results and return it as text for the summary file."""
    text = "\n".join([f"\n{'=' * 90}", title, "=" * 90, *lines])
    print(text, flush=True)
    return text


def mean_std_text(mean, std, digits=3):
    """Format a mean and a standard deviation as 'mean +/- std'."""
    return f"{mean:.{digits}f} +/- {std:.{digits}f}"
