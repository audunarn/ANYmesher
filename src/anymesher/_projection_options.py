"""Worker-count configuration of the opt-in projection prefetch (stdlib only).

Kept apart from ``_projection_batches`` so callers can ask whether the feature is
enabled without importing anything else: a disabled or invalid configuration
must load no geometry, chart or pool code.
"""

from __future__ import annotations

import os

ENV_WORKERS = "ANYMESHER_PROJECTION_WORKERS"
MIN_WORKERS, MAX_WORKERS = 2, 8


def requested_workers(environ=None) -> int:
    """Worker count from the environment; 0 means the ordinary serial path.

    Only a plain ASCII decimal integer in 2..8 enables the feature; anything
    else (empty, ``1``, ``9``, ``2.0``, ``2_0``, non-ASCII digits) is disabled.
    """
    text = (os.environ if environ is None else environ).get(ENV_WORKERS)
    if type(text) is not str or not text.isascii() or "_" in text:
        return 0
    try:
        count = int(text)
    except ValueError:
        return 0
    return count if MIN_WORKERS <= count <= MAX_WORKERS else 0
