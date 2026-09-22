"""Passage: anonymous bbox+pose crossing inference and synthetic-only training.

The live engine uses ``pilot_runtime.py`` with ``passage_current.pt`` when
Passage is enabled in ``config.json``. Current model development lives in
``track_sequence.py``, ``settlement.py`` and ``training/``. The versioned
V30/V32, scene-feature and PersonViT files remain at their recorded historical
paths because frozen receipts bind their exact bytes; they are replay-only.
Rejected camera-context compatibility code is isolated under ``legacy/``.

New Passage work must follow ``docs/passage.md`` and use
``dev.ps1 validate passage``.
"""
