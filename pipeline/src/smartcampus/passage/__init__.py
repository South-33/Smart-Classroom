"""Passage: bounded bbox+pose crossing inference and its offline training tools.

Production passage is disabled. The V30/V32, scene-feature, PersonViT, and
``production_profile`` modules in this package are historical research kept for
reproducibility; their names do not describe the current architecture.

New passage work must follow ``docs/passage.md``. The current implementation
surface is ``track_sequence.py``, ``training/``, and their tests. It consumes
only existing detector/tracker/pose outputs. Use ``dev.ps1 validate passage``.
"""
