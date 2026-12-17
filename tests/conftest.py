# -*- coding: utf-8 -*-
"""pytest settings for tests/ (M4, 2026-12-08).

tests/otus is the otus project's own suite (moved here from legacy/otus/tests): it needs h5py, which the .venv does
not have, and it was written for the otus project's working folder.  `python -m pytest tests` leaves it out; run it on
its own with `python -m pytest tests/otus` (an explicit path is still collected).
"""
collect_ignore = ["otus"]
