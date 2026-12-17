# -*- coding: utf-8 -*-
"""otus_analysis -- the analysis library of otus_program.

Sub-packages and modules (2026-12-08):
    paths       one registry of where things are (the typed layout of M3: legacy/, .venv/, data on E: and D:)
    legacy      the one door to the predecessor toolkit otus_fastsim (legacy/otus_fastsim/repo/src), sha256-checked
    background  the same-sign template background of the data stage (bg_fitlayer, bg_like)
    fit         the data-stage joint fit of the twelve parameters: configurations, model, JointFit, report
    kernel      one kernel-pass engine for the model tables (the frozen G3 kernel), and its pools
    network     the CPU-testable core of the network route (fields E, O, K, L on a 48 x 96 grid)
    taskkit     plumbing of task scripts and the structural checks
    codemap     the map of every .py file, its copies and its status (index/CODE_MAP.csv)
    plot        the figure style of the paper and the thesis (mplhep CMS, Petroff colours, headers; 2026-12-17)

Planned, created by the first task that moves code into them: physics, stats, data, sim, ml.
A module here is imported by studies, figures and probes; it never imports from them.
"""
