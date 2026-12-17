# -*- coding: utf-8 -*-
"""otus_analysis -- the analysis library of otus_program.

Sub-packages (each is created by the first task that moves code into it):
    physics   kinematics, line shapes and fits, cells, estimators, closure and injection
    stats     resampling, pulls, scans and intervals, multi-start
    data      reading open data, datasets and their catalog, event selection
    sim       generators, final-state radiation, Delphes
    ml        OTUS training, networks, losses, the five-parameter family
    plot      one style, figure functions
    taskkit   plumbing of task scripts and the structural checks

A module here is imported by studies, figures and probes; it never imports from them.
"""
