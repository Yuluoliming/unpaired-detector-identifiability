#!/bin/bash
# Check that jpsi_gun_v2 draws the same events as jpsi_gun: seed 73760001, 20000 events, pT from 6 GeV uniform in log,
# default muon cuts.  jpsi_gun stored 13625 pairs with 7915 photons.  Runs inside WSL, after run_gun_v2.sh has compiled.
cd $HOME/jpsi_gun_v2_work
./jpsi_gun_v2 20000 73760001 check_default.bin chk 6 150 2.7 1
ls -l check_default.bin
