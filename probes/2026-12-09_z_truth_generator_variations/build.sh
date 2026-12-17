#!/bin/bash
# compile a COPY of the generator in $HOME/ztv_work
R=/mnt/c/Users/AhrixMarin/Desktop/otus_program
W=$HOME/ztv_work
mkdir -p $W; cp $R/task_book/ZTG1r_payload/z_pythia_v3.cc $W/
cd $W
g++ -O2 -std=c++17 -o z_pythia_v3 z_pythia_v3.cc -I$HOME/hep/pythia8/include -L$HOME/hep/pythia8/lib -lpythia8 -Wl,-rpath,$HOME/hep/pythia8/lib || exit 2
sha256sum z_pythia_v3.cc $R/task_book/ZTG1r_payload/z_pythia_v3.cc
ls -l z_pythia_v3
