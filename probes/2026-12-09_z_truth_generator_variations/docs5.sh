#!/bin/bash
X=$HOME/hep/pythia8/share/Pythia8/xmldoc
grep -n -i "CTEQ6L1\|NNPDF2.3\|NNPDF3.1\|NNPDF23\|NNPDF31" $X/PDFSelection.xml $X/PartonDistributions.xml | head -60
grep -n 'name="PDF:pSet"' $X/*.xml
