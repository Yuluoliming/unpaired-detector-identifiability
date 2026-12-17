import sys
from pathlib import Path
REPO = Path(".").resolve()
sys.path.insert(0, str(REPO / "scripts_bench"))
import make_report_figures as m
m.figure_structured_width_ladder()
m.figure_structured_shape_scan()
