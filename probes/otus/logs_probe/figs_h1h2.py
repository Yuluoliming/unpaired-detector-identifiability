import sys
from pathlib import Path
REPO = Path(".").resolve()
sys.path.insert(0, str(REPO / "scripts_bench"))
import make_report_figures as m
m.figure_task_headroom()
m.figure_learned_decoder()
