import inspect, sys
from pathlib import Path
sys.path.insert(0, str(Path("scripts").resolve()))
sys.path.insert(0, str(Path("scripts_joint").resolve()))
import fixed_z_noise_budget as fz
print(inspect.getsource(fz.mass8))
