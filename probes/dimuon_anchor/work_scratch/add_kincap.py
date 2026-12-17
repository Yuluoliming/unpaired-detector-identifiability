import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py")
s = p.read_text(encoding="utf-8")
# make the kinematic cap a CLI knob
s = s.replace('    ap.add_argument("--n-resample", type=int, default=N_RESAMPLE)',
              '    ap.add_argument("--n-resample", type=int, default=N_RESAMPLE)\n'
              '    ap.add_argument("--kin-cap", type=int, default=KIN_LOAD_CAP,\n'
              '                    help="total pairs loaded for the truth bootstrap; the default "\n'
              '                         "400k is shared across slices, so a J/psi slice received only "\n'
              '                         "~2.3k of its 22k pairs, making the truth noisier than the anchor")')
# thread it through load_kinematics
s = s.replace("def load_kinematics(", "def load_kinematics(cap=KIN_LOAD_CAP, ")
s = s.replace("if tot >= KIN_LOAD_CAP:", "if tot >= cap:")
s = s.replace("kin = load_kinematics(", "kin = load_kinematics(args.kin_cap, ")
p.write_text(s, encoding="utf-8", newline="\n")
print("added --kin-cap and threaded it through load_kinematics")
import re
m = re.search(r"def load_kinematics\([^)]*\)", s)
print("  signature:", m.group(0) if m else "NOT FOUND")
for line in s.splitlines():
    if "load_kinematics(" in line and "def " not in line:
        print("  call:", line.strip())
