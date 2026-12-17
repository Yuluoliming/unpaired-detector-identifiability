
import json, sys
from pathlib import Path
p = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\archive\dimuon_anchor\tmp_stages\tut_stage\notebooks\tutorial.ipynb")
nb = json.loads(p.read_text(encoding="utf-8"))
print("cells:", len(nb["cells"]))
bad = 0
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    ec = cell.get("execution_count")
    print(f"--- code cell {i} execution_count={ec}")
    for out in cell.get("outputs", []):
        if out.get("output_type") == "error":
            bad += 1
            print("  ERROR:", out.get("ename"), out.get("evalue"))
        elif out.get("output_type") == "stream":
            txt = out.get("text", "")
            if isinstance(txt, list): txt = "".join(txt)
            print("  [stream]", txt.strip()[:1500].replace("\n", "\n  "))
        elif out.get("output_type") in ("execute_result", "display_data"):
            data = out.get("data", {})
            if "text/plain" in data:
                txt = data["text/plain"]
                if isinstance(txt, list): txt = "".join(txt)
                print("  [out]", txt.strip()[:2500].replace("\n", "\n  "))
            if "image/png" in data:
                print("  [image/png]")
print("ERRORS:", bad)
