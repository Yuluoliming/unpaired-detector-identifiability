import json, os, platform, shutil, subprocess, sys
from pathlib import Path
import datetime

def nvidia():
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    lines = [l.strip() for l in done.stdout.splitlines() if l.strip()]
    gpus = []
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            gpus.append({"name": parts[0], "memory_mib": parts[1], "driver": parts[2]})
    return {
        "returncode": done.returncode,
        "gpus": gpus,
        "stderr_tail": done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "",
    }

cim = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "Get-CimInstance Win32_Processor | Select-Object -First 1 | ConvertTo-Json -Compress; "
     "Get-CimInstance Win32_ComputerSystem | ConvertTo-Json -Compress"],
    capture_output=True, text=True, timeout=60)
blocks = [b for b in cim.stdout.splitlines() if b.strip().startswith("{")]
cpu_info = json.loads(blocks[0]) if blocks else {}
cs_info = json.loads(blocks[1]) if len(blocks) > 1 else {}

pyexe = Path("C:/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe").resolve()
pyver = subprocess.run([str(pyexe), "-c", "import sys; print(sys.version)"],
                       capture_output=True, text=True)

data = {
  "sampled_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
  "sampled_at_local": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
  "hostname": platform.node(),
  "os": {
      "platform": platform.platform(),
      "system": platform.system(),
      "release": platform.release(),
      "version": platform.version(),
      "machine": platform.machine(),
  },
  "cpu": {
      "name": cpu_info.get("Name", "unknown").strip(),
      "physical_cores": cpu_info.get("NumberOfCores"),
      "logical_threads": cpu_info.get("NumberOfLogicalProcessors"),
      "max_clock_mhz": cpu_info.get("MaxClockSpeed"),
  },
  "memory": {
      "total_bytes": int(cs_info.get("TotalPhysicalMemory") or 0),
  },
  "gpu": nvidia(),
  "disk": {
      "C:": {"free_bytes": shutil.disk_usage("C:/").free, "total_bytes": shutil.disk_usage("C:/").total},
  },
  "venv_python": {"path": str(pyexe), "version": (pyver.stdout or "").strip()},
  "notes": [
      "nvidia-smi exits non-zero on this host while printing valid rows; the reported",
      "returncode and stderr tail are recorded verbatim instead of being discarded.",
      "GPU utilisation at sample time was not read on purpose: another process may share",
      "the device, so busy/idle is not a property of this machine.",
  ],
}

if not cs_info or not cpu_info:
    data["cpu"]["warning"] = "CIM query returned no usable rows"

out = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/bench/hardware.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"path": str(out), "cpu": data["cpu"], "mem": data["memory"]["total_bytes"],
                  "gpu": data["gpu"].get("gpus"), "os": data["os"]["version"]}, indent=2))
