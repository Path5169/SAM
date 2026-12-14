"""Test helper: report who listens on SAM's port. Output -> test_results/probe_port.out"""
import subprocess
import pathlib

out = pathlib.Path(__file__).with_suffix(".out")
lines = []
net = subprocess.run(["netstat", "-ano"], capture_output=True, text=True).stdout
pids = set()
for line in net.splitlines():
    if ":8899" in line or ":11434" in line:
        lines.append(line.strip())
        if "LISTENING" in line:
            pids.add(line.split()[-1])
for pid in pids:
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}') | "
         "Select-Object ProcessId,Name,CreationDate,CommandLine | Format-List | Out-String -Width 400"],
        capture_output=True, text=True)
    lines.append(r.stdout)
out.write_text("\n".join(lines), encoding="utf-8")
