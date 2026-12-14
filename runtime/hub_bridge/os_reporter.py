"""runtime.hub_bridge.os_reporter: OS stats for hub heartbeat and snapshots."""
from __future__ import annotations
import logging, platform, time
log = logging.getLogger("runtime.hub_bridge.os_reporter")
try:
    import psutil; _P = True
except ImportError:
    _P = False; log.warning("psutil not installed: OS stats limited.")

def get_heartbeat_stats() -> dict:
    if not _P: return {"cpu_pct":0.0,"ram_pct":0.0,"disk_pct":0.0}
    return {"cpu_pct":psutil.cpu_percent(interval=None),
            "ram_pct":psutil.virtual_memory().percent,
            "disk_pct":psutil.disk_usage("/").percent}

def get_full_os_stats() -> dict:
    info = {"platform":platform.system(),"platform_ver":platform.version(),
            "hostname":platform.node(),"python":platform.python_version(),
            "timestamp":time.time()}
    if not _P: info["error"]="psutil not installed"; return info
    vm=psutil.virtual_memory(); dsk=psutil.disk_usage("/")
    info.update({"cpu_pct":psutil.cpu_percent(interval=0.2),
                 "cpu_count":psutil.cpu_count(),
                 "ram_total_gb":round(vm.total/1e9,2),
                 "ram_used_gb":round(vm.used/1e9,2),"ram_pct":vm.percent,
                 "disk_total_gb":round(dsk.total/1e9,2),
                 "disk_used_gb":round(dsk.used/1e9,2),"disk_pct":dsk.percent,
                 "processes":_top(10)})
    return info

def _top(n):
    procs=[]
    for p in psutil.process_iter(["pid","name","cpu_percent","memory_percent"]):
        try: procs.append({"pid":p.info["pid"],"name":p.info["name"],
                           "cpu":round(p.info["cpu_percent"] or 0,1),
                           "mem":round(p.info["memory_percent"] or 0,1)})
        except (psutil.NoSuchProcess,psutil.AccessDenied): pass
    return sorted(procs,key=lambda x:x["cpu"],reverse=True)[:n]
