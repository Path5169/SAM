"""runtime.hub_bridge.file_handler: Scoped file listing and reading."""
from __future__ import annotations
import base64, logging, os
from pathlib import Path
log = logging.getLogger("runtime.hub_bridge.file_handler")
MAX_BYTES = 512*1024; MAX_ITEMS = 500

def list_directory(path_str: str) -> dict:
    try:
        if not path_str: return _roots()
        path = Path(path_str).resolve()
        if not path.exists(): return {"error":f"Not found: {path_str}"}
        if not path.is_dir():  return {"error":f"Not a directory: {path_str}"}
        try: items = sorted(path.iterdir(), key=lambda p:(p.is_file(),p.name.lower()))
        except PermissionError: return {"error":f"Permission denied: {path}"}
        entries = []
        for item in items[:MAX_ITEMS]:
            try:
                st = item.stat()
                entries.append({"name":item.name,"path":str(item),"is_dir":item.is_dir(),
                                 "size":st.st_size if item.is_file() else None,"modified":st.st_mtime})
            except: entries.append({"name":item.name,"path":str(item),"is_dir":item.is_dir(),"error":"inaccessible"})
        return {"path":str(path),"parent":str(path.parent) if path.parent!=path else None,
                "entries":entries,"truncated":False}
    except Exception as e: return {"error":str(e)}

def read_file(path_str: str) -> dict:
    try:
        path = Path(path_str).resolve()
        if not path.exists(): return {"error":f"Not found: {path_str}"}
        if not path.is_file(): return {"error":f"Not a file: {path_str}"}
        size = path.stat().st_size; raw = path.read_bytes()[:MAX_BYTES]
        try:    content=raw.decode("utf-8"); enc="utf-8"; binary=False
        except: content=base64.b64encode(raw).decode(); enc="base64"; binary=True
        return {"path":str(path),"name":path.name,"size":size,
                "truncated":size>MAX_BYTES,"is_binary":binary,
                "encoding":enc,"content":content,"modified":path.stat().st_mtime}
    except PermissionError: return {"error":f"Permission denied: {path_str}"}
    except Exception as e: return {"error":str(e)}

def _roots() -> dict:
    entries = []
    if os.name=="nt":
        import string
        for d in string.ascii_uppercase:
            p=Path(f"{d}:\\")
            if p.exists():
                try:
                    u=__import__("shutil").disk_usage(str(p))
                    entries.append({"name":f"{d}:\\","path":str(p),"is_dir":True,"size":u.total})
                except: entries.append({"name":f"{d}:\\","path":str(p),"is_dir":True})
    else:
        entries.append({"name":"/","path":"/","is_dir":True})
    return {"path":"","parent":None,"entries":entries,"truncated":False}
