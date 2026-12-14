"""runtime.hub_bridge.setup_wizard: First-boot hub configuration wizard."""
from __future__ import annotations
import logging, os, re
from pathlib import Path

from config.app_paths import data_root

log = logging.getLogger("runtime.hub_bridge.setup_wizard")
_DATA  = data_root() / "data"
_KEY   = _DATA / "hub_key.txt"
_URL   = _DATA / "hub_url.txt"
_SKIP  = _DATA / "hub_skip.txt"
_URL_RE = re.compile(r"^wss?://[^\s/$.?#].[^\s]*$", re.I)
_KEY_RE = re.compile(r"^[0-9a-f]{64}$", re.I)

def already_configured() -> bool:
    env = os.environ
    if env.get("SAM_HUB_KEY") and env.get("SAM_HUB_URL"): return True
    if _KEY.exists() and _URL.exists(): return True
    if _SKIP.exists(): return True
    return False

def run_wizard() -> None:
    if already_configured(): return
    log.info("Running hub setup wizard.")
    try: _gui()
    except Exception: _cli()

def _save(url, key):
    _DATA.mkdir(parents=True, exist_ok=True)
    _URL.write_text(url); _KEY.write_text(key); _KEY.chmod(0o600)
    if _SKIP.exists(): _SKIP.unlink()
    log.info("Hub config saved → %s", url)

def _gui():
    import tkinter as tk
    root = tk.Tk(); root.title("SAM: Hub Setup"); root.geometry("500x300")
    root.configure(bg="#080c10"); root.attributes("-topmost",True)
    root.update_idletasks()
    x=(root.winfo_screenwidth()-500)//2; y=(root.winfo_screenheight()-300)//2
    root.geometry(f"500x300+{x}+{y}")
    BG="#080c10"; FG="#c8d8e8"; AC="#00aaff"; DIM="#4a6a8a"; EB="#0d1a28"
    tk.Label(root,text="SAM NETWORK SETUP",bg=BG,fg=AC,font=("Courier New",14,"bold")).place(x=20,y=16)
    tk.Label(root,text="Connect to a hub, or skip to run standalone.",bg=BG,fg=DIM,font=("Courier New",9)).place(x=20,y=46)
    tk.Label(root,text="Hub Address",bg=BG,fg=FG,font=("Courier New",10)).place(x=20,y=80)
    url_v=tk.StringVar()
    tk.Entry(root,textvariable=url_v,width=50,bg=EB,fg=FG,insertbackground=FG,
             relief="flat",font=("Courier New",10),highlightthickness=1,
             highlightcolor=AC,highlightbackground=DIM).place(x=20,y=98)
    tk.Label(root,text="Master Key (64 hex chars)",bg=BG,fg=FG,font=("Courier New",10)).place(x=20,y=136)
    key_v=tk.StringVar()
    tk.Entry(root,textvariable=key_v,width=50,bg=EB,fg=FG,insertbackground=FG,show="•",
             relief="flat",font=("Courier New",10),highlightthickness=1,
             highlightcolor=AC,highlightbackground=DIM).place(x=20,y=154)
    st_v=tk.StringVar()
    tk.Label(root,textvariable=st_v,bg=BG,fg="#ff6666",font=("Courier New",9)).place(x=20,y=192)
    def connect():
        url=url_v.get().strip(); key=key_v.get().strip()
        if not _URL_RE.match(url): st_v.set("Invalid address."); return
        if not _KEY_RE.match(key): st_v.set("Invalid key (must be 64 hex chars)."); return
        _save(url,key); root.destroy()
    def skip():
        _SKIP.parent.mkdir(parents=True,exist_ok=True); _SKIP.write_text("skipped"); root.destroy()
    bs=dict(bg="#0d1520",fg=AC,activebackground="#0d2040",activeforeground=AC,
            relief="flat",font=("Courier New",10,"bold"),padx=12,pady=5,cursor="hand2",
            highlightthickness=1,highlightbackground=AC)
    tk.Button(root,text="CONNECT",command=connect,**bs).place(x=20,y=228)
    tk.Button(root,text="SKIP",command=skip,**{**bs,**{"fg":DIM,"highlightbackground":DIM}}).place(x=120,y=228)
    root.mainloop()

def _cli():
    print("\n"+"="*56+"\n  SAM NETWORK SETUP\n"+"="*56)
    url=input("  Hub address (blank to skip): ").strip()
    if not url:
        _SKIP.parent.mkdir(parents=True,exist_ok=True); _SKIP.write_text("skipped")
        print("  Skipped: standalone mode.\n"); return
    if not _URL_RE.match(url): print("  Invalid address: skipping."); return
    key=input("  Master key (64 hex): ").strip()
    if not _KEY_RE.match(key): print("  Invalid key: skipping."); return
    _save(url,key); print("  Hub config saved.\n")

def reset():
    for f in (_KEY,_URL,_SKIP):
        if f.exists(): f.unlink()
    print("Hub config cleared. Wizard will run on next boot.")
