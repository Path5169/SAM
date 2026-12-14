"""
tools/diagnostics/free_port.py
=============
Finds any process currently LISTENING on a given TCP port (default
8899, SAM's WebSocket port) and terminates it, so starting a fresh
SAM backend never silently stacks a second listener on top of an old
one.

Why this exists: earlier debugging of this project found `netstat`
showing TWO separate processes both bound to the same port at once
(one on 0.0.0.0, one on 127.0.0.1) after the debug console had been
launched more than once. A stale/duplicate listener like that can
accept a TCP connection at the OS level while never actually running
the real handshake code -- or, worse, be a process this shell has no
permission to kill at all, in which case Windows will keep routing
connections to it instead of to SAM (this is what actually happened
during development: an unkillable process had permanently claimed
port 8765, which is why SAM's default port was moved to 8899).

This script is Windows-focused (parses `netstat -ano` / calls
`taskkill`) since that's this project's target platform, and is
called automatically by start_debug.bat before every launch.

Usage:  python tools/diagnostics/free_port.py [port]
        (defaults to 8899 if no argument given)
"""
import os
import subprocess
import sys


def free_port(port: int) -> None:
    print(f"Checking for existing listeners on port {port}...")
    try:
        result = subprocess.run(
            ["netstat", "-ano"], capture_output=True, text=True, check=True
        )
    except FileNotFoundError:
        print("netstat not found -- skipping port check (not on Windows?).")
        return
    except Exception as exc:
        print(f"Could not run netstat ({exc}) -- skipping port check.")
        return

    pids = set()
    for line in result.stdout.splitlines():
        if "LISTENING" not in line:
            continue
        # Columns: Proto  Local Address  Foreign Address  State  PID
        parts = line.split()
        if len(parts) < 5:
            continue
        local_addr = parts[1]
        # local_addr looks like "0.0.0.0:8765" or "127.0.0.1:8765" or
        # "[::1]:8765" -- match on the port after the last colon.
        if not local_addr.endswith(f":{port}"):
            continue
        pid = parts[-1]
        if pid.isdigit() and pid != "0":
            pids.add(pid)

    if not pids:
        print(f"Port {port} is free.")
        return

    my_pid = str(os.getpid())

    all_killed = True

    for pid in pids:
        if my_pid is not None and pid == my_pid:
            print(f"  Skipping PID {pid} (this is our own process).")
            continue
        print(f"Port {port} is in use by PID {pid} -- terminating it...")
        try:
            r = subprocess.run(
                ["taskkill", "/PID", pid, "/F"],
                capture_output=True, text=True,
            )
            if r.returncode == 0:
                print(f"  PID {pid} terminated.")
            else:
                all_killed = False
                print(f"  Could not terminate PID {pid}: {r.stderr.strip() or r.stdout.strip()}")
        except Exception as exc:
            all_killed = False
            print(f"  Could not terminate PID {pid}: {exc}")

    if all_killed:
        print(f"Port {port} should now be free.")
    else:
        print(
            f"WARNING: at least one process on port {port} could NOT be "
            f"terminated (commonly 'Access is denied' -- a protected or "
            f"elevated process this shell can't touch). SAM will likely "
            f"fail to bind, or connections may get silently routed to "
            f"that other process instead of SAM. If this keeps happening, "
            f"the real fix is to use a different port: set the SAM_PORT "
            f"environment variable (or pass --port to sam.py) to something "
            f"else, and update tools/ui/debug_ui.py's SAM_PORT to match."
        )


if __name__ == "__main__":
    port_arg = int(sys.argv[1]) if len(sys.argv) > 1 else 8899
    free_port(port_arg)
