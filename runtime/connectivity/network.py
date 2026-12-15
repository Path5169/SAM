"""Tailscale and local-network discovery for SAM Dual Connectivity.

Never exposes SAM backend ports to 0.0.0.0/public internet by default.
Binds selectively to loopback (127.0.0.1), Tailscale CGNAT (100.64.0.0/10),
and optionally private RFC1918 LAN interfaces.
"""
from __future__ import annotations

import ipaddress
import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any

import psutil

TAILSCALE_CGNAT = ipaddress.ip_network("100.64.0.0/10")


@dataclass
class NetworkEndpoints:
    port: int
    tailscale_ip: str | None = None
    tailscale_dns: str | None = None
    tailscale_online: bool = False
    lan_ips: list[str] = field(default_factory=list)
    bind_hosts: list[str] = field(default_factory=lambda: ["127.0.0.1"])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_remote_address(ip_str: str | None) -> str:
    """Classify a peer IP as loopback, tailscale, lan, or external."""
    if not ip_str:
        return "unknown"
    clean = ip_str.split("%")[0].strip()
    if clean in ("localhost", "::1"):
        return "loopback"
    try:
        addr = ipaddress.ip_address(clean)
    except ValueError:
        return "unknown"
    if addr.is_loopback:
        return "loopback"
    if isinstance(addr, ipaddress.IPv4Address) and addr in TAILSCALE_CGNAT:
        return "tailscale"
    if addr.is_private:
        return "lan"
    return "external"


def get_tailscale_status(timeout: float = 2.5) -> dict[str, Any]:
    """Query local tailscale CLI if installed. Non-raising."""
    ts_bin = shutil.which("tailscale")
    if not ts_bin:
        for candidate in (
            r"C:\Program Files\Tailscale\tailscale.exe",
            r"C:\Program Files (x86)\Tailscale\tailscale.exe",
        ):
            if os.path.isfile(candidate):
                ts_bin = candidate
                break
    if not ts_bin:
        return {"installed": False, "online": False, "ip": None, "dns_name": None, "backend_state": "not_installed"}

    try:
        res = subprocess.run(
            [ts_bin, "status", "--json"],
            capture_output=True, text=True, timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode != 0 or not res.stdout.strip():
            return {"installed": True, "online": False, "ip": None, "dns_name": None, "backend_state": "error"}
        data = json.loads(res.stdout)
        self_node = data.get("Self") or {}
        ts_ips = self_node.get("TailscaleIPs") or []
        ipv4 = next((ip for ip in ts_ips if ":" not in str(ip)), None)
        dns_name = str(self_node.get("DNSName") or "").rstrip(".") or None
        state = str(data.get("BackendState") or "unknown")
        online = state.lower() == "running" and bool(ipv4)
        return {
            "installed": True,
            "online": online,
            "ip": ipv4,
            "dns_name": dns_name,
            "backend_state": state,
        }
    except Exception as exc:
        return {"installed": True, "online": False, "ip": None, "dns_name": None, "backend_state": f"error:{exc}"}


def discover_network_endpoints(*, port: int = 8899, include_lan: bool = True) -> NetworkEndpoints:
    """Discover safe bind addresses and reachable Tailscale / LAN endpoints."""
    ep = NetworkEndpoints(port=port)
    ts = get_tailscale_status()
    ep.tailscale_ip = ts.get("ip")
    ep.tailscale_dns = ts.get("dns_name")
    ep.tailscale_online = bool(ts.get("online"))

    lan_ips: list[str] = []
    try:
        for _iface, addrs in psutil.net_if_addrs().items():
            for a in addrs:
                if getattr(a, "family", None) == 2:  # AF_INET
                    ip_str = str(a.address)
                    kind = classify_remote_address(ip_str)
                    if kind == "tailscale" and not ep.tailscale_ip:
                        ep.tailscale_ip = ip_str
                        ep.tailscale_online = True
                    elif kind == "lan" and not ip_str.startswith("169.254."):
                        if ip_str not in lan_ips:
                            lan_ips.append(ip_str)
    except Exception:
        pass

    ep.lan_ips = lan_ips
    binds = ["127.0.0.1"]
    if ep.tailscale_ip and ep.tailscale_ip not in binds:
        binds.append(ep.tailscale_ip)
    if include_lan:
        for ip_str in lan_ips:
            if ip_str not in binds:
                binds.append(ip_str)
    ep.bind_hosts = binds
    return ep
