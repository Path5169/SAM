"""SAM Connectivity Layer: Tailscale + trusted LAN discovery and address classification."""
from .network import (
    NetworkEndpoints,
    classify_remote_address,
    discover_network_endpoints,
    get_tailscale_status,
)

__all__ = [
    "NetworkEndpoints",
    "classify_remote_address",
    "discover_network_endpoints",
    "get_tailscale_status",
]
