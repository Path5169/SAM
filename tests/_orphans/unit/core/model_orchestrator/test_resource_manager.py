from __future__ import annotations

from types import SimpleNamespace

from model_orchestrator.models import GPUInfo, GPUVendor
from model_orchestrator.resource_manager import ResourceManager


class _FakeVM:
    def __init__(self, total, used, available):
        self.total = total
        self.used = used
        self.available = available


class _FakeDisk:
    def __init__(self, free, total):
        self.free = free
        self.total = total


class _FakeBattery:
    def __init__(self, percent, plugged):
        self.percent = percent
        self.power_plugged = plugged


def _make_fake_psutil(*, battery=_FakeBattery(77.0, False)):
    to_mb = 1024 * 1024
    to_gb = 1024 * 1024 * 1024
    return SimpleNamespace(
        cpu_percent=lambda interval=None: 12.5,
        cpu_count=lambda logical=True: 8,
        virtual_memory=lambda: _FakeVM(16 * 1024 * to_mb, 8 * 1024 * to_mb, 8 * 1024 * to_mb),
        disk_usage=lambda path: _FakeDisk(100 * to_gb, 500 * to_gb),
        sensors_battery=lambda: battery,
    )


def test_full_snapshot_happy_path(monkeypatch):
    import model_orchestrator.resource_manager as rm_module

    monkeypatch.setattr(rm_module, "psutil", _make_fake_psutil())
    monkeypatch.setattr(
        rm_module, "detect_gpus",
        lambda total_ram_mb=None: [GPUInfo(vendor=GPUVendor.NVIDIA, name="Fake GPU",
                                            vram_total_mb=8000, vram_free_mb=6000)],
    )

    snap = ResourceManager().snapshot()

    assert snap.cpu_percent == 12.5
    assert snap.cpu_count == 8
    assert snap.ram_total_mb == 16 * 1024
    assert snap.ram_available_mb == 8 * 1024
    assert snap.disk_total_gb == 500
    assert snap.battery_percent == 77.0
    assert snap.battery_plugged is False
    assert snap.has_gpu is True
    assert snap.total_vram_free_mb == 6000


def test_no_battery_is_none_not_error(monkeypatch):
    import model_orchestrator.resource_manager as rm_module

    monkeypatch.setattr(rm_module, "psutil", _make_fake_psutil(battery=None))
    monkeypatch.setattr(rm_module, "detect_gpus", lambda total_ram_mb=None: [])

    snap = ResourceManager().snapshot()

    assert snap.battery_percent is None
    assert snap.battery_plugged is None
    # rest of the snapshot is unaffected by the missing battery sensor
    assert snap.cpu_percent == 12.5


def test_psutil_missing_entirely_degrades_to_all_none(monkeypatch):
    import model_orchestrator.resource_manager as rm_module

    monkeypatch.setattr(rm_module, "psutil", None)
    monkeypatch.setattr(rm_module, "detect_gpus", lambda total_ram_mb=None: [])

    snap = ResourceManager().snapshot()

    assert snap.cpu_percent is None
    assert snap.ram_total_mb is None
    assert snap.disk_free_gb is None
    assert snap.battery_percent is None
    assert snap.gpus == []
    assert snap.has_gpu is False
    assert snap.total_vram_free_mb is None


def test_one_bad_reading_does_not_break_the_rest(monkeypatch):
    import model_orchestrator.resource_manager as rm_module

    fake = _make_fake_psutil()

    def _boom(interval=None):
        raise RuntimeError("simulated cpu_percent failure")

    fake.cpu_percent = _boom
    monkeypatch.setattr(rm_module, "psutil", fake)
    monkeypatch.setattr(rm_module, "detect_gpus", lambda total_ram_mb=None: [])

    snap = ResourceManager().snapshot()

    assert snap.cpu_percent is None          # the broken reading
    assert snap.ram_total_mb == 16 * 1024    # everything else still populated
    assert snap.disk_total_gb == 500


def test_gpu_free_vram_sum_ignores_gpus_without_a_reading():
    from model_orchestrator.models import ResourceSnapshot

    snap = ResourceSnapshot(gpus=[
        GPUInfo(vendor=GPUVendor.NVIDIA, name="gpu0", vram_free_mb=1000),
        GPUInfo(vendor=GPUVendor.APPLE, name="apple", vram_free_mb=None, is_unified_memory=True),
    ])
    assert snap.total_vram_free_mb == 1000


def test_no_gpus_total_vram_free_is_none():
    from model_orchestrator.models import ResourceSnapshot
    snap = ResourceSnapshot(gpus=[])
    assert snap.total_vram_free_mb is None
    assert snap.has_gpu is False
