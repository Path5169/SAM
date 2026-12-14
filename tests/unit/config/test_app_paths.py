from __future__ import annotations

from pathlib import Path

from config import app_paths


def test_is_frozen_false_in_dev():
    assert app_paths.is_frozen() is False


def test_app_root_matches_repository_root_in_dev_mode():
    """Development mode resolves application paths from the repository root."""
    repository_root = Path(__file__).resolve().parents[3]
    assert app_paths.app_root() == repository_root


def test_data_root_defaults_to_app_root_in_dev():
    assert app_paths.data_root() == app_paths.app_root()


def test_data_root_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("SAM_DATA_DIR", str(tmp_path / "custom_data"))
    assert app_paths.data_root() == (tmp_path / "custom_data").resolve()


def test_plugins_dir_defaults_under_app_root_in_dev():
    assert app_paths.plugins_dir() == app_paths.app_root() / "plugins"


def test_plugins_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("SAM_PLUGINS_DIR", str(tmp_path / "custom_plugins"))
    assert app_paths.plugins_dir() == (tmp_path / "custom_plugins").resolve()


def test_frozen_mode_data_root_is_os_conventional(monkeypatch, tmp_path):
    monkeypatch.setattr(app_paths.sys, "frozen", True, raising=False)
    monkeypatch.setattr(app_paths.sys, "executable", str(tmp_path / "SAM.exe"), raising=False)
    try:
        assert app_paths.is_frozen() is True
        root = app_paths.data_root()
        assert root != app_paths.app_root()
        assert "SAM" in str(root)
    finally:
        monkeypatch.delattr(app_paths.sys, "frozen", raising=False)


def test_frozen_mode_plugins_dir_is_under_data_root_not_app_root(monkeypatch, tmp_path):
    monkeypatch.setattr(app_paths.sys, "frozen", True, raising=False)
    monkeypatch.setattr(app_paths.sys, "executable", str(tmp_path / "SAM.exe"), raising=False)
    try:
        assert app_paths.plugins_dir() == app_paths.data_root() / "plugins"
        assert app_paths.plugins_dir() != app_paths.app_root() / "plugins"
    finally:
        monkeypatch.delattr(app_paths.sys, "frozen", raising=False)


def test_ensure_data_dirs_creates_expected_layout(monkeypatch, tmp_path):
    monkeypatch.setenv("SAM_DATA_DIR", str(tmp_path / "sam_data"))
    dirs = app_paths.ensure_data_dirs()
    assert dirs["db"].is_dir()
    assert dirs["logs"].is_dir()
    assert dirs["temp"].is_dir()
    assert dirs["data_root"] == (tmp_path / "sam_data").resolve()
