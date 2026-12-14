import pytest

from config.sam_config import load_config


def test_load_config_parses_port_and_boolean(monkeypatch):
    monkeypatch.setenv("SAM_PORT", "19001")
    monkeypatch.setenv("SAM_ENABLE_SERVER_MIC_ATTENTION", "yes")
    monkeypatch.setenv("SAM_SPEECH_ENGINE", "null")

    cfg = load_config()

    assert cfg.port == 19001
    assert cfg.enable_server_microphone_attention is True
    assert cfg.speech_engine == "null"


def test_load_config_rejects_invalid_port(monkeypatch):
    monkeypatch.setenv("SAM_PORT", "not-a-port")
    with pytest.raises(ValueError, match="SAM_PORT"):
        load_config()


def test_load_config_rejects_out_of_range_port(monkeypatch):
    monkeypatch.setenv("SAM_PORT", "70000")
    with pytest.raises(ValueError, match="between 0 and 65535"):
        load_config()


def test_load_config_rejects_invalid_boolean(monkeypatch):
    monkeypatch.setenv("SAM_ENABLE_SERVER_MIC_ATTENTION", "maybe")
    with pytest.raises(ValueError, match="SAM_ENABLE_SERVER_MIC_ATTENTION"):
        load_config()
