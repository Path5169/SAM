import pytest

from self_model import SelfCore


@pytest.fixture
def self_core() -> SelfCore:
    core = SelfCore(application_name="SAM", version="0.1.0")
    core.on_initialize()
    core.on_activate()
    return core
