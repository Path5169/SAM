from model_orchestrator import Capability, CapabilityRequest, LocalModelEcosystem, ModelDefinition, RuntimeSpec, Requirements
import pytest
from model_orchestrator.installer import InstallationError


def test_local_router_rejects_remote_marked_model(tmp_path):
    e = LocalModelEcosystem(storage_root=tmp_path)
    d = ModelDefinition('remote', 'Remote', '1', 'test', 'remote', frozenset({Capability.CHAT}), RuntimeSpec(), Requirements(), privacy_local=False, metadata={'remote': True})
    e.register_definition(d)
    e.registry.mark_installed(__import__('model_orchestrator', fromlist=['InstalledModel']).InstalledModel(d))
    sel = e.router.select(CapabilityRequest(Capability.CHAT, require_local=True, require_offline=True))
    assert sel.model_id is None

@pytest.mark.asyncio
async def test_installer_rejects_nonlocal_definition(tmp_path):
    e = LocalModelEcosystem(storage_root=tmp_path)
    d = ModelDefinition('remote', 'Remote', '1', 'test', 'remote', frozenset({Capability.CHAT}), RuntimeSpec(), privacy_local=False, metadata={'remote': True})
    with pytest.raises(InstallationError):
        await e.installer.install(d)
