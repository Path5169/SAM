import pytest

from core.model_orchestrator.models_v2 import ModelDefinition, RuntimeSpec, ModelState
from core.model_orchestrator.registry_v2 import ModelRegistryV2
from core.model_orchestrator.runtime.manager import RuntimeManager


class Adapter:
    async def execute(self, request): return 'done'
    async def unload(self): return None


def model():
    return ModelDefinition('m','M','1','test','test',frozenset(),RuntimeSpec())


@pytest.mark.asyncio
async def test_runtime_state_is_reflected_in_registry():
    reg = ModelRegistryV2()
    d = model(); reg.register(d)
    from core.model_orchestrator.models_v2 import InstalledModel
    reg.mark_installed(InstalledModel(d))
    rt = RuntimeManager(reg, idle_timeout=3600)
    rt.register('m', Adapter())
    assert reg.installed_model('m').state == ModelState.INSTALLED
    await rt.execute('m', {})
    assert reg.installed_model('m').state == ModelState.IDLE
    await rt.unload('m')
    assert reg.installed_model('m').state == ModelState.INSTALLED
