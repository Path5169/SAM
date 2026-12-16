import asyncio,hashlib
import pytest
from model_orchestrator import (
    LocalModelEcosystem, Capability, CapabilityRequest, Policy,
    ModelDefinition, RuntimeSpec, Artifact, InstallationSpec,
)
from model_orchestrator.adapters.base import ModelAdapter
class A(ModelAdapter):
 def __init__(self):self.calls=0;self.unloads=0
 async def execute(self,r):self.calls+=1;return 'ok'
 async def unload(self):self.unloads+=1

def test_capability_registry(tmp_path):
 e=LocalModelEcosystem(storage_root=tmp_path);d=e.registry.get('ollama:qwen2.5:3b');assert Capability.CODING in d.capabilities and Capability.CHAT in d.capabilities

def test_persistent_registry(tmp_path):
 e=LocalModelEcosystem(storage_root=tmp_path);e.attach_installed_adapter('ollama:qwen2.5:3b',A());e2=LocalModelEcosystem(storage_root=tmp_path);assert e2.registry.installed_model('ollama:qwen2.5:3b')

def test_router_policy(tmp_path):
 e=LocalModelEcosystem(storage_root=tmp_path);e.attach_installed_adapter('ollama:qwen2.5:3b',A());s=e.router.select(CapabilityRequest(Capability.CHAT,policy=Policy.LOCAL_ONLY));assert s.model_id=='ollama:qwen2.5:3b'

def test_storage_atomic(tmp_path):
 e=LocalModelEcosystem(storage_root=tmp_path);st=e.storage.stage('x');(st/'m').write_bytes(b'x');target=e.storage.activate(st,'x');assert target.joinpath('m').read_bytes()==b'x'
@pytest.mark.asyncio
async def test_runtime_lifecycle(tmp_path):
 e=LocalModelEcosystem(storage_root=tmp_path,idle_timeout=.01);a=A();e.attach_installed_adapter('ollama:qwen2.5:3b',a);assert await e.runtime.execute('ollama:qwen2.5:3b',{})=='ok';await asyncio.sleep(.03);assert a.unloads>=1
@pytest.mark.asyncio
async def test_pipeline(tmp_path):
 e=LocalModelEcosystem(storage_root=tmp_path);e.attach_installed_adapter('ollama:qwen2.5:3b',A());from model_orchestrator.pipelines import PipelineEngine,PipelineStep;r=await PipelineEngine(e.router,e.runtime).run([PipelineStep('answer',Capability.CHAT)],{'x':1});assert r.failed_step is None and 'answer' in r.outputs
@pytest.mark.asyncio
async def test_hash_install(monkeypatch,tmp_path):
 body=b'abc';sha=hashlib.sha256(body).hexdigest()
 class R:
  def __init__(self):self.done=False
  def __enter__(self):return self
  def __exit__(self,*a):pass
  def read(self,n=-1):
   if self.done:return b''
   self.done=True;return body
 import urllib.request;monkeypatch.setattr(urllib.request,'urlopen',lambda *a,**k:R())
 e=LocalModelEcosystem(storage_root=tmp_path);d=ModelDefinition('x','X','1','trusted','x',frozenset({Capability.CHAT}),RuntimeSpec(),artifacts=(Artifact('m','https://models.example.com/m',sha256=sha,size_bytes=3),),installation=InstallationSpec(trusted_hosts=('models.example.com',)));await e.installer.install(d);assert (tmp_path/'x'/'m').read_bytes()==body
