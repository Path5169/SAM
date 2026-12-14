"""Focused SAM model-ecosystem benchmark. Uses fake adapters for deterministic E2E validation and never downloads weights."""
from __future__ import annotations
import asyncio,time,tempfile
from pathlib import Path
from model_orchestrator import LocalModelEcosystem,Capability,CapabilityRequest,Policy
from model_orchestrator.adapters.base import ModelAdapter
from model_orchestrator.pipelines import PipelineEngine,PipelineStep
class FakeAdapter(ModelAdapter):
 def __init__(self): self.calls=0; self.unloads=0
 async def execute(self,request): self.calls+=1; return {'text':'local-e2e-ok','input':request}
 async def unload(self): self.unloads+=1
async def main():
 with tempfile.TemporaryDirectory() as tmp:
  e=LocalModelEcosystem(storage_root=Path(tmp),idle_timeout=.05); a=FakeAdapter(); e.attach_installed_adapter('ollama:qwen2.5:3b',a)
  checks=[]; t=time.perf_counter(); s=e.router.select(CapabilityRequest(Capability.CODING,policy=Policy.LOCAL_ONLY)); checks.append(('capability routing',s.model_id=='ollama:qwen2.5:3b'))
  r=await e.runtime.execute(s.model_id,{'messages':[{'role':'user','content':'write code'}]}); checks.append(('runtime inference',r['text']=='local-e2e-ok' and a.calls==1))
  p=await PipelineEngine(e.router,e.runtime).run([PipelineStep('step1',Capability.CODING)],{'messages':[]}); checks.append(('pipeline e2e',p.failed_step is None))
  await asyncio.sleep(.08); checks.append(('idle unload',a.unloads>=1)); checks.append(('persistent catalog',bool(e.center.catalog())))
  for n,ok in checks: print(f'{"PASS" if ok else "FAIL":4} {n}')
  print(f'elapsed={time.perf_counter()-t:.4f}s; passed={sum(x[1] for x in checks)}/{len(checks)}')
  return 0 if all(x[1] for x in checks) else 1
if __name__=='__main__': raise SystemExit(asyncio.run(main()))
