from model_orchestrator import Capability, LocalModelEcosystem, SpecialistRole
from brain.cognitive.protocol import MessageType
from brain.cognitive.state import CognitiveState


def test_specialist_profile_is_derived_from_model_definition(tmp_path):
    e = LocalModelEcosystem(storage_root=tmp_path)
    p = e.specialists.get('ollama:qwen2.5:3b')
    assert p is not None
    assert p.role is SpecialistRole.REASONER
    assert Capability.REASONING in p.strengths
    assert Capability.VISION in p.weaknesses


def test_local_cognitive_request_uses_authoritative_router(tmp_path):
    e = LocalModelEcosystem(storage_root=tmp_path)
    e.attach_callable('ollama:qwen2.5:3b', lambda system, messages: 'ok')
    msg = e.cognitive_orchestrator.request('sam-core', Capability.REASONING, objective='plan this task')
    assert msg.type is MessageType.REQUEST
    assert msg.recipient == 'ollama:qwen2.5:3b'
    assert msg.capability_required == ('reasoning',)
    assert e.cognitive_orchestrator.state(msg.task_id).execution_state == 'routed'


def test_shared_cognitive_state_snapshot():
    state = CognitiveState('task-1', 'do a thing')
    state.plan.append('inspect')
    state.add('decisions', {'model': 'reasoner'})
    snap = state.snapshot()
    assert snap['task_id'] == 'task-1'
    assert snap['decisions'][0]['model'] == 'reasoner'
