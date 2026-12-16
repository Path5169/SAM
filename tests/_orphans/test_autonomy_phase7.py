from agent_system.autonomy_phase7 import AuthorityRegistry, UnifiedAutonomyController, TortureLab


def test_authority_registry_detects_missing_and_binding():
    r = AuthorityRegistry()
    r.bind("mission", object(), source="test")
    assert "mission" not in r.missing()
    assert any(x.authority == "agent" for x in r.audit())


def test_metacognitive_control_actions():
    r = AuthorityRegistry()
    for name in ("mission", "agent", "task", "model", "memory", "execution", "event", "policy"):
        r.bind(name, object(), source="test")
    c = UnifiedAutonomyController(r)
    assert c.decide(progress=.2, confidence=.8, risk=.1, resource_pressure=.98, verification_score=.9, active_agents=2, desired_agents=2).action == "throttle"
    assert c.decide(progress=.2, confidence=.8, risk=.9, resource_pressure=.2, verification_score=.4, active_agents=1, desired_agents=2).action == "verify"
    assert c.decide(progress=.2, confidence=.2, risk=.1, resource_pressure=.2, verification_score=.9, active_agents=1, desired_agents=2).action == "seek_evidence"


def test_torture_lab():
    r = AuthorityRegistry()
    for name in ("mission", "agent", "task", "model", "memory", "execution", "event", "policy"):
        r.bind(name, object(), source="test")
    results = TortureLab(UnifiedAutonomyController(r)).run()
    assert len(results) >= 6
    assert all(x.passed for x in results)
