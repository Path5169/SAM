import asyncio, tempfile
from pathlib import Path
from agent_system.workspace_policy import WorkspacePolicy
from security.capability_broker import CapabilityBroker, CapabilityGrant, CapabilityDenied
from security.transactional_workspace import TransactionalWorkspace
from security.sandbox_runtime import SafeProcessSandbox, SandboxViolation

def test_capability_broker_denies_risk_and_grants_filesystem():
    with tempfile.TemporaryDirectory() as d:
        p=WorkspacePolicy(allowed_roots=[Path(d)], _include_default_blocklist=False)
        b=CapabilityBroker(p); b.grant(CapabilityGrant("a",frozenset({"filesystem_write"}),max_risk="reversible",filesystem_write=True))
        b.authorize("a","filesystem_write",risk_tier="reversible",path=str(Path(d)/"x"),write=True)
        try: b.authorize("a","process_creation",risk_tier="system_control")
        except CapabilityDenied: return
        assert False

def test_transaction_rollback():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d); f=root/"x.txt"; f.write_text("old")
        p=WorkspacePolicy(allowed_roots=[root],_include_default_blocklist=False)
        t=TransactionalWorkspace(p,state_root=root/"tx"); tx=t.begin([f]); f.write_text("new"); t.rollback(tx); assert f.read_text()=="old"

def test_safe_process_allowlist_and_no_shell():
    with tempfile.TemporaryDirectory() as d:
        r=SafeProcessSandbox(timeout=5).run(["python","-c","print(2+2)"],d); assert r.returncode==0 and "4" in r.stdout
        try: SafeProcessSandbox().run("rm -rf /",d)
        except SandboxViolation: return
        assert False

def test_safe_computer_controller_uses_grant_and_workspace():
    from security.computer_control import SafeComputerController
    with tempfile.TemporaryDirectory() as d:
        root=Path(d); policy=WorkspacePolicy(allowed_roots=[root],_include_default_blocklist=False)
        broker=CapabilityBroker(policy)
        broker.grant(CapabilityGrant("coder",frozenset({"filesystem_write","filesystem_read","process_creation"}),max_risk="reversible",filesystem_write=True,process_creation=True))
        ctl=SafeComputerController(broker)
        ctl.write_file("coder",str(root/"a.txt"),"hello")
        assert ctl.read_file("coder",str(root/"a.txt"))=="hello"
        result=ctl.run_command("coder",["python","-c","print('ok')"],str(root))
        assert result.returncode==0 and "ok" in result.stdout
