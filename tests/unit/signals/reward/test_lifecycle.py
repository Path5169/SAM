from signals.reward import RewardSystemLifecycle


class RecordingCore:
    """Duck-typed stand-in for RewardCore: records which lifecycle method was called."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def initialize(self) -> None:
        self.calls.append("initialize")

    def activate(self) -> None:
        self.calls.append("activate")

    def suspend(self) -> None:
        self.calls.append("suspend")

    def resume(self) -> None:
        self.calls.append("resume")

    def shutdown(self) -> None:
        self.calls.append("shutdown")


def test_lifecycle_adapter_delegates_each_call() -> None:
    fake_core = RecordingCore()
    adapter = RewardSystemLifecycle(fake_core)  # type: ignore[arg-type]

    adapter.on_initialize()
    adapter.on_activate()
    adapter.on_suspend()
    adapter.on_resume()
    adapter.on_shutdown()

    assert fake_core.calls == ["initialize", "activate", "suspend", "resume", "shutdown"]
