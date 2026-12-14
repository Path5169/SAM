from __future__ import annotations

from threading import RLock

from ..modules.base_module import SensoryModule


class PerceptionRegistry:
    """
    Maintains awareness of all registered sensory modules.

    Supports dynamic registration and discovery without requiring
    the Perception to be redesigned when new senses are added.
    Thread-safe.
    """

    def __init__(self) -> None:
        self._modules: dict[str, SensoryModule] = {}
        self._lock = RLock()

    def register(self, module: SensoryModule) -> None:
        with self._lock:
            if module.module_id in self._modules:
                raise DuplicateModuleError(
                    f"Module '{module.module_id}' is already registered"
                )
            self._modules[module.module_id] = module

    def deregister(self, module_id: str) -> None:
        with self._lock:
            if module_id not in self._modules:
                raise ModuleNotFoundError(f"Module '{module_id}' not found")
            del self._modules[module_id]

    def enable(self, module_id: str) -> None:
        with self._lock:
            self._get(module_id).enable()

    def disable(self, module_id: str) -> None:
        with self._lock:
            self._get(module_id).disable()

    def get(self, module_id: str) -> SensoryModule:
        with self._lock:
            return self._get(module_id)

    def has(self, module_id: str) -> bool:
        with self._lock:
            return module_id in self._modules

    def all_modules(self) -> list[SensoryModule]:
        with self._lock:
            return list(self._modules.values())

    def all_enabled(self) -> list[SensoryModule]:
        with self._lock:
            return [m for m in self._modules.values() if m.is_enabled]

    def _get(self, module_id: str) -> SensoryModule:
        module = self._modules.get(module_id)
        if module is None:
            raise ModuleNotFoundError(f"Module '{module_id}' not found")
        return module


class DuplicateModuleError(Exception):
    pass


class ModuleNotFoundError(Exception):
    pass
