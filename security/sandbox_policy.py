from dataclasses import dataclass
@dataclass(frozen=True)
class SandboxPolicy:
    network:bool=False; filesystem_write:bool=False; process_creation:bool=False
    def allows(self,capability): return {'network':self.network,'filesystem_write':self.filesystem_write,'process_creation':self.process_creation}.get(capability,False)
