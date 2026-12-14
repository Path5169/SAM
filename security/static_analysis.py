from dataclasses import dataclass
from pathlib import Path
import re
@dataclass
class Finding: severity:str; rule:str; path:str; detail:str
@dataclass
class ArtifactReport: target:str; findings:list[Finding]; files:list[str]
def analyze_artifact(path):
    p=Path(path); fs=[]
    if p.suffix.lower() in {'.py','.js','.ts','.ps1','.sh','.bat'}:
        t=p.read_text(errors='ignore')
        for rule,pat,sev in [('dynamic-code',r'\b(eval|exec)\s*\(','high'),('pickle',r'\bpickle\.','medium'),('shell',r'shell\s*=\s*True','high'),('secret',r'(?i)(api[_-]?key|password|secret)\s*[:=]','medium')]:
            if re.search(pat,t): fs.append(Finding(sev,rule,str(p),f'Pattern matched: {rule}'))
    return ArtifactReport(str(p),fs,[str(p)])
def analyze_repository(root):
    r=Path(root); fs=[]; files=[]
    for p in r.rglob('*'):
        if p.is_file() and '.git' not in p.parts:
            files.append(str(p.relative_to(r)))
            if p.suffix.lower() in {'.py','.js','.ts','.ps1','.sh','.bat'}:
                try: fs.extend(analyze_artifact(p).findings)
                except OSError: pass
    return ArtifactReport(str(r),fs,files)
