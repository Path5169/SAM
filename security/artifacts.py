from dataclasses import dataclass
from pathlib import Path
import hashlib,mimetypes,stat,zipfile,tarfile
@dataclass
class ArtifactInfo:
    path:str; sha256:str; size:int; mime_type:str|None; extension:str; executable:bool; symlink:bool
def inspect_artifact(path):
    p=Path(path); h=hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
    s=p.stat(); return ArtifactInfo(str(p),h.hexdigest(),s.st_size,mimetypes.guess_type(p.name)[0],p.suffix.lower(),bool(s.st_mode&stat.S_IXUSR),p.is_symlink())
def inspect_archive(path):
    p=Path(path)
    if zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z:return [i.filename for i in z.infolist()]
    if tarfile.is_tarfile(p):
        with tarfile.open(p) as t:return [i.name for i in t.getmembers()]
    return []
