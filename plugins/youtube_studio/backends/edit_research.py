from dataclasses import dataclass,asdict
from pathlib import Path
import shutil
@dataclass
class ResourceRequirement: name:str; kind:str; available:bool; source:str='local'; requires_permission:bool=False
@dataclass
class EditPlan: category:str; style:str; pacing:str; transitions:list[str]; visual_layers:list[str]; resources:list[ResourceRequirement]
class EditResearcher:
    def classify(self,brief):
        b=brief.lower()
        for k,terms in [('tutorial',('tutorial','how to','guide')),('review',('review','unboxing','comparison')),('gaming',('gaming','gameplay')),('short_form',('short','shorts','reel')),('storytelling',('story','documentary'))]:
            if any(t in b for t in terms): return k
        return 'general'
    def plan(self,brief,assets=None,asset_root=None):
        c=self.classify(brief); p={'tutorial':('clean instructional','moderate',['cut','zoom'],'captions, callouts'),'review':('demonstrative review','moderate',['cut','product close-up'],'spec overlays, b-roll'),'gaming':('high-energy gameplay','fast',['cut','beat cut'],'captions, gameplay overlays'),'short_form':('fast short-form','very fast',['jump cut','match cut'],'captions, b-roll'),'storytelling':('cinematic narrative','variable',['cut','dissolve'],'b-roll, music bed'),'general':('clean modern','moderate',['cut'],'captions, b-roll')}[c]
        root=Path(asset_root) if asset_root else None; assets=assets or []; req=[]
        for n,k in [('ffmpeg','tool'),('caption font','font'),('music bed','audio'),('B-roll','video'),('sound effects','audio')]:
            a=shutil.which('ffmpeg') is not None if n=='ffmpeg' else any(n.split()[0].lower() in str(x).lower() for x in assets) or bool(root and root.exists() and any(root.rglob('*')))
            req.append(ResourceRequirement(n,k,a,'local' if a else 'external',not a))
        return EditPlan(c,p[0],p[1],p[2],p[3].split(', '),req)
def plan_to_dict(plan): return asdict(plan)
