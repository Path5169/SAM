import shutil
TOOLS=('yara','clamscan','trivy','semgrep','ffmpeg')
def discover_tools(): return {x:bool(shutil.which(x)) for x in TOOLS}
