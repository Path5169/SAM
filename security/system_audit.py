import platform,shutil,getpass
def audit_system(): return {'os':platform.platform(),'hostname':platform.node(),'python':platform.python_version(),'user':getpass.getuser(),'tools':{x:bool(shutil.which(x)) for x in ('yara','clamscan','trivy','semgrep')},'warnings':[]}
