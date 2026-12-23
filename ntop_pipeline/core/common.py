from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os
ROOT=Path(__file__).resolve().parent
CONFIG=json.loads((ROOT/'campaign.json').read_text())
BASE=Path('/home/nicholas/ntop_runs/decodeibm_v7_validation_20261014')
PYTHON=BASE/'.venv/bin/python'
GIB=1024**3
KEYS=['left_root_to_tip_mm','right_root_to_tip_mm','max_component_area_mean_mpa']
def now():return datetime.now(timezone.utc).isoformat()
def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def resources():
    cg=next(x.split(':',2)[2] for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    p=Path('/sys/fs/cgroup')/cg.lstrip('/');r=dict(cgroup=cg,cpu_affinity=sorted(os.sched_getaffinity(0)))
    for n in ['memory.peak','memory.events','cpu.stat']:
        if (p/n).exists():r[n]=(p/n).read_text().strip()
    if r.get('memory.peak','').isdigit():r['peak_memory_gib']=int(r['memory.peak'])/GIB
    return r
def metrics(a):
    rows=[r for r in a['area_stresses'] if r['radius_mm']==20]
    assert {r['component'] for r in rows}=={'fuselage','ribs','skin','spar'}
    r=max(rows,key=lambda r:r['area_mean_stress_mpa'])
    result=dict(max_component_area_mean_mpa=r['area_mean_stress_mpa'],controlling_component=r['component'])
    result.update({r['side']+'_root_to_tip_mm':r['relative_norm_mm'] for r in a['relative_displacements']})
    return result
def preflight():
    checks={n:digest(ROOT/n)==sha for n,sha in CONFIG['hashes'].items()}
    checks['license_readable']=os.access('/home/nicholas/.config/ntop/ntop_automate.lic',os.R_OK)
    checks['python']=PYTHON.is_file()
    checks['windows_python_shim']=(BASE/'.venv/Scripts/python.exe').exists()
    checks['filmnet_script']=(BASE/'point_maps/filmnet_direct_stl.py').is_file()
    assert all(checks.values()),checks
    return checks
