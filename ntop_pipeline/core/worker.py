"""Execute one solve or one analysis, with separate immutable stage reports."""
from pathlib import Path
import gc,json,math,os,shutil,subprocess,sys,time,traceback
from common import ROOT,CONFIG,BASE,PYTHON,KEYS,save,digest,now,resources,metrics,preflight
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='8'

def fmt_override(name,value):
    """Serialize a real input for run_case's NAME=VALUE command-line parser."""
    if isinstance(value,(list,tuple)):
        raw=','.join(repr(float(x)) for x in value)
    elif isinstance(value,float):
        raw=repr(value)
    else:
        raw=str(value)
    return f'{name}={raw}'

def paths(index):
    c=CONFIG['cases'][index]
    return c,ROOT/'models'/c['model'],ROOT/'case_records'/f'{index:02d}',Path(CONFIG['exports_root'])/c['model']/c['tag']

def environment(index,model):
    runtime=Path('/home/nicholas/ntop_installation/nTop-6.2.2');tmp=Path(CONFIG['temp_root'])/f'{index:02d}'
    tmp.mkdir(parents=True,exist_ok=True)
    e=dict(os.environ);e.update(V4_ROOT=str(model),NTOP_ROOT=str(runtime),NTOPCL=str(runtime/'ntopcl'),
        NTOP_LICENSE='/home/nicholas/.config/ntop/ntop_automate.lic',NTOP_LBM_LIB_PATH=str(runtime/'lbm'),NTOP_LBM_PATH=str(runtime/'lbm/ntoplbm.bin'),
        LD_LIBRARY_PATH=f'/home/nicholas/ntop_installation/compat:{runtime}:{runtime}/lbm',
        NTOP_ASSETS_DIR=str(ROOT/'assets'),NTOP_VENV_SOURCE=str(BASE/'.venv'),NTOP_POINT_MAPS_SOURCE=str(ROOT/'point_maps_v19'),NTOP_PY=str(PYTHON),
        CUDA_VISIBLE_DEVICES='',PYTHONUNBUFFERED='1',MPLBACKEND='Agg',TMPDIR=str(tmp),MPLCONFIGDIR=str(tmp/'mplconfig'))
    return e

def solve(index):
    case,model,record,out=paths(index);record.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    assert not (record/'solve_finished.json').exists(),'A completed attempt must not be overwritten'
    checks=preflight()
    expected={x['name']:x['value'] for x in json.loads((model/'input_template.json').read_text())['inputs']}
    # V19: the full physical design (geometry/flight/structure/payload/accel/mesh) is carried in
    # case['overrides']; the shared base input_template.json supplies only names/types/defaults.
    overrides=dict(case['overrides'])
    expected.update(overrides)
    command=['/usr/bin/time','-v','-o',str(record/'resource_usage.txt'),str(PYTHON),str(ROOT/'run_case.py'),
        '--notebook','filmnet'+case['version']+'_analysis','--out-dir',str(out),'--maxthreads',str(case.get('cpus',8))]
    for k,v in overrides.items():command.extend(['--set',fmt_override(k,v)])
    started=now();save(record/'started.json',dict(started_at=started,case=case,preflight=checks,command=command,resources=resources()))
    t0=time.monotonic()
    with (record/'console.log').open('w') as log:
        rc=subprocess.call(command,cwd=model,env=environment(index,model),stdout=log,stderr=subprocess.STDOUT)
    wrapper=time.monotonic()-t0;status={}
    for n in ['status.partial.json','status.json']:
        if (out/n).exists():status=json.loads((out/n).read_text())
    results=json.loads((out/'results.json').read_text()) if (out/'results.json').exists() else {};summary={}
    for r in results.get('summary_csv',{}).values():summary.update(r)
    valid={}
    for prefix in ['FullStressPointMap_','FullDisplacementPointMap_','SkinMeshNodes_','RibMeshNodes_','SparWingboxMeshNodes_','FuselageStructsMeshNodes_']:
        files=list(out.glob(prefix+'*.csv'));valid[prefix]=len(files)==1 and files[0].stat().st_size>100
    for n in ['skin_shell.inp','ribs_shell.inp','spar_shell.inp','fuselage_shell.inp']:valid[n]=(out/n).is_file() and (out/n).stat().st_size>100
    actual={x['name']:x['value'] for x in json.loads((out/'input.json').read_text())['inputs']} if (out/'input.json').exists() else {}
    differences={k:dict(expected=v,actual=actual.get(k)) for k,v in expected.items() if k!='Folder Path' and actual.get(k)!=v}
    valid['input_contract']=not differences
    valid['solver_success']=rc==0 and status.get('returncode')==0 and status.get('verdict')=='ok' and status.get('n_error_lines')==0
    for k in ['Max Displacement','Max Stress','Average Stress of 1k Max Points','FE Model DOF']:
        try:valid[k]=math.isfinite(float(summary[k])) and float(summary[k])>0
        except (KeyError,TypeError,ValueError):valid[k]=False
    report=dict(case=case,host=os.uname().nodename,started_at=started,finished_at=now(),exports_path=str(out),checks=valid,
        solver_success=all(valid.values()),input_differences=differences,wrapper_returncode=rc,status=status,summary=summary,
        solver_elapsed_s=status.get('elapsed_s'),solve_wrapper_s=wrapper,resources=resources())
    report['classification']='success' if report['solver_success'] else 'segmentation_fault' if status.get('returncode')==-11 else 'ntop_error'
    for n in ['ntopcl.log','input.json','status.partial.json','status.json','results.json']:
        if (out/n).is_file():shutil.copy2(out/n,record/n)
    entries=[]
    for f in sorted(out.rglob('*')):
        rel=f.relative_to(out)
        if f.is_symlink() or not f.is_file() or any(x in ('tmp','mplconfig','.venv','__pycache__') for x in rel.parts):continue
        entries.append(dict(path=str(rel),size=f.stat().st_size,sha256=digest(f)))
    save(out/'export_manifest.json',dict(files=entries,total_bytes=sum(x['size'] for x in entries)))
    report['export_bytes']=sum(x['size'] for x in entries)
    save(out/'solve_report.json',report);save(record/'solve_finished.json',report)
    return 0 if report['solver_success'] else 1

def hotspots(out):
    import numpy as np
    import pandas as pd
    import area_analysis as area
    source=area.one(out,'FullStressPointMap_*.csv')
    # The exported raw maximum is retained separately from coincident-coordinate averaging.
    rawpeak=-float('inf');rawpoint=None
    for chunk in pd.read_csv(source,header=None,usecols=range(4),chunksize=250000):
        a=chunk.to_numpy(dtype=float);assert np.isfinite(a).all()
        mx=float(a[:,3].max());q=a[a[:,3]==mx,:3];order=np.lexsort((q[:,2],q[:,1],q[:,0]));point=q[order[0]].tolist()
        if mx>rawpeak or (mx==rawpeak and tuple(point)<tuple(rawpoint)):rawpeak,rawpoint=mx,point
    xyz,vals,counts,tree=area.point_map(source);rows=[]
    for component,prefix in {'fuselage':'FuselageStructsMeshNodes','ribs':'RibMeshNodes','skin':'SkinMeshNodes','spar':'SparWingboxMeshNodes'}.items():
        best=-float('inf');point=None;max_distance=0
        for chunk in pd.read_csv(area.one(out,prefix+'_*.csv'),header=None,usecols=range(3),chunksize=250000):
            q=chunk.to_numpy(dtype=float);dist,idx=tree.query(q,workers=4)
            max_distance=max(max_distance,float(dist.max()));assert max_distance<.001
            values=vals[idx,0];mx=float(values.max());candidates=q[values==mx]
            order=np.lexsort((candidates[:,2],candidates[:,1],candidates[:,0]));candidate=candidates[order[0]].tolist()
            if mx>best or (mx==best and tuple(candidate)<tuple(point)):best,point=mx,candidate
        rows.append(dict(component=component,peak_stress_mpa=best/1e6,location_mm=point,max_coordinate_mismatch_mm=max_distance))
    del xyz,vals,counts,tree;gc.collect()
    return dict(raw_export_global_peak_mpa=rawpeak/1e6,raw_export_global_peak_location_mm=rawpoint,components=rows,
        component_assignment='Exact coincident stress coordinates are averaged before component matching; this is separate from fixed-area integration.')

def analyze(index):
    import area_analysis as area
    case,model,record,out=paths(index)
    old=json.loads((record/'solve_finished.json').read_text());assert old['solver_success']
    assert not (record/'analysis_finished.json').exists()
    preflight();start=time.monotonic();report=dict(case=case,started_at=now(),success=False)
    try:
        peaks=hotspots(out);save(record/'hotspots.json',peaks);save(out/'hotspots.json',peaks)
        frozen=model/'fixed_regions.json'
        if index==CONFIG['references'][case['model']]:
            regions=dict(model=case['model'],source_case=case['tag'],source_manifest_sha256=digest(out/'export_manifest.json'),
                config_sha256=digest(model/'area_analysis_config.json'),frozen_at=now(),
                centers_mm={r['component']:r['location_mm'] for r in peaks['components']})
            if frozen.exists():assert json.loads(frozen.read_text())['centers_mm']==regions['centers_mm']
            else:save(frozen,regions)
        regions=json.loads(frozen.read_text());assert regions['config_sha256']==digest(model/'area_analysis_config.json')
        config=json.loads((model/'area_analysis_config.json').read_text());area.ROOT=model
        result=area.analyze_case(dict(case,**old['summary']),config,regions['centers_mm']);m=metrics(result)
        assert all(math.isfinite(m[k]) and m[k]>0 for k in KEYS)
        save(record/'analysis.json',result);save(out/'analysis.json',result)
        report.update(success=True,metrics=m,region_sha256=digest(frozen),hotspots=peaks)
    except Exception:
        report['error']=traceback.format_exc();(record/'analysis_error.txt').write_text(report['error'])
    report.update(finished_at=now(),analysis_elapsed_s=time.monotonic()-start,resources=resources())
    save(record/'analysis_finished.json',report);save(out/'analysis_report.json',report)
    save(record/'finished.json',dict(old,success=report['success'],analysis=report,metrics=report.get('metrics',{})))
    return 0 if report['success'] else 1

if __name__=='__main__':
    if sys.argv[1]=='preflight':print(json.dumps(preflight(),indent=2))
    else:
        stage,index=sys.argv[1],int(sys.argv[2])
        try:sys.exit(solve(index) if stage=='solve' else analyze(index))
        except Exception:
            _,_,rec,_=paths(index);rec.mkdir(parents=True,exist_ok=True);(rec/(stage+'_worker_error.txt')).write_text(traceback.format_exc());raise
