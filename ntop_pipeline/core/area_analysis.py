#!/usr/bin/env python3
"""Fixed physical shell patches and wing root-to-tip displacement.

Integrate piecewise-linear nodal von Mises stress on the exported shell mesh.
Quadratic triangles are split into four triangles using their midside nodes.
Patch boundaries are clipped, rather than selected by a fixed node count.
"""
import gc
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'area_analysis'
COMPONENTS = ['fuselage','ribs','skin','spar']
ELEMENT_NODES = {'STRI65':6,'S6':6,'S6R':6,'S3':3,'S3R':3,'STRI3':3,
                 'S4':4,'S4R':4,'S8':8,'S8R':8,'S9R5':9}


def read_shell(path):
    """Read native nTop Abaqus nodes/elements in numeric batches, not a node dict."""
    nodes, blocks, lines = [], [], []
    mode, kind, width = None, None, 0
    def flush():
        if not lines: return
        text = ''.join(lines).replace('\n',',').replace('D','E')
        a = np.fromstring(text,sep=',',dtype=float if mode=='node' else np.int64)
        if a.size % width: raise ValueError(f'Unexpected wrapped/invalid INP rows in {path}')
        a = a.reshape(-1,width)
        if mode=='node': nodes.append(a)
        else: blocks.append((kind,a[:,1:].copy()))
        lines.clear()
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith('**'): continue
            if line.startswith('*'):
                flush(); mode=None
                upper=line.upper()
                if upper.split(',')[0]=='*NODE': mode,width='node',4
                elif upper.split(',')[0]=='*ELEMENT':
                    kind=next(x.split('=')[1].strip() for x in upper.split(',') if x.strip().startswith('TYPE='))
                    if kind not in ELEMENT_NODES: raise ValueError(f'Unsupported shell element {kind}')
                    mode,width='element',ELEMENT_NODES[kind]+1
            elif mode:
                lines.append(line+'\n')
                if len(lines)>=50000: flush()
        flush()
    raw=np.concatenate(nodes); del nodes
    ids=raw[:,0].astype(np.int64); points=raw[:,1:].copy(); del raw
    order=np.argsort(ids); sorted_ids=ids[order]
    if np.any(np.diff(sorted_ids)<=0): raise ValueError('Duplicate node IDs')
    cells=[]
    for kind,connectivity in blocks:
        idx=np.searchsorted(sorted_ids,connectivity)
        if np.any(idx>=len(ids)) or not np.array_equal(sorted_ids[idx],connectivity):
            raise ValueError('Unknown element node')
        cells.append((kind,order[idx]))
    return points,cells


def triangles(cells):
    for kind,conn in cells:
        n=conn.shape[1]
        patterns={3:[[0,1,2]],6:[[0,3,5],[3,1,4],[5,4,2],[3,4,5]],
                  4:[[0,1,2],[0,2,3]],8:[[0,4,7],[4,1,5],[5,2,6],[6,3,7],[4,5,6],[4,6,7]],
                  9:[[0,4,8],[0,8,7],[4,1,5],[4,5,8],[8,5,2],[8,2,6],[7,8,6],[7,6,3]]}[n]
        for start in range(0,len(conn),30000):
            yield conn[start:start+30000,np.array(patterns)].reshape(-1,3)


def clip(poly,normal,bound):
    """Clip rows [xyz, barycentric coordinates] against n.xyz <= bound."""
    if not len(poly): return poly
    signed=poly[:,:3]@normal-bound
    result=[]
    for i in range(len(poly)):
        a,b=poly[i-1],poly[i]; da,db=signed[i-1],signed[i]
        ina,inb=da<=1e-12,db<=1e-12
        if ina!=inb: result.append(a+(b-a)*(da/(da-db)))
        if inb: result.append(b)
    return np.asarray(result).reshape(-1,6)


def polygon_weights(poly):
    result=np.zeros(3)
    for i in range(1,len(poly)-1):
        q=poly[[0,i,i+1]]
        area=np.linalg.norm(np.cross(q[1,:3]-q[0,:3],q[2,:3]-q[0,:3]))/2
        result+=area*q[:,3:].mean(axis=0)
    return result


def sphere_triangle_weights(xyz,center,radius,sides=128):
    e=xyz[1]-xyz[0]; length=np.linalg.norm(e)
    if length==0: return np.zeros(3)
    e/=length; normal=np.cross(e,xyz[2]-xyz[0]); norm=np.linalg.norm(normal)
    if norm==0: return np.zeros(3)
    normal/=norm; d=np.dot(center-xyz[0],normal)
    if abs(d)>=radius: return np.zeros(3)
    disk_center=center-d*normal; rho=np.sqrt(radius**2-d**2)
    second=np.cross(normal,e); poly=np.column_stack([xyz,np.eye(3)])
    # Inscribed regular polygon: the disk area error is <0.041% at 128 sides.
    for angle in np.arange(sides)*2*np.pi/sides:
        n=e*np.cos(angle)+second*np.sin(angle)
        poly=clip(poly,n,np.dot(n,disk_center)+rho*np.cos(np.pi/sides))
        if len(poly)<3: return np.zeros(3)
    return polygon_weights(poly)


def region_weights(points,cells,center=None,radius=None,y_bounds=None):
    weights=np.zeros(len(points))
    if center is not None: center=np.asarray(center,dtype=float)
    for tri in triangles(cells):
        xyz=points[tri]
        if y_bounds is None:
            # Bounding boxes reject distant triangles, including empty batches.
            near=np.all((xyz.max(axis=1)>=center-radius)&(xyz.min(axis=1)<=center+radius),axis=1)
        else:
            lo,hi=y_bounds
            near=(xyz[:,:,1].max(axis=1)>=lo)&(xyz[:,:,1].min(axis=1)<=hi)
        if not near.any(): continue
        tri,xyz=tri[near],xyz[near]
        if y_bounds is None:
            inside=np.all(np.linalg.norm(xyz-center,axis=2)<=radius,axis=1)
        else: inside=np.all((xyz[:,:,1]>=lo)&(xyz[:,:,1]<=hi),axis=1)
        a=xyz[inside]
        area=np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1)/2
        np.add.at(weights,tri[inside].ravel(),np.repeat(area/3,3))
        for ids,v in zip(tri[~inside],xyz[~inside]):
            if y_bounds is None: w=sphere_triangle_weights(v,center,radius)
            else:
                poly=np.column_stack([v,np.eye(3)])
                poly=clip(poly,np.array([0.,1.,0.]),hi)
                poly=clip(poly,np.array([0.,-1.,0.]),-lo)
                w=polygon_weights(poly)
            weights[ids]+=w
    if weights.sum()<=0: raise ValueError('Empty physical surface region')
    return weights


def point_map(path,vector=False):
    raw=pd.read_csv(path,header=None,usecols=range(6 if vector else 4)).to_numpy(dtype=float)
    if not np.isfinite(raw).all(): raise ValueError('Nonfinite point map')
    xyz,inv,counts=np.unique(raw[:,:3],axis=0,return_inverse=True,return_counts=True)
    vals=np.column_stack([np.bincount(inv,weights=raw[:,i])/counts for i in range(3,raw.shape[1])])
    del raw,inv;gc.collect()
    return xyz,vals,counts,cKDTree(xyz)


def one(folder,pattern):
    files=list(folder.glob(pattern))
    if len(files)!=1: raise ValueError(f'Expected one {pattern} in {folder}')
    return files[0]


def fit_root_motion(points,u,weights):
    """Linear-elastic rigid-motion fit, with translations in mm and omega in rad."""
    total=weights.sum(); w=weights/total
    origin=w@points;translation=w@u
    r=points-origin;v=u-translation
    mat=np.eye(3)*np.sum(w*np.sum(r*r,axis=1))-(r*w[:,None]).T@r
    if np.linalg.cond(mat)>1e10: raise ValueError('Root patch cannot determine rotation')
    omega=np.linalg.solve(mat,np.sum(w[:,None]*np.cross(r,v),axis=0))
    residual=v-np.cross(omega,r)
    return origin,translation,omega,float(np.sqrt(np.sum(w*np.sum(residual**2,axis=1))))


def analyze_case(case,config,centers):
    folder=ROOT/'runs/filmnetv7'/case['tag']
    source=one(folder,'FullStressPointMap_*.csv')
    xyz,values,counts,tree=point_map(source)
    areas=[]
    skin=None
    for component in COMPONENTS:
        points,cells=read_shell(folder/(component+'_shell.inp'))
        for radius in config['radii_mm']:
            weights=region_weights(points,cells,center=centers[component],radius=radius)
            selected=np.flatnonzero(weights>0); w=weights[selected]
            distance,idx=tree.query(points[selected],workers=4)
            if distance.max()>0.001: raise ValueError(f'{component} stress coordinates do not match FE mesh')
            sigma=values[idx,0];area=float(w.sum())
            areas.append(dict(tag=case['tag'],skin_factor=case['skin_factor'],edge_mm=case['edge_mm'],
                              tolerance_mm=case['tolerance_mm'],skin_edge_mm=case['edge_mm']*case['skin_factor'],component=component,
                              radius_mm=radius,area_mm2=area,area_mean_stress_mpa=float(w@sigma/area/1e6),
                              node_mean_stress_mpa=float(sigma.mean()/1e6),contributing_nodes=len(selected),
                              shared_coordinate_area_percent=float(w[counts[idx]>1].sum()/area*100),
                              max_coordinate_mismatch_mm=float(distance.max()),
                              center_x_mm=centers[component][0],center_y_mm=centers[component][1],center_z_mm=centers[component][2]))
        if component=='skin': skin=(points,cells)
        else: del points,cells
    del xyz,values,counts,tree;gc.collect()
    points,cells=skin
    dispfile=one(folder,'FullDisplacementPointMap_*.csv')
    xyz,values,counts,tree=point_map(dispfile,vector=True)
    # nTop export Units controls coordinates; vectors remain SI, verified with a known vector.
    values*=1000
    maximum=float(np.linalg.norm(values,axis=1).max())
    # Summary column uses Text from Scalar with a 0.001 m (1 mm) unit constant.
    # Unlike the raw vector map, that CSV value is already in millimetres.
    if config['summary_displacement_units'] != 'mm':
        raise ValueError('Expected the audited V7 summary displacement in mm')
    reference=float(case['Max Displacement'])
    if not np.isclose(maximum,reference,rtol=2e-4,atol=1e-5):
        raise ValueError(f'Displacement units/maximum mismatch: map {maximum}, summary {reference} mm')
    displacements=[]
    for side,sign in [('left',-1),('right',1)]:
        root=config['root_span_mm'];half=config['root_band_halfwidth_mm'];tip=config['tip_span_mm']
        rb=sorted([sign*(root-half),sign*(root+half)])
        tb=sorted([sign*(tip-config['tip_band_width_mm']),sign*tip])
        rw=region_weights(points,cells,y_bounds=rb);tw=region_weights(points,cells,y_bounds=tb)
        ri=np.flatnonzero(rw>0);ti=np.flatnonzero(tw>0)
        rd,ridx=tree.query(points[ri],workers=4);td,tidx=tree.query(points[ti],workers=4)
        if max(rd.max(),td.max())>0.001: raise ValueError('Displacement and shell coordinates do not match')
        rp,ru,omega,residual=fit_root_motion(points[ri],values[ridx],rw[ri])
        tp=np.average(points[ti],axis=0,weights=tw[ti]);tu=np.average(values[tidx],axis=0,weights=tw[ti])
        relative=tu-ru;corrected=relative-np.cross(omega,tp-rp)
        row=dict(tag=case['tag'],skin_factor=case['skin_factor'],edge_mm=case['edge_mm'],
                 tolerance_mm=case['tolerance_mm'],skin_edge_mm=case['edge_mm']*case['skin_factor'],side=side,
                 relative_norm_mm=float(np.linalg.norm(relative)),root_rotation_removed_norm_mm=float(np.linalg.norm(corrected)),
                 root_fit_residual_rms_mm=residual,root_area_mm2=float(rw.sum()),tip_area_mm2=float(tw.sum()),
                 root_nodes=len(ri),tip_nodes=len(ti),max_displacement_mm=maximum,
                 max_coordinate_mismatch_mm=float(max(rd.max(),td.max())))
        for i,axis in enumerate('xyz'):
            row.update({f'relative_u{axis}_mm':float(relative[i]),f'root_rotation_removed_u{axis}_mm':float(corrected[i]),
                        f'root_rotation_{axis}_rad':float(omega[i]),f'root_centroid_{axis}_mm':float(rp[i]),f'tip_centroid_{axis}_mm':float(tp[i])})
        displacements.append(row)
    return dict(tag=case['tag'],area_stresses=areas,relative_displacements=displacements)


def main():
    OUT.mkdir(exist_ok=True)
    config=json.loads((ROOT/'area_analysis_config.json').read_text())
    report=json.loads((ROOT/'study_status.json').read_text())
    cases=[r for r in report['rows'] if r.get('analysis_fields') and r.get('exports_valid') and
           r.get('verdict')=='ok' and r.get('returncode')==0 and r.get('scheduler',{}).get('state')=='COMPLETED']
    if not any(c['tag']==config['reference_case'] for c in cases):
        (OUT/'status.json').write_text(json.dumps(dict(state='awaiting_field_baseline',message='Fixed-area and relative-displacement results require the export-enabled baseline.'),indent=2)+'\n')
        print('Area analysis: awaiting the export-enabled baseline.');return
    digest=hashlib.sha256((ROOT/'area_analysis_config.json').read_bytes()).hexdigest()
    cp=OUT/'fixed_regions.json'
    if cp.exists():
        regions=json.loads(cp.read_text());assert regions['config_sha256']==digest,'Region configuration changed after freezing'
    else:
        loc=pd.read_csv(ROOT/'plots/max_stress_locations.csv');base=loc[loc.tag==config['reference_case']]
        centers={c:base[base.entity==c][['x_mm','y_mm','z_mm']].iloc[0].tolist() for c in COMPONENTS}
        regions=dict(reference_case=config['reference_case'],centers_mm=centers,config_sha256=digest,config=config)
        cp.write_text(json.dumps(regions,indent=2)+'\n')
    cache_dir=OUT/'per_case';cache_dir.mkdir(exist_ok=True)
    results=[]
    for case in sorted(cases,key=lambda c:-c['edge_mm']):
        cache=cache_dir/(case['tag']+'.json')
        if cache.exists():
            result=json.loads(cache.read_text());assert result['config_sha256']==digest
        else:
            print('Area analysis:',case['tag'],flush=True)
            result=analyze_case(case,config,regions['centers_mm']);result['config_sha256']=digest
            cache.write_text(json.dumps(result,indent=2)+'\n')
        results.append(result)
    stress=pd.DataFrame([row for result in results for row in result['area_stresses']])
    disp=pd.DataFrame([row for result in results for row in result['relative_displacements']])
    for keys,df,metrics in [(['component','radius_mm'],stress,['area_mean_stress_mpa','area_mm2']),
                            (['side'],disp,['relative_norm_mm','root_rotation_removed_norm_mm'])]:
        for metric in metrics:
            df[metric+'_change_from_baseline_percent']=df.groupby(keys)[metric].transform(lambda x:(x/x.iloc[0]-1)*100)
    stress.to_csv(OUT/'fixed_area_stress.csv',index=False);disp.to_csv(OUT/'root_to_tip_displacement.csv',index=False)
    original=next((r for r in report['rows'] if r.get('analysis_role')=='reference_only' and r.get('verdict')=='ok'),None)
    repeat=next(c for c in cases if c['tag']==config['reference_case'])
    if original:
        comparisons=[]
        for metric in ['Max Displacement','Max Stress','Average Stress of 1k Max Points','FE Model DOF']:
            a,b=float(original[metric]),float(repeat[metric])
            comparisons.append(dict(metric=metric,original_baseline=a,export_enabled_baseline=b,change_percent=(b/a-1)*100))
        pd.DataFrame(comparisons).to_csv(OUT/'baseline_repeat_comparison.csv',index=False)
    from plot_area_analysis import make_plots
    make_plots(stress,disp,config,OUT)
    (OUT/'status.json').write_text(json.dumps(dict(state='updated',cases=[c['tag'] for c in cases],config_sha256=digest),indent=2)+'\n')


if __name__=='__main__': main()
