"""Two-click proposals, candidate ranking, pointer to the widest posterior and optional VC3D files."""
from pathlib import Path
import numpy as np
import uuid
from io14 import ensure,save,sha,outdir,commit,read
from fiber_pair14 import infer,models
def wire(positions,space):
    # Explicit controls, true endpoints and no inferred HV label or native tracing metadata.
    return dict(type='vc3d_fiber',version=4,uuid=str(uuid.uuid4()),generation=1,
        line_points=positions.tolist(),control_points=[dict(position=p.tolist())for p in positions[::32]],
        tags=['RC14','review'],vc_open_data_coordinate_space=space)
def compare(scores,pairs):
    if len(pairs)<2 or not np.array_equal(pairs[:,0],np.broadcast_to(pairs[0,0],pairs[:,0].shape)):return None
    if np.ptp(np.linalg.norm(pairs[:,1]-pairs[:,0],axis=1))>3.00001:return None
    return np.argsort(-scores,kind='stable').tolist()
def fitted(ct,clicks,org,net):
    segments=clicks.shape[1]-1
    grouped=np.stack([clicks[:,:-1],clicks[:,1:]],axis=2)
    pairs=grouped.reshape(-1,2,3)
    res=infer(ct,np.ascontiguousarray(pairs-org),net)
    for k in ['coarse','selected']:
        res[k]+=org
        res[k][:,[0,-1]]=pairs
        if segments>1:
            for name in [k,k+'_spread']:
                y=res[name]
                res[name]=np.concatenate([y[::2,:-1],y[1::2]],axis=1)
            for suffix,reduce in [('_score',np.minimum),('_clipped',np.logical_or)]:
                y=res[k+suffix]
                res[k+suffix]=reduce(y[::2],y[1::2])
        ensure(np.array_equal(res[k][:,::32],clicks),'Path bypasses input marks')
    return res
def run(data,pairs,out,device,space=None,um=None,base_step=1):
    ensure(um is None or min(abs(float(um)-q)for q in (7.91,9.6))<.02,'Tested only on 7.91 or about 9.60 micrometre CT')
    ensure(base_step in (1,4),'Base step is 1 for level zero, 4 for level two')
    ensure(base_step==1 or (um is not None and abs(float(um)-9.6)<.02),'Specify the working level-two sampling with --um')
    if space is not None:
        ensure(bool(space.strip())and len(space)<=240 and all(c.isprintable()for c in space),'Pass the real coordinate frame for VC3D')
        ensure(space.endswith('@L0'),'Name the original @L0 space for VC3D export')
        if um is not None and abs(float(um)-9.6)<.02:ensure(base_step==4,'The evaluated 9.6 micrometre collections require --base-step 4 to export to level zero')
    if pairs.ndim==2:pairs=pairs[None]
    ensure(pairs.ndim==3 and pairs.shape[1]in (2,3) and pairs.shape[2]==3 and len(pairs)>0,'Use two or three absolute XYZ points per link')
    ct,org,cover=data
    ensure(cover is None or cover.all(),'Provide a continuous measured CT window')
    net=models(device)
    predicted=fitted(ct,pairs,org,net)
    dest=outdir(out);rows=[]
    for i,path in enumerate(predicted['selected']):
        score=float(predicted['selected_score'][i])
        spread=predicted['selected_spread'][i]
        j=int(np.argmax(spread[1:-1]))+1
        room=np.minimum(path-org,np.array(ct.shape[::-1])-1-(path-org))
        note=dict(index=i,score=score,first_score=float(predicted['coarse_score'][i]),review_xyz=path[j].tolist(),
                   review_index=j,spread=float(spread[j]),mean_spread=float(np.delete(spread,np.arange(0,len(spread),32)).mean()),edge=bool(room.min()<47),
                   clipped=bool(predicted['selected_clipped'][i]or predicted['coarse_clipped'][i]),
                   length=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()))
        if pairs.shape[1]==2:
            start,end=pairs[i]
            norm=float(np.linalg.norm(end-start))
            count=max(3,int(round(norm))+1)
            note['center_plane']=dict(point=(start+(end-start)*((count//2)/(count-1))).tolist(),normal=((end-start)/norm).tolist())
        if space is not None:
            filename=dest/f'fiber-{i:04}.json'
            save(filename,wire(path*base_step,space))
            entry=read(filename)
            ensure(np.array_equal(np.asarray(entry['line_points'])[::32],pairs[i]*base_step),'Click did not survive export')
            note.update(vc3d=filename.name,sha=sha(filename))
        rows.append(note)
    p=dest/'paths.npz'
    with p.open('xb')as f:np.savez(f,**predicted)
    with np.load(p,allow_pickle=False)as z:
        ensure(all(np.array_equal(z[k],v)for k,v in predicted.items()),'Unexpected prediction after save')
    report=dict(links=rows,priority=compare(predicted['selected_score'],pairs)if pairs.shape[1]==2 else None,origin_xyz=list(map(int,org)),coordinate_space=space,
            review_order=sorted(range(len(rows)),key=lambda i:-rows[i]['mean_spread']),click_count=pairs.shape[1],
            base_step=base_step,paths_and_marks='absolute working-grid XYZ',vc3d_units='level-0 XYZ' if space is not None else None,
            digest=sha(p),units='native voxels',voxel_um=um,warning='Local geometric proposals for review. Score ranks alternatives with matched distances. It is not a probability or a layer label. Borders use replicated samples.')
    save(dest/'review.json',report);commit(dest,out)
    return dict(links=len(rows),clipped=sum(t['clipped']for t in rows),ranked=report['priority']is not None,vc3d=space is not None)
