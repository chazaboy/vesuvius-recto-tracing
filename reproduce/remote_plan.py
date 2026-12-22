"""Predeclared, support-only expansion of the strongest reviewed site and low controls."""
from pathlib import Path
import numpy as np, itertools
import atlas_access as source
from atlas_access import check,sha,read
def choices(active,sites,arms):
    seal=read(active/'sealed.json')
    check(sha(active/'config.json')==seal['config'],'Different active configuration')
    out=[];missing=[]
    for k,rows in sites.items():
        points=[]
        for arm in arms:
            loc=active/k/arm
            check(sha(loc/'timing.json')==seal['trials'][k+'/'+arm],'Timing mismatch')
            for r,meta in zip(rows,read(loc/'timing.json'),strict=True):
                path=loc/(str(r['id'])+'.json')
                check(r['id']==meta['id']and sha(path)==meta['hash'],'Site order or measurement changed')
                v=read(path)
                check(v['roll']==k and v['arm']==arm and sha(path.with_suffix('.npz'))==v['sha'],'Wrong active case')
                for j,p in enumerate(v['points']):
                    points.append(dict(uid=r['id'],arm=arm,name=f"{r['id']:03}-{j}-{arm}",idx=j,roll=k,
                         yx=[p['y'],p['x']],order=p['order'],xyz=p['xyz'],group=p['group'],stable=p['same'],
                         area=p['largest'],ontime=meta['t']<=60,record=meta['hash']))
        eligible=[s for s in points if s['group']!='low'and s['area']>0]
        rank=lambda p:(-p['area'],p['uid'],p['idx'],arms.index(p['arm']))
        high=min((s for s in eligible if s['arm']=='rc14'),default=None,key=rank)
        alternative=min((s for s in eligible if s['arm']!='rc14'),default=None,key=rank)
        low=next((s for s in points if s['arm']=='rc14'and s['group']=='low'),None)
        if high:out.append(dict(high,role='primary'))
        else:missing.append(k)
        if low:out.append(dict(low,role='low'))
        if alternative and (not high or (alternative['area']>high['area']and np.linalg.norm(
                 np.asarray(alternative['xyz'])-high['xyz'])>52)):
            out.append(dict(alternative,role='other'))
    return dict(todo=out,missing=missing,seal=sha(active/'sealed.json'))
def nearby(root,r,t,wide=False):
    grid,valid=source.grid(root,r)
    from scipy.ndimage import map_coordinates
    yx=np.array(valid.shape)//2+(np.array(t['yx'])-192)*.5
    pos=(yx+np.array([[0,0],[0,1],[0,-1],[1,0],[-1,0]])).T
    def sample(x):return map_coordinates(x.astype('f8'),pos,order=1,prefilter=False)
    check(np.min(sample(valid))>.999999,'Invalid guide')
    c,x,x0,y,y0=np.stack(list(map(sample,np.moveaxis(grid,-1,0))),-1)
    check(np.linalg.norm(c-t['xyz'])<.002,'Shifted physical center')
    a=x-x0;a/=np.linalg.norm(a)
    z=np.cross(a,y-y0)
    check(np.linalg.norm(z)>.1,'Invalid normal')
    z/=np.linalg.norm(z)
    basis=np.stack((a,np.cross(z,a),z)).round(7)
    shape=read(root/'surfaces'/r['key']/'meta.json')['volume_shape_zyx'][::-1]
    half=np.array([640,640,260]if wide else[300,300,152])
    radius=int(np.ceil((np.linalg.norm(half)+112)/128))+1
    cells=(c//128).astype(int)+np.array(list(itertools.product(range(-radius,radius+1),repeat=3)))
    ok=(cells>=0).all(1)&(cells*128<shape).all(1)
    projection=np.abs((cells*128+64-c)@basis.T)
    ok&=(projection<half+64*abs(basis).sum(1)).all(1)
    blocks=sorted('/'.join(map(str,b[::-1]))for b in cells[ok])
    return dict(yx=yx.tolist(),xyz=c.tolist(),frame=basis.tolist(),half=half.tolist(),blocks=blocks)
