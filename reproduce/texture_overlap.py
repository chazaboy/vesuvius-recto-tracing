"""Detect likely partial reuse between CT renderings, without ink masks or model access.

A diagnostic only. A negative match is never a certificate of independence.
Optional dependency opencv-python. Example inputs are listed in texture_files.json.
"""
from pathlib import Path
from collections import Counter
import argparse,itertools,json,hashlib,time
import numpy as np
import cv2 as cv
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
cv.setRNGSeed(102663)
sift=cv.SIFT_create(nfeatures=240,contrastThreshold=.035)
matcher=cv.BFMatcher(cv.NORM_L2)
def check(flag,note):
    if not flag:raise ValueError(note)
def read(p):return json.loads(p.read_bytes())
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
    b=(json.dumps(d,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    if not p.exists():
        with p.open('xb')as f:f.write(b)
    check(p.read_bytes()==b,'Different diagnostics')
def load(p,r):
    with np.load(p,allow_pickle=False)as z:
        ct=z['outer'][:,64:448,64:448]if 'outer'in z else z['ct']
    check(ct.shape==(21,384,384)and ct.dtype==np.uint8 and hashlib.sha256(ct.tobytes()).hexdigest()==r['digest'],'CT changed')
    return ct
def describe(ct,name,roll,source,query=False):
    v=ct[2:-2].any(0)
    core=cv.erode(v.astype('u1'),np.ones((25,25),'u1'),borderType=cv.BORDER_CONSTANT,borderValue=0)
    plane=np.mean(ct[4:17].astype('f4'),0)
    def norm(a,s):
        valid=cv.GaussianBlur(v.astype('f4'),(0,0),s)
        return cv.GaussianBlur(a*v,(0,0),s)/np.maximum(valid,1.e-6)
    hp=norm(plane,.85)-norm(plane,6.)
    std=float(np.std(hp[core>0]))if core.any()else 0.
    image=np.clip(128+hp*(49/max(std,.05)),0,255).astype('u1')
    image[~v]=128
    options=[]
    for sign in ((1,-1)if query else(1,)):
        k,d=sift.detectAndCompute(image[:,::sign].copy(),core[:,::sign].copy())
        points=np.array([x.pt for x in k],dtype='f4').reshape(-1,2)
        options.append(dict(xy=points,d=d,hp=hp[:,::sign],mask=core[:,::sign],flip=bool(sign<0)))
    return dict(name=name,roll=roll,history=source,data=options)

def aligned(a,b):
    if a['d']is None or b['d']is None or min(len(a['d']),len(b['d']))<6:return
    paired=matcher.knnMatch(a['d'],b['d'],k=2)
    use=[u for u,v in paired if u.distance<.75*v.distance]
    if len(use)<6:return
    use=sorted(use,key=lambda t:t.distance)
    chosen={};points=set()
    for u in use:
        xy=tuple(a['xy'][u.queryIdx].round(0));dest=tuple(b['xy'][u.trainIdx].round(0))
        if xy in points or dest in chosen:continue
        points.add(xy);chosen[dest]=u
    if len(chosen)<6:return
    x=a['xy'][[u.queryIdx for u in chosen.values()]]
    y=b['xy'][[u.trainIdx for u in chosen.values()]]
    mat,keep=cv.estimateAffine2D(x,y,method=cv.RANSAC,ransacReprojThreshold=3.,maxIters=2000,confidence=.998,refineIters=10)
    if mat is None:return
    s=np.linalg.svd(mat[:,:2],compute_uv=False)
    if s.min()<.7 or s.max()>1.40 or np.linalg.det(mat[:,:2])<=0:return
    err=np.linalg.norm(x@mat[:,:2].T+mat[:,2]-y,axis=1)
    good=(keep.ravel()>0)&(err<=3.)
    if good.sum()<6:return
    hull=cv.contourArea(cv.convexHull(x[good]))
    if hull<1000:return
    v=(cv.warpAffine(a['mask'].astype('f4'),mat,(384,384))>.9999)&(b['mask']>0)
    corr=0.
    if v.sum()>128:
        q=cv.warpAffine(a['hp'].copy(),mat,(384,384))[v]
        u=b['hp'][v]
        q-=q.mean();u-=u.mean()
        corr=float(q@u/max(1.e-8,np.linalg.norm(q)*np.linalg.norm(u)))
    return dict(inliers=int(good.sum()),hull=hull,pixels=int(v.sum()),corr=corr,flip=a['flip'],
         repeated=bool(v.sum()>=4096 and corr>.5),scale=s.tolist(),affine=mat.tolist())
def compare(a,b):
    cases=[aligned(t,b['data'][0])for t in a['data']]
    valid=[v for v in cases if v]
    if valid:
        val=max(valid,key=lambda q:(q['repeated'],q['inliers'],q['corr']))
        return dict(key=a['name'],prior=b['name'],**val)
def positive(ct,i):
    rng=np.random.default_rng(10811+i)
    angle=rng.uniform(10.,38.)*[-1,1][i%2]
    mat=cv.getRotationMatrix2D((192.,192.),angle,rng.uniform(.93,1.06))
    mat[:,:2]=mat[:,:2]@np.array([[1.,rng.uniform(-.05,.05)],[0.,1.]])
    mat[:,2]+=rng.uniform(28.,84.,2)*np.array([1.,(-1.)**(i//2)])
    shift=[0,-2,2][i%3]
    z=ct[np.clip(np.arange(21)+shift,0,20)]
    v=np.stack([cv.warpAffine(row,mat,(384,384))for row in z])
    new=v.astype('f4')*.93+4.+rng.normal(0.,2.5,size=v.shape).astype('f4')
    data=np.where(v>0,np.clip(new,1,255),0).astype('u1')
    return data[::(1 if (i//2)%2 else -1),:,::(1 if i%2 else -1)]
def run(index,files,out):
    t=time.perf_counter()
    doc=read(index)
    earlier=[];pending=[];controls=[];null=[]
    for name,r in doc.items():
        loc=files(name,r);ct=load(loc,r)
        v=int(ct[2:-2].any(0).sum())
        check(v==r['measured'],'Measured region changed')
        if not v:continue
        before=r['history']
        u=describe(ct,name,r['roll'],before,not before)
        if not before:pending.append(u);continue
        earlier.append(u)
        if v>125000 and sum(q['roll']==r['roll']for q in controls)<12:
            i=len(controls)
            data=describe(positive(ct,i),'shift-'+name,r['roll'],False,True)
            alert=compare(data,u)
            controls.append(dict(name=name,roll=r['roll'],match=alert))
    print('CT positive controls',len(controls),sum(bool(q['match']and q['match']['repeated'])for q in controls),flush=True)
    matches=[];counts=Counter()
    for j,u in enumerate(pending):
        for v in itertools.chain(earlier,pending[:j]):
            kind='cross_object'if u['roll']!=v['roll']else('past'if v['history']else'new')
            counts[kind]+=1
            result=compare(u,v)
            if result:matches.append(dict(kind=kind,**result))
        if j%8==0:print(j,len(matches),round(time.perf_counter()-t,1),flush=True)
    summary=dict(program=h(Path(__file__)),opencv=cv.__version__,inputs=h(index),
      comparisons=dict(counts),matches=matches,controls=controls,measured=dict(past=len(earlier),new=len(pending)),
      described={t['name']:len(t['data'][0]['xy'])for t in earlier+pending})
    write(out,summary)
    print(len(matches),dict(Counter(q['kind']for q in matches if q['repeated'])),dict(counts),round(time.perf_counter()-t,2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True,help='Directory containing NAME.npz files')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(Path(__file__).with_name('texture_files.json'),lambda n,r:a.root/(n+'.npz'),a.out)
