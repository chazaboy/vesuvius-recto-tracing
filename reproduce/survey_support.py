"""Support routines shared by all arms of the end-to-end local first read."""
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage as nd
from scipy.spatial import cKDTree
import hashlib,time,itertools
import paired_surfaces as pair
from paired_surfaces import w,torch,np,lock,read,sha,require
import atlas_access as source
import sheet,rectify,ct_contrast,seam_choice,read_hook,read_hook13,sixreader
from mask_normalize import normalize
from fiveviews import FiveViews
from faster import Engine
from reader.frozen_reader import ReaderV3
clock=time.perf_counter
arms=['rc11','rc12','rc13','rc14','D6_v2','D3o']
def wmap():
    a=torch.hann_window(384,periodic=False,dtype=torch.float32)
    w=torch.outer(a,a);w/=w.max()
    return w.clamp_min(.001).numpy()
def invoke(arm,pixels,mask,five):
    if arm=='rc11':return five(pixels,mask),{}
    if arm=='rc12':return read_hook.predict(arm,pixels,mask,five),{}
    if arm=='D6_v2':return sixreader.predict(arm,pixels,mask,five),{}
    return read_hook13.predict(arm,pixels,mask,five)
legacy=SimpleNamespace(FiveViews=FiveViews,read_hook=read_hook,p=SimpleNamespace(old=SimpleNamespace(wmap=wmap)),invoke=invoke)
cat=SimpleNamespace(save=lock,read=read,sha=sha)
s=SimpleNamespace(rc12=seam_choice,rc11=ct_contrast,box=pair.CUBE)
def setup(a):
    import guidenet
    system,ctrl=pair.install(a)
    s.v4=system['v4'];s.v5=system['v5'];s.cfg=s.v5.configuration()
    s.features=s.v5;s.grow=w.sg.grow
    s.v4.predict_sections=system['sections']
    net=guidenet.load(pair.BASE/'core14/native-guide/guide-16000.npz',a.device)
    engines=system['model'],s.v5.fitted(),net
    reader=Engine(ReaderV3(a.reader,device=a.device),'fp16'if a.device=='cuda'else'fp32',4)
    return engines,reader,ctrl
def getcube(row,root):
    keys=sorted(row['blocks'])
    indices=np.array([list(map(int,q.split('/')))for q in keys],int)
    origin=indices.min(0);shape=indices.max(0)-origin+1
    # The secondary 300-voxel reconstruction sometimes has a diagonal bounding
    # box. The allocation is dense, but still sample only measured blocks.
    require(np.prod(shape)<=512 or (tuple(shape)in ((8,9,8),(9,9,8)) and len(keys)<=162),
            'Unexpected CT allocation')
    ct=np.zeros(tuple(shape*128),'u1')
    v=np.zeros(shape,bool)
    def fill(obj):
        key,pos=obj
        data=source.block(root,row,key)
        ct[tuple(slice(i*128,i*128+128)for i in pos)]=np.frombuffer(data,'u1').reshape((128,)*3)
        v[tuple(pos)]=True
    with ThreadPoolExecutor(max_workers=3)as e:list(e.map(fill,zip(keys,indices-origin)))
    require(v.sum()==len(keys),'Missing measurement')
    return ct,v,origin[::-1]*128
def render_now(row,root):
    from survey_local import local,layers
    t=clock()
    q,n,v=local(*source.grid(root,row))
    t1=clock()
    ct,support,offset=getcube(row,root)
    t2=clock()
    q=q.astype('f8')-offset
    lo=np.floor(q-12).astype('i4')[...,::-1]//128
    hi=(np.floor(q+12).astype('i4')[...,::-1]+1)//128
    v&=((lo>=0)&(hi<np.array(support.shape))).all(2)
    for side in itertools.product((False,True),repeat=3):
        v[v]=support[tuple(np.where(side,hi[v],lo[v]).T)]
    inside=nd.distance_transform_edt(np.pad(v,1))[1:-1,1:-1]>24
    a=np.zeros((25,384,384),'u1')
    if v.any():a[:,v]=np.maximum(layers(ct,q[v],n[v].astype('f8')),1)
    require(v.any()and inside.any(),'No usable interior on registered CT')
    return dict(ct=ct,measured=support,p=q,n=n,v=v,inside=inside,pixels=a,offset=offset),[t1-t,t2-t1,clock()-t2]
