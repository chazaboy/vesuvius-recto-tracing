"""Fixed local re-unrolling routines from the previous RC14 trial."""

from survey_support import *

def direction(fields):
    """Check both depth orders independently. Preserve the shuffled counterexample."""
    if fields.ndim!=4 or fields.shape[:2]!=(5,2) or fields.dtype!=np.uint8:
        raise ValueError('Byte predictions required for five conditions and two orders')
    return ((fields[:4]>=128)&(fields[:4,::-1]<128)).all(0)&(fields[4]<128)

def local(g,v,center=None,size=384):
    cy,cx=np.array(v.shape)//2 if center is None else center
    r=size//2
    y,x=np.mgrid[-r-2:r+2,-r-2:r+2].astype('f4')*.5
    uv=np.stack([y+cy,x+cx])
    ok=nd.map_coordinates(v.astype('f4'),uv,order=1,prefilter=False)==1.
    base=np.stack([nd.map_coordinates(z,uv,order=1,prefilter=False)for z in np.moveaxis(g,-1,0)],-1)
    u=(base[2:-2,4:]-base[2:-2,:-4])*.25
    w=(base[4:,2:-2]-base[:-4,2:-2])*.25
    n=np.cross(u,w);area=np.linalg.norm(n,axis=-1)
    lengths=[np.linalg.norm(t,axis=-1)for t in [u,w]]
    valid=(nd.minimum_filter(ok,5)[2:-2,2:-2]&(area>.45)&(area<1.7)
        &(np.minimum(*lengths)>.57)&(np.maximum(*lengths)<1.52))
    n/=np.maximum(area[...,None],1.e-5)
    q=base[2:-2,2:-2].copy();q[~valid]=-1
    return q,n,valid

def has_corners(p,m):
    # Lower and upper interpolation neighbors must both be measured along each axis.
    q=p.reshape(-1,3)[:,::-1]
    low=np.floor(q).astype(int)//128
    hi=(np.floor(q).astype(int)+1)//128
    if not ((low>=0).all()and(hi<np.array(m.shape)).all()):return False
    if not m[tuple(low.T)].all():return False
    take=(low!=hi).any(1)
    if not take.any():return True
    a,b=low[take],hi[take]
    return all(m[tuple(np.where(j,b,a).T)].all() for j in itertools.product((False,True),repeat=3))

def layers(ct,q,n):
    def plane(i):
        loc=(q+n*i)[:,::-1].T
        return nd.map_coordinates(ct,loc,order=1,mode='constant',prefilter=False)
    with ThreadPoolExecutor(max_workers=4)as ex:return np.stack(list(ex.map(plane,range(-12,13))))

def targets(fields,inside,weight):
    strict=direction(fields)&inside
    # Use the less favorable of the two flanks for evidence, and a weighted
    # average only to prioritize review. Scores stay separate by depth order.
    consensus=np.minimum.reduce(fields[:4]).astype('f4')/255
    veto=np.maximum(fields[:4,::-1].max(0),fields[4]).astype('f4')/255
    rank=(fields[0].astype('f4')*(1-weight)+fields[1:3].mean(0)*weight)/255
    priority=(.55*consensus+.45*rank)*(1-veto*.65)
    score=priority.max(0)
    density=nd.uniform_filter(inside.astype('f4')*score,13)
    smooth=.6*score+.4*density
    points=[];available=inside.copy()
    yy,xx=np.indices(inside.shape)
    def next_point(group,subset):
        take=subset&available
        if not take.any():return
        j,i=map(int,np.unravel_index(np.where(take,smooth,-np.inf).argmax(),smooth.shape))
        o=int(priority[:,j,i].argmax())
        points.append(dict(y=j,x=i,group=group,priority=float(smooth[j,i]),order=o,high=int(strict[:,j,i].any())))
        available[(yy-j)**2+(xx-i)**2<=52**2]=False
    for k in range(2):next_point('strict',strict.any(0))
    if len(points)<2:next_point('partial',((fields[0]>=128)&(fields[0,::-1]<128)).any(0))
    next_point('low',fields[0].max(0)<128)
    return points,strict,rank

def frame_xyz(a,y,x,axis):
    # No seed lies in the 17x17 core. The guides use eight distinct sites.
    l=np.arange(-21,22,14)
    b=(y-10,x+l)if axis==0 else (y+l,x+10)
    if not a['v'][b].all():return None
    return a['p'][b]

def measured(a,marks):
    try:g,n=sheet.directions(a['ct'],marks)
    except ValueError:return False
    # Every trilinear sample under the new or the reference guide must be measured.
    coords=rectify.densify(g)[...,None,:]+np.arange(-35,36)[:,None]*n
    return has_corners(coords,a['measured'])

def cross(grid,origin,normal):
    # Intersect actual triangles with the native normal rays. Reject folds and
    # multiple hits instead of projecting to the nearest competing vertex.
    a,b,c,d=grid[:-1,:-1],grid[1:,:-1],grid[:-1,1:],grid[1:,1:]
    faces=np.stack([np.stack(q,-2)for q in ((a,b,c),(b,c,d))]).reshape(-1,3,3)
    faces=faces[np.isfinite(faces).all((1,2))]
    empty=np.full(len(origin),np.nan)
    if not len(faces):return empty,np.zeros_like(origin)
    mid=faces.mean(1)
    radius=np.linalg.norm(faces-mid[:,None],axis=-1).max(1)
    indices=cKDTree(mid).query_ball_point(origin,12+radius.max())
    rows=np.repeat(np.arange(len(origin)),[len(q)for q in indices])
    ids=np.concatenate(indices).astype(int)
    use=np.linalg.norm(origin[rows]-mid[ids],axis=-1)<=12+radius[ids]
    rows=rows[use];ids=ids[use];tri=faces[ids]
    u,v=tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
    p=origin[rows]-tri[:,0]
    dot=lambda a,b:(a*b).sum(-1)
    h=np.cross(normal[rows],v);q=np.cross(p,u)
    det=dot(h,u);den=np.where(abs(det)>1.e-8,det,1.)
    a,b,t=dot(h,p)/den,dot(q,normal[rows])/den,dot(q,v)/den
    take=(abs(det)>1.e-8)&(a>=-1.e-6)&(b>=-1.e-6)&(a+b<=1.000001)&(abs(t)<=12)
    low=np.full_like(empty,np.inf);high=np.full_like(empty,-np.inf)
    np.minimum.at(low,rows[take],t[take]);np.maximum.at(high,rows[take],t[take])
    ok=np.isfinite(low)&(high-low<.04)
    norm=np.cross(u,v)
    norm/=np.maximum(1.e-8,np.linalg.norm(norm,axis=-1,keepdims=True))
    norm*=np.sign(dot(norm,normal[rows]))[:,None]
    n=np.zeros_like(origin)
    np.add.at(n,rows[take],norm[take])
    n/=np.maximum(1.e-8,np.linalg.norm(n,axis=-1,keepdims=True))
    return np.where(ok,low,np.nan),n

def retile(a,points,trace,axis):
    payload=a['pixels'].copy()
    valid=a['v'];inner=a['inside']
    change=np.zeros_like(valid);comp=np.zeros_like(valid)
    good=np.zeros_like(valid);hit=np.zeros_like(valid)
    core=np.zeros_like(valid)
    dist=np.full(valid.shape,np.nan,dtype='f4')
    normals=np.zeros((*valid.shape,3),'f4')
    entries=[]
    y,x=np.mgrid[-16:17,-16:17]
    for pt in points:
        j,i=pt['y'],pt['x']
        site=(y+j,x+i)
        core[site]=(abs(y)<=8)&(abs(x)<=8)
        marks=frame_xyz(a,j,i,axis)
        if marks is None or not measured(a,marks):
            entries.append(dict(status='missing'));continue
        mesh=trace(a['ct'],marks)
        # Ray-triangle intersections determine both displacement and the CT normal.
        q=a['p'][site];n=a['n'][site].astype(float)
        offset,nt=cross(mesh,q.reshape(-1,3),n.reshape(-1,3))
        offset=offset.reshape(y.shape);nt=nt.reshape(q.shape)
        usable=valid[site]&np.isfinite(offset)
        agree=(nt*n).sum(-1)
        ok=usable&(abs(offset)<=4.)&(agree>=.7)
        source=q[ok]+offset[ok,None]*n[ok]
        norms=nt[ok]
        if not has_corners(source[:,None]+np.arange(-12,13)[None,:,None]*norms[:,None],a['measured']):
            entries.append(dict(status='missing render'));continue
        b=(site[0][ok],site[1][ok])
        new=np.maximum(layers(a['ct'],source,norms),1)
        change[b]=(new[4:21]!=payload[(slice(4,21),*b)]).any(0)
        payload[(slice(None),*b)]=new
        normals[b]=norms
        dist[site]=offset
        good[site]=ok;hit[site]=usable;comp[site]=usable&(abs(offset)>8.)
        entries.append(dict(status='computed',marks=(marks+a['offset']).tolist(),shape=list(mesh.shape),nodes=int(np.isfinite(mesh).all(-1).sum()),center=bool(ok[16,16])))
    assess=core&inner
    return dict(pixels=payload,good=good&assess&change,far=comp&assess,covered=hit&assess,core=assess,change=change,dist=dist,normals=normals),entries

def batch(engine,tiles):
    # Four spatial flips exactly as in the previous first-read surveys.
    groups=[np.stack(tiles)]
    for a in [(2,),(3,),(2,3)]:groups.append(np.flip(groups[0],axis=a))
    o=engine.run(np.concatenate(groups))
    p,q,r,z=np.split(o,4)
    return (p+q[:,::-1]+r[:,:,::-1]+z[:,::-1,::-1])*.25

def predict(arm,engine,a,v,w):
    if arm=='v5':arm='rc14'
    if not v.any():raise ValueError('No measured region')
    if arm not in arms:raise ValueError('Unknown reader')
    calls=[]
    fn=lambda vals:(calls.append(len(vals))or batch(engine,vals))
    if arm!='rc14':
        five=legacy.FiveViews(fn,legacy.p.old.wmap())
        if arm=='D3o':o=legacy.read_hook.predict('d3o',a,v,five)
        else:o,_=legacy.invoke(arm,a,v,five)
        assert not o[:,:,~v].any()and o.shape==(5,2,*v.shape)
        return o,4*sum(calls)
    # Both directions are retained. No score of the opposite direction
    # may substitute for a weak score in the proposed order.
    normalized={}
    for d in [0,-1,1]:
        x=np.where(v[None],np.maximum(a[4+d:21+d],1),np.uint8(0))
        normalized[d]=normalize(x)
    rows=[];shuffle=np.random.default_rng(358).permutation(17)
    for d,turn,perm in [(0,False,False),(-1,w>0,False),(1,w>0,False),(0,True,False),(0,False,True)]:
        p=normalized[d]
        if turn:p=np.rot90(p,1,(1,2))
        both=[p[::-1],p]
        if perm:both=[x[shuffle]for x in both]
        result=fn(both)
        if turn:result=np.rot90(result,-1,(1,2))
        rows.append((np.clip(result,0,1)*255).astype('u1'))
    fields=np.stack(rows)
    fields[:,:,~v]=0
    return fields,4*sum(calls)

def legacy_trace(arm,ct,rail,models):
    # RC11's fixed crop checks assume 256^3. Center and preserve physical units.
    lo=np.floor(rail.mean(0)).astype(int)-128
    hi=lo+256
    a=np.maximum(lo,0);b=np.minimum(hi,ct.shape[::-1])
    def box(q,r):return tuple(slice(i,j)for i,j in zip(q[::-1],r[::-1]))
    local=np.zeros((256,)*3,'u1')
    local[box(a-lo,b-lo)]=ct[box(a,b)]
    d4,d5,_=models
    profile,base,_,normal=s.grow(local,rail-lo,24,2,comparisons=True)
    slab,tracks=s.features.trace_inputs(local,profile,base,normal,24,2)
    prior,seed,valid=s.v5.context_arrays(slab,tracks)
    p=s.v5.potential(d5,slab,tracks,s.cfg.ensemble)
    h=s.v5.decode(p,prior,seed,valid,s.cfg)
    first=s.v4.mesh_from_offsets(local,base,normal,h)
    if arm in ('D3o','D6_v2'):return first+lo
    cfg=s.v4.config()
    c,links=s.v4.predict_sections(d4,slab,tracks,reflect=cfg.reflect)
    c,links=c[...,10:-10,:],links[...,10:-10,:]
    if arm=='rc13':
        pooled=s.v5.decode((p+c)*.5,prior,seed,valid,s.cfg)
        return s.v4.mesh_from_offsets(local,base,normal,pooled)+lo
    other=s.v4.offsets(c,links,seed,valid,cfg)
    b=s.v4.mesh_from_offsets(local,base,normal,other)
    visible=np.isfinite(first+b).all(-1)
    conflict=visible&(abs(h-other)>4.)
    conflict[len(base)//2]=False
    def rays(x):
        ok=np.all((x>=0)&(x<255),axis=-1)
        return nd.map_coordinates(local,np.moveaxis(x[...,::-1],-1,0),order=1,output='u1',prefilter=False),ok
    if arm=='rc12':
        vote=s.rc12.choose(rays,np.stack([first,b],axis=2),visible)
        return np.where((conflict&(vote>.4))[...,None],b,first)+lo
    assert arm=='rc11'
    result=first.copy()
    for y,x in np.argwhere(conflict):
        centers=np.array([first[y,x],b[y,x]])
        if centers.min()<10 or centers.max()>=245:continue
        cubes,support=rays(centers[:,None,None,None,:]+s.box)
        if support.all()and s.rc11.choose(*[s.rc11.measure(cube)for cube in cubes])==1:result[y,x]=b[y,x]
    return result+lo

def trace(arm,ct,rail,models):
    if arm=='v5':arm='D3o'
    if arm=='rc14':return sheet.trace(ct,rail,models[2],cost=16.)
    return legacy_trace(arm,ct,rail,models)

def n(x):return int(np.count_nonzero(x))

def big(mask):
    ids,m=nd.label(mask,np.ones((3,3),'u1'))
    return int(np.bincount(ids.ravel())[1:].max(initial=0))

def verify(row,arm,models,reader,path,signatures,w):
    tick=clock()
    a,prep=render_now(row,signatures)
    main,num=predict(arm,reader,a['pixels'],a['v'],w)
    pts,strict,priority=targets(main,a['inside'],w)
    start=clock()
    # Both passes start independently and see the original guide marks only.
    pack=dict(fields=main,raw=hashlib.sha256(a['pixels'].tobytes()).hexdigest())
    axes=[];history=[];cost=[];orig=a['inside']
    for axis in [0,1]:
        t0=clock()
        b,meta=retile(a,pts,lambda ct,marks:trace(arm,ct,marks,models),axis)
        t1=clock()
        if b['good'].any():
            second,times=predict(arm,reader,b['pixels'],a['v'],w)
            num+=times
        else:second=np.zeros_like(main)
        step=direction(second)&b['good']
        history.append(dict(d=step,verified=b['good'],far=b['far'],available=b['covered']))
        axes.append(meta)
        if axis==0:
            site=np.flatnonzero(b['core'])
            pack['at']=site.astype('i4')
        else:assert np.array_equal(site,np.flatnonzero(b['core']))
        pack[f'f{axis}']=second.reshape(5,2,-1)[:,:,site]
        for key in ['dist','good','far','change','covered']:
            pack[f'{key}{axis}']=b[key].ravel()[site]
        pack[f'n{axis}']=b['normals'].reshape(-1,3)[site]
        cost.append([t1-t0,clock()-t1])
    x,y=history
    both=x['verified']&y['verified']
    shift=x['far']|y['far']
    same=(strict&x['d']&y['d']).any(0)
    opposite=(strict&(x['d'][::-1]|y['d'][::-1])).any(0)
    recovered=((~strict.any(0))&(x['d']&y['d']).any(0))
    assert not (same&opposite).any() and not (same&~both).any()
    def stats(t):
        sl=np.s_[t['y']-8:t['y']+9,t['x']-8:t['x']+9]
        return dict(t,strict=n(strict[:,sl[0],sl[1]]),both=n(both[sl]),far=n(shift[sl]),same=n(same[sl]),recovered=n(recovered[sl]),opposite=n(opposite[sl]),largest=big(same[sl]),xyz=(a['p'][t['y'],t['x']]+a['offset']).tolist())
    stats_pts=[stats(t)for t in pts]
    data=dict(arm=arm,id=row['id'],key=row['key'],roll=row['roll'],budget=60,weight=w,warm=False,io=prep,initial_s=start-tick-sum(prep),seconds=cost,
            calls=num,valid=n(a['v']),inside=n(orig),high=n((main[0].max(0)>=128)&orig),strict=n(strict),focus=len(site),tried=n(strict&b['core']),both=n(both),far=n(shift),both_supported=n(x['available']&y['available']),same=n(same),opposite=n(opposite),recovered=n(recovered),big=big(same),points=stats_pts,origins=axes,raw=pack['raw'])
    assert sum(q['same']for q in stats_pts)==data['same']
    with path.open('xb')as f:np.savez(f,**pack)
    with np.load(path,allow_pickle=False)as z:
        for k,v in pack.items():assert np.array_equal(z[k],v,equal_nan=True)if k!='raw'else z[k]==v
    data['sha']=cat.sha(path)
    receipt=path.with_suffix('.json')
    cat.save(receipt,data)
    h=cat.sha(receipt)
    assert cat.read(receipt)==data
    return data,h
