"""Conservative broad phase and triangle separating axes for local contact checks."""
import numpy as np
from scipy.spatial import cKDTree
from fair import quadvalid
def xyz_faces(a,q):
    y,x=np.nonzero(q)
    return np.stack((a[y,x],a[y,x+1],a[y+1,x+1],a[y+1,x]),axis=1),np.c_[y,x]
def separated(a,b,gap=0.):
    """Any separating axis with a gap is a certificate. Degenerate cases are conservative."""
    e=np.roll(a,-1,axis=1)-a;f=np.roll(b,-1,axis=1)-b
    p=np.cross(e[:,0],e[:,1]);q=np.cross(f[:,0],f[:,1])
    axes=[p,q]
    for i in range(3):
        axes.append(np.cross(p,e[:,i]));axes.append(np.cross(q,f[:,i]))
        for j in range(3):axes.append(np.cross(e[:,i],f[:,j]))
    axes=np.stack(axes,axis=1)
    ap=axes@a.transpose(0,2,1);bp=axes@b.transpose(0,2,1)
    distance=np.maximum(ap.min(2)-bp.max(2),bp.min(2)-ap.max(2))
    scale=np.linalg.norm(axes,axis=2)
    return ((scale>1.e-8)&(distance>(gap+1.e-6)*scale)).any(1)
def blocks(a,b,gap):
    potential=np.ones(len(a),bool)
    for i in [[0,1,2],[0,2,3]]:
        for j in [[0,1,2],[0,2,3]]:
            idx=np.where(potential)[0]
            if not len(idx):break
            potential[idx]=separated(a[idx][:,i],b[idx][:,j],gap)
    return ~potential
class Faces:
    def __init__(self,b,uv):
        self.b=b;self.uv=uv
        self.mid=b.mean(1)
        self.r=np.linalg.norm(b-self.mid[:,None],axis=2).max(1)
        self.lo=b.min(1);self.hi=b.max(1)
        self.groups=[]
        prev=-1
        for upper in (20,35,80,250,np.inf):
            idx=np.flatnonzero((self.r>prev)&(self.r<=upper))
            if len(idx):self.groups.append((float(self.r[idx].max()),idx,cKDTree(self.mid[idx])))
            prev=upper
    def collide(self,a,uv,gap=2.,same=False):
        hit=np.zeros(len(a),bool)
        if len(a)==0 or not self.groups:return hit
        c=a.mean(1);r=np.linalg.norm(a-c[:,None],axis=2).max(1)
        lo=a.min(1);hi=a.max(1)
        for maxrad,keys,tree in self.groups:
            for start in range(0,len(a),1024):
                sl=slice(start,start+1024)
                lists=tree.query_ball_point(c[sl],r[sl]+maxrad+gap+1e-5)
                n=np.fromiter(map(len,lists),int)
                if not n.sum():continue
                ii=np.repeat(np.arange(start,start+len(lists)),n)
                jj=keys[np.asarray([j for g in lists for j in g],int)]
                keep=((lo[ii]<=self.hi[jj]+gap)&(hi[ii]>=self.lo[jj]-gap)).all(1)&~hit[ii]
                if same:keep&=(np.abs(uv[ii]-self.uv[jj]).max(1)>1)
                i,j=ii[keep],jj[keep]
                for k in range(0,len(i),2000):
                    s=slice(k,k+2000)
                    test=blocks(a[i[s]],self.b[j[s]],gap)
                    hit[i[s][test]]=True
        return hit
def reject_contacts(b,v,added,gap=2.):
    """Mark vertices on a new face that lacks certified separation from a nonadjacent face."""
    allq=quadvalid(v|added)
    new=allq&~quadvalid(v)
    faces,uv=xyz_faces(b,new)
    bad=np.zeros_like(v)
    if not len(faces):return bad,0
    index=Faces(*xyz_faces(b,allq))
    contacts=index.collide(faces,uv,gap=gap,same=True)
    for dy in (0,1):
        for dx in (0,1):
            y,x=uv[contacts].T
            bad[y+dy,x+dx]=True
    return bad&added,int(contacts.sum())
