"""A compact volumetric segmentation prior with independent fiber inputs.
The geometry network never consumes v5 scores or the four anchors.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
def stage(a,b):
    return nn.Sequential(nn.Conv3d(a,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU(),
                         nn.Conv3d(b,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU())
class Sheet(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=stage(3,12)
        self.down=stage(12,24)
        self.deep=stage(24,32)
        self.bottom=stage(32,48)
        self.third=stage(80,32)
        self.second=stage(56,24)
        self.read=stage(36,12)
        self.out=nn.Conv3d(12,3,1)
    def forward(self,x):
        def down(a):return F.avg_pool3d(a,2)
        def up(a,b):return torch.cat([F.interpolate(a,scale_factor=2,mode='nearest'),b],dim=1)
        a=self.first(x)
        b=self.down(down(a))
        c=self.deep(down(b))
        c2=self.third(up(self.bottom(down(c)),c))
        b2=self.second(up(c2,b))
        return self.out(self.read(up(b2,a)))
def make(ct,f):
    assert ct.dtype==np.uint8 and ct.ndim==3
    a=np.zeros((3,*ct.shape),dtype=np.uint8)
    a[0]=ct
    if f is not None:a[1:]=f
    return a
def clean(x):
    return torch.cat([(x[:,:1]-128)/48,x[:,1:]/127.5],1).contiguous(memory_format=torch.channels_last_3d)
def load(path):
    m=Sheet()
    with np.load(path,allow_pickle=False)as z:m.load_state_dict({k:torch.from_numpy(z[k])for k in z.files})
    return m.eval().requires_grad_(False).to('cuda',memory_format=torch.channels_last_3d)
@torch.inference_mode()
def dense(m,ct,f):
    a=torch.as_tensor(make(ct,f),device='cuda')[None].float()
    if any(d%8 for d in ct.shape):raise ValueError('Tile must be divisible by 8')
    with torch.autocast('cuda',dtype=torch.bfloat16):res=m(clean(a))
    return res[0].float().sigmoid().cpu().numpy()
