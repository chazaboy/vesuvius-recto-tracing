"""Load a pinned 7.91 um fiber checkpoint with the public residual network definition."""
from pathlib import Path
import sys,time,json,hashlib
D=Path(__file__).resolve().parent
F=D/'fiber'

import torch,numpy as np
from torch import nn
from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet as Network
def config():
    c=json.loads((F/'plans.json').read_bytes())['configurations']['3d_fullres']
    assert c['normalization_schemes']==['ZScoreNormalization'] and not any(c['use_mask_for_norm'])
    k=c['architecture']['arch_kwargs']
    k.update(conv_op=nn.Conv3d,norm_op=nn.InstanceNorm3d,nonlin=nn.LeakyReLU)
    return k,c['patch_size']
def loadnet():
    k,patch=config()
    q=F/'checkpoint_final.pth'
    with torch.serialization.safe_globals([np._core.multiarray.scalar,np.dtype,np.dtypes.Float64DType,np.dtypes.Float32DType]):
        ck=torch.load(q,map_location='cpu',mmap=True,weights_only=True)
    pars=ck['network_weights']
    print(ck['trainer_name'],ck['init_args'].get('configuration'),patch,len(pars),flush=True)
    with torch.device('meta'):
        network=Network(input_channels=1,num_classes=4,deep_supervision=False,**k)
    network.load_state_dict(pars,assign=True,strict=True)
    return network.eval().requires_grad_(False).to(device='cuda',dtype=torch.float16,memory_format=torch.channels_last_3d)
@torch.inference_mode()
def planes(model,ct):
    from contextlib import nullcontext
    assert ct.ndim==3 and ct.dtype==np.uint8 and ct.shape==(256,256,256)
    x=torch.tensor(ct,device='cuda',dtype=torch.float32)
    x=(x-x.mean())/x.std(unbiased=False).clamp_min(1.e-6)
    x=x[None,None].to(dtype=torch.float16,memory_format=torch.channels_last_3d)
    views=[]
    for start in [0,32]:
        y=model(x[...,start:start+224].contiguous(memory_format=torch.channels_last_3d))
        views.append(y[0].float())
    # Fuse overlapping logits by patch-centre distance, never mix XY or Z axes.
    logits=views[0].new_zeros((4,*ct.shape))
    w=logits.new_zeros((ct.shape[-1],))
    k=torch.exp(-.5*((torch.arange(224,device='cuda')-111.5)/28)**2)
    for start,v in zip([0,32],views):
        logits[...,start:start+224]+=v*k
        w[start:start+224]+=k
    probs=(logits/w).softmax(0)
    assert torch.isfinite(probs).all()
    return ((probs[1:3]+probs[3:])*255).round().to(torch.uint8).cpu().numpy()
