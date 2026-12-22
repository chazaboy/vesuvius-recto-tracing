"""Fast path for the frozen Reader V3. Keep all selected raw outputs available."""
import numpy as np
import torch
from reader.trial_reader import TrialReader
from mask_normalize import normalize

class Engine:
    def __init__(self,reader,mode='fp16',batch=2):
        assert mode in ('fp16','fp32','serial')
        self.base=reader;self.mode=mode;self.batch=batch
        self.device=reader.device
        self.net=TrialReader.__new__(TrialReader)
        self.net.device=self.device
        self.net.w={k:(v.contiguous(memory_format=torch.channels_last_3d)if v.ndim==5 else
          v.contiguous(memory_format=torch.channels_last)if v.ndim==4 else v)for k,v in reader.w.items()}
    @torch.inference_mode()
    def run(self,vals):
        if self.mode=='serial':return np.stack([self.base.forward_normalized(v)for v in vals])
        pred=[]
        for start in range(0,len(vals),self.batch):
            b=np.stack(vals[start:start+self.batch])
            if b.ndim!=4 or b.dtype!=np.float32 or b.shape[1:]!=(17,384,384)or not np.isfinite(b).all():raise ValueError('Expected normalized CT')
            z=torch.from_numpy(b).to(self.device)
            with torch.autocast('cuda',dtype=torch.float16,enabled=self.mode=='fp16'):
                pred.append(self.net._logits(z).float())
        a=torch.cat(pred).cpu().numpy()
        if not np.isfinite(a).all():raise ValueError('Non-finite Reader scores')
        return a
    def pairs(self,x,valid,arm):
        if not valid.any():return np.zeros((2,2,*valid.shape),'f4')
        if arm not in ('base','turn','dual','three'):raise ValueError(arm)
        z=len(x)//2
        base=normalize(np.where(valid[None],np.maximum(x[z-8:z+9],1),np.uint8(0)))
        vals=[base,base[::-1]];rots=[]
        for step in {'base':[],'turn':[-1,1],'dual':[0],'three':[-1,1]}[arm]:
            crop=x[z-8+step:z+9+step]
            stack=np.where(valid[None],np.maximum(crop,1),np.uint8(0))
            if arm!='three':stack=np.ascontiguousarray(np.rot90(stack,1,(1,2)))
            a=normalize(stack)
            vals.extend([a,a[::-1]])
        result=self.run(vals)
        c=result[:2]
        t=c if len(result)==2 else result[2:].reshape(-1,2,*valid.shape).mean(0)
        if arm in ('dual','turn'):t=np.rot90(t,-1,(1,2))
        a=np.stack([c,t]);a[:,:,~valid]=0
        return a
    def weighted(self,a,valid,w):
        from lookup import scores
        if not valid.any():return np.zeros((2,*valid.shape),'f4'),0
        if w==1.:
            z=len(a)//2;seq=[]
            for d in [-1,1]:
                b=np.where(valid[None],np.maximum(a[z-8+d:z+9+d],1),np.uint8(0))
                x=normalize(np.ascontiguousarray(np.rot90(b,1,(1,2))))
                seq.extend([x,x[::-1]])
            t=self.run(seq).reshape(2,2,*valid.shape).mean(0)
            y=np.rot90(t,-1,(1,2))
            y[:,~valid]=0
            return y,4
        p,t=self.pairs(a,valid,'turn'if w else'base')
        return scores(p,t,w),6 if w else 2
