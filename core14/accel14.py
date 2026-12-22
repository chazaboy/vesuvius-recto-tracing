"""Optional CUDA graph replay with fixed reader weights and shapes.
Do not change a captured model or call a runner concurrently.
"""
import torch,numpy as np
class Graph:
    def __init__(self,engine):
        self.net=engine.net;self.device=engine.device
        self.plans={}
        self.engine=engine
        self.pool=torch.cuda.graph_pool_handle()
    @torch.inference_mode()
    def capture(self,n):
        if n in self.plans:return
        a=torch.zeros((n,17,384,384),dtype=torch.float32,device=self.device)
        g=torch.cuda.CUDAGraph()
        def apply():
            with torch.autocast('cuda',dtype=torch.float16):
                return self.net._logits(a).float()
        s=torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for j in range(3):y=apply()
        torch.cuda.current_stream().wait_stream(s)
        del y
        with torch.cuda.graph(g,pool=self.pool,stream=s):
            b=apply()
        self.plans[n]=(g,a,b,s)
    @torch.inference_mode()
    def run(self,values):
        n=len(values)
        g,a,b,s=self.plans[n]
        x=np.stack(values)
        if tuple(x.shape)!=tuple(a.shape)or x.dtype!=np.float32 or not np.isfinite(x).all():raise ValueError('Bad input')
        a.copy_(torch.from_numpy(x))
        g.replay()
        y=b.cpu().numpy()
        if not np.isfinite(y).all():raise ValueError('Non-finite score field')
        return y
