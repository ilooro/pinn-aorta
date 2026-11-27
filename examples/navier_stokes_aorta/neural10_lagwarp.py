"""Neural characteristic-map initialization and local inlet delay for moving jet structures."""
import numpy as np
from scipy.spatial import cKDTree
import torch

from . import neural10_deform as deform


class MaterialFlow(deform.DeformFlow):
    def __init__(self,cfg,st):
        super().__init__(cfg,st)
        self.register_buffer("delay",torch.zeros(self.coarse.size,1))

    def decode(self,f,t):
        left,right,s=self.temporal.segment(t.double())
        j=left.argmax(1)
        a=s.float()[:,None]
        motion=self.motions(f,j)
        x,d=f["x"],f["depth"]
        # Travel in a curved pair of maps. Their local inverse-consistency
        # gives the end-point warp; the query always uses the original wall gate.
        move_l=motion[:,1]
        move_r=motion[:,0]
        if self.config.get("inverse",False):
            for _ in range(2):
                ci,cw=self.coarse(x+a*move_l)
                move_l=-self.motions(dict(ci=ci,cw=cw),j)[:,0]
                ci,cw=self.coarse(x+(1-a)*move_r)
                move_r=-self.motions(dict(ci=ci,cw=cw),j)[:,1]
        l=self.ud(x+a*move_l,d,j)
        r=self.ud(x+(1-a)*move_r,d,j+1)
        tau=self._combine(self.delay,f["ci"],f["cw"])[:,0].double()
        anchors=self.temporal.anchors
        def waveform(t):
            q,_=self.temporal.signal(t-tau)
            return q*abs(q)
        y0,y1,yt=waveform(anchors[j]),waveform(anchors[j+1]),waveform(t.double())
        den=y1-y0
        scale=(den.square()/(den.square()+.06**2))
        warped=(s+scale*((yt-y0)*den/(den.square()+1e-14)-s)).clamp(-.15,1.15).float()
        w=torch.lerp(a,warped[:,None],self.config.get("delay_mix",0.))
        q,_=self.temporal.signal(t)
        qa,_=self.temporal.signal(anchors)
        qlin=(1-s)*qa[j]+s*qa[j+1]
        gain=(1+self.config["gain"]*(q/qlin-1)).float()
        u=torch.lerp(l,r,w)*gain[:,None]
        curve=self.temporal.curvature(t)
        fix=(curve[:,:,None]*self._combine(self.rescale,f["ci"],f["cw"])).sum(1)
        u=u+f["g"][:,None]*(self.config["max_delta"]*torch.tanh(fix))
        _,wp=self.temporal(t)
        p=(wp*f["m"][:,:,3]).sum(1)+(curve*f["b"][:,:,3]).sum(1)
        return torch.cat((u,p[:,None]),1)

    def save(self,path):
        tmp=path.with_suffix(".tmp")
        torch.save(dict(kind="neural10_material",config=self.config,state=self.state_dict()),tmp)
        tmp.replace(path)


def load_model(path,device="cpu"):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck["kind"]!="neural10_material":
        raise ValueError("Expected material-map model")
    net=MaterialFlow(ck["config"],ck["state"])
    net.load_state_dict(ck["state"])
    return net.to(device).eval()


def initialize(net,xyz,values,depth,args):
    """Fit an initial coordinate chart using only known observations and the inlet law."""
    net.config.update(delay_mix=args.delay_mix,inverse=args.inverse)
    tree=cKDTree(xyz)
    g=net.coarse
    nodes=np.indices(g.shape).reshape(3,-1).T*g.spacing+g.origin.cpu().numpy()
    def near(x):
        dist,idx=tree.query(x,k=16,workers=2)
        w=np.exp(-1.8*(dist/np.maximum(.0002,dist[:,-1:]))**2)
        return w/w.sum(1,keepdims=True),idx
    w,idx=near(nodes)
    known=np.einsum("nk,nkfc->nfc",w,values[idx,:,:3])
    if len(net.config["frames"])!=3:
        raise ValueError("Local delay requires three allowed frames")
    u0,u1,u2=known.transpose(1,0,2)
    du=u2-u0
    ratio=((u1-u0)*du).sum(1)/(np.square(du).sum(1)+1e-8)
    table=net.table.detach().cpu().numpy()
    trial=np.linspace(0,args.delay_max,65)
    wave=np.interp(np.array([4.1,4.15,4.2])[:,None]-trial,table[:,0],table[:,1])
    wave*=abs(wave)
    rr=(wave[1]-wave[0])/(wave[2]-wave[0])
    mse=(ratio[:,None]-rr)**2+.008*(trial/.06)**2
    chosen=trial[np.argmin(mse,axis=1)]
    moves=np.zeros((len(nodes),2,2,3))
    # Fit coarse spline displacements to material paths through registered
    # endpoint velocities. This initializes coordinates, not the output fields.
    for i in range(2):
        for side in range(2):
            p=nodes.copy()
            for step in range(6):
                s=(step+.5)/6 if side==0 else 1-(step+.5)/6
                ww,ix=near(p)
                v=np.einsum("nk,nkc->nc",ww,(1-s)*values[ix,i,:3]+s*values[ix,i+1,:3])
                p+=args.material*.05/6*(1-2*side)*v
            moves[:,i,side]=p-nodes
    with torch.no_grad():
        net.shift.copy_(torch.from_numpy(np.arctanh(np.clip(moves/args.max_shift,-.91,.91))).to(net.shift))
        net.delay.copy_(torch.from_numpy(chosen[:,None]).to(net.delay))


if __name__=="__main__":
    p=deform.parser()
    p.add_argument("--material",type=float,default=.68)
    p.add_argument("--delay-mix",type=float,default=.38)
    p.add_argument("--delay-max",type=float,default=.060)
    p.add_argument("--inverse",action="store_true")
    p.set_defaults(registration=220,until=280,log_every=280,max_shift=.032)
    deform.fit(p.parse_args(),MaterialFlow,initialize)
