"""Independent implementation of the visible InSpatio INTACT interface, not an official release."""
from dataclasses import dataclass
import math
import torch
from torch import nn
import torch.nn.functional as F

SEEDS=(3072,3073,3074)
ARMS=('direct','current','teacher','full','direct2')
TASK='transfer the red block to the other hand and place it on the blue target'
VOCAB=tuple(dict.fromkeys(TASK.split()))
WORDS=tuple(VOCAB.index(word) for word in TASK.split())
VIEWS=3
ACTION=14
STATE=192
TOKENS=8
WIDTH=256
HORIZON=32
EXECUTE=16
BASES=10
SIG_STRENGTH=.1
STATE_STRENGTH=.5
COMMAND_STRENGTH=.25
TEACHER_STRENGTH=.5

class CameraBN(nn.BatchNorm2d):
    """View 0,1,2 have independent affine parameters and independent running buffers."""
    def __init__(self,width):
        super().__init__(VIEWS*width)
        self.width=width
        self.target=False
    def forward(self,y):
        nv,c,h,w=y.shape
        assert nv%VIEWS==0 and c==self.width
        # Treat cameras as distinct channels, but preserve NCHW grouping for convolutions.
        packed=y.reshape(nv//VIEWS,VIEWS*c,h,w)
        if self.target and self.training:
            # Training-only future RGB uses fresh batch moments with no access to the
            # current sample moments. There is no update of the deployment buffers.
            z=F.batch_norm(packed,None,None,self.weight,self.bias,True,0.,self.eps)
        else:
            z=super().forward(packed)
        return z.reshape(nv,c,h,w)

class Residual(nn.Module):
    def __init__(self,src,dst,stride):
        super().__init__()
        self.convs=nn.Sequential(nn.Conv2d(src,dst,3,stride=stride,padding=1,bias=False),CameraBN(dst),nn.ReLU(),
                                 nn.Conv2d(dst,dst,3,padding=1,bias=False),CameraBN(dst))
        self.skip=nn.Identity() if src==dst and stride==1 else nn.Sequential(
                 nn.Conv2d(src,dst,1,stride=stride,bias=False),CameraBN(dst))
    def forward(self,x):return F.relu(self.convs(x)+self.skip(x))

class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        modules=[nn.Conv2d(3,64,7,stride=2,padding=3,bias=False),CameraBN(64),nn.ReLU(),nn.MaxPool2d(3,2,1)]
        prev=64
        for width in (64,128,256,512):
            modules.extend([Residual(prev,width,1 if prev==width else 2),Residual(width,width,1)])
            prev=width
        self.resnet18=nn.Sequential(*modules)
        for mod in self.resnet18.modules():
            if isinstance(mod,nn.Conv2d):nn.init.kaiming_normal_(mod.weight,mode='fan_out',nonlinearity='relu')
        self.image=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,WIDTH))
        self.grids=nn.Parameter(torch.randn(1,49,WIDTH)*.02)
        self.queries=nn.Parameter(torch.randn(1,TOKENS,WIDTH)/math.sqrt(WIDTH))
        self.cam_id=nn.Parameter(torch.randn(1,VIEWS,1,WIDTH)*.02)
        self.pool_id=nn.Parameter(torch.randn(1,1,TOKENS,WIDTH)*.02)
        self.absent=nn.Parameter(torch.randn(1,VIEWS,1,WIDTH)*.02)
        self.fuse=nn.Sequential(*[nn.TransformerEncoderLayer(WIDTH,8,2*WIDTH,dropout=0.,activation='gelu',
                                             batch_first=True,norm_first=True) for _ in range(2)])
        self.out=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,STATE),nn.LayerNorm(STATE))
    def tokens(self,x):
        b,v,c,h,w=x.shape
        assert v==VIEWS and c==3 and h==w==202
        y=self.resnet18(x.flatten(0,1))
        assert tuple(y.shape[-2:])==(7,7)
        y=self.image(y.flatten(2).transpose(1,2))+self.grids
        # Eight weighted means over the spatial grid per view.
        score=torch.matmul(self.queries,y.transpose(1,2))
        return torch.matmul(score.softmax(-1),y).reshape(b,VIEWS,TOKENS,WIDTH)
    def combine(self,t,hide=None):
        if hide is not None:t=torch.where(hide[:,:,None,None],self.absent,t)
        t=t+self.cam_id+self.pool_id
        both=self.fuse(t.flatten(1,2))
        return self.out(both.mean(dim=1))
    def _encode(self,x,hide):
        return self.combine(self.tokens(x),hide)
    def forward(self,x,hide=None,*,goal=False):
        if not goal:return self._encode(x,hide)
        layers=[m for m in self.resnet18.modules() if isinstance(m,CameraBN)]
        try:
            for m in layers:m.target=True
            return self._encode(x,hide)
        finally:
            for m in layers:m.target=False

def mlp(d0,d1,d2):
    return nn.Sequential(nn.Linear(d0,d1),nn.GELU(),nn.Linear(d1,d2))
class ActionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.ModuleList(nn.Linear(STATE,WIDTH) for _ in range(4))
        self.gate=nn.Linear(STATE,WIDTH)
        self.slot=nn.Parameter(torch.randn(1,4,WIDTH)*.02)
        self.coefficient=nn.Parameter(torch.randn(1,BASES,WIDTH)*.12)
        self.layers=nn.ModuleList(nn.TransformerDecoderLayer(WIDTH,8,4*WIDTH,dropout=0.,activation='gelu',
                                   batch_first=True,norm_first=True) for _ in range(4))
        self.read=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,ACTION))
        t=torch.arange(HORIZON,dtype=torch.float32)
        centers=torch.linspace(0.,HORIZON-1,BASES)
        width=(HORIZON-1)/(BASES-1)*.70
        self.register_buffer('basis',(-.5*((t[:,None]-centers[None])/width).square()).softmax(dim=-1))
    def forward(self,z,goal,command,task):
        current,desired,diff,q=self.project
        context=torch.stack((current(z),desired(goal),diff(goal-z)*self.gate(command).sigmoid(),q(command)+task),1)+self.slot
        out=self.coefficient.expand(z.shape[0],-1,-1)
        for layer in self.layers:out=layer(out,context)
        coeff=self.read(out)
        return torch.matmul(self.basis,coeff)

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual=Vision()
        self.command=mlp(ACTION,STATE,STATE)
        self.text=nn.Embedding(len(VOCAB),WIDTH)
        self.predictor=nn.Sequential(nn.Linear(2*STATE,768),nn.LayerNorm(768),nn.GELU(),
                                   nn.Linear(768,768),nn.GELU(),nn.Linear(768,2*STATE))
        self.action=ActionHead()
        self.readout=nn.utils.parametrizations.spectral_norm(nn.Linear(STATE,STATE,bias=False),n_power_iterations=3)
    def predict(self,z,last):
        delta,command=self.predictor(torch.cat((z,self.command(last)),dim=-1)).chunk(2,dim=-1)
        return z+delta,command
    def instructions(self,ids):return self.text(ids).mean(dim=1)
    def forward(self,x,last,ids,hide=None,*,return_details=False):
        z=self.visual(x,hide)
        goal,future_command=self.predict(z,last)
        out=self.action(z,goal,self.command(last),self.instructions(ids))
        if return_details:return out,z,goal,future_command
        return out
    def loss(self,arm,x,last,ids,target,corrupt,hide,projection,future=None):
        assert arm in ARMS
        z=self.visual(x,hide)
        goal,future_command=self.predict(z,last)
        features=self.command(corrupt)
        text=self.instructions(ids)
        action=self.action(z,goal,features,text)
        direct=(action.float()-target).square().mean()
        zero=direct.new_zeros(())
        reg=teacher=dynamic=fq=zero
        if arm in ('current','teacher','full'):
            reg=sigreg(self.readout(z),projection)
        if arm in ('teacher','full'):
            actual=self.visual(future,hide,goal=True)
            estimate=self.action(z,actual,features,text)
            teacher=(estimate.float()-target).square().mean()
            if arm=='full':
                dynamic=(goal.float()-actual.detach().float()).square().mean()
                fq=(future_command.float()-self.command(target[:,-1]).detach().float()).square().mean()
        else:
            assert future is None
        total=direct+SIG_STRENGTH*reg+TEACHER_STRENGTH*teacher+STATE_STRENGTH*dynamic+COMMAND_STRENGTH*fq
        return total,torch.stack((direct,reg,teacher,dynamic,fq)).detach()
    def counts(self):
        groups={name:sum(p.numel() for p in module.parameters()) for name,module in self.named_children()}
        return dict(total=sum(groups.values()),without_readout=sum(groups.values())-groups['readout'],
                    resnet18=sum(p.numel() for p in self.visual.resnet18.parameters()),**groups)

def sigreg(z,projection):
    with torch.autocast(device_type=z.device.type,enabled=False):
        x=z.float()@F.normalize(projection.float(),dim=0)
        t=torch.linspace(0.,3.,17,device=x.device)
        target=(-t.square()/2).exp()
        phase=x.unsqueeze(-1)*t
        diff=(phase.cos().mean(dim=0)-target).square()+phase.sin().mean(dim=0).square()
        return 2*x.shape[0]*torch.trapezoid(diff*target,t,dim=-1).mean()

def text_ids(n,device):
    return torch.tensor(WORDS,dtype=torch.long,device=device)[None].expand(n,-1)
def center(rgb):
    assert rgb.dtype==torch.uint8 and tuple(rgb.shape[1:])==(3,224,224,3)
    return (rgb[:,:,11:213,11:213,:].permute(0,1,4,2,3).contiguous().float()*(2./255.)-1.)
def schedule(step,steps):
    t=(step-1)/steps
    if t<7/9:return 5e-5
    return 2.5e-5+1.25e-5*(1+math.cos(math.pi*(9*t-7)/3))

