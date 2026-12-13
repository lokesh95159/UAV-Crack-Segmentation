"""Explicitly specified compact models. DSU-S16 is a design-level adaptation, not an exact DSU-Net reproduction."""
import torch
from torch import nn
from torch.nn import functional as F

def resize(x,ref):return F.interpolate(x,size=ref.shape[-2:],mode='bilinear',align_corners=False)
class Conv(nn.Sequential):
 def __init__(self,a,b,k=3,d=1,norm='gn',act=True):
  super().__init__(nn.Conv2d(a,b,k,padding=d*(k//2),dilation=d,bias=False),nn.BatchNorm2d(b) if norm=='bn' else nn.GroupNorm(4,b),nn.ReLU(inplace=False) if act else nn.Identity())
class Sep(nn.Sequential):
 def __init__(self,a,b,d=1,norm='gn'):
  super().__init__(nn.Conv2d(a,a,3,padding=d,dilation=d,groups=a,bias=False),nn.Conv2d(a,b,1,bias=False),nn.BatchNorm2d(b) if norm=='bn' else nn.GroupNorm(4,b),nn.ReLU(inplace=False))
class Block(nn.Sequential):
 def __init__(self,a,b,sep=False,norm='gn'):
  layer=Sep if sep else Conv
  super().__init__(layer(a,b,norm=norm),layer(b,b,norm=norm))
class SmallUNet(nn.Module):
 def __init__(self,sep=False):
  super().__init__();self.e1=Block(3,16,sep);self.e2=Block(16,32,sep);self.b=Block(32,64,sep);self.d2=Block(96,32,sep);self.d1=Block(48,16,sep);self.head=nn.Conv2d(16,1,1)
 def forward(self,x):
  a=self.e1(x);b=self.e2(F.max_pool2d(a,2));c=self.b(F.max_pool2d(b,2));d=self.d2(torch.cat([resize(c,b),b],1));return self.head(self.d1(torch.cat([resize(d,a),a],1)))
class CSE(nn.Module):
 def __init__(self,c):
  super().__init__();r=max(c//16,1);self.net=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(c,r,1),nn.ReLU(),nn.Conv2d(r,c,1),nn.Sigmoid())
 def forward(self,x):return x*self.net(x)
class CBAM(nn.Module):
 def __init__(self,c):
  super().__init__();r=max(c//16,1);self.mlp=nn.Sequential(nn.Conv2d(c,r,1,bias=False),nn.ReLU(),nn.Conv2d(r,c,1,bias=False));self.spatial=nn.Conv2d(2,1,7,padding=3,bias=False)
 def forward(self,x):
  x=x*torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x,1))+self.mlp(F.adaptive_max_pool2d(x,1)));return x*torch.sigmoid(self.spatial(torch.cat([x.mean(1,keepdim=True),x.amax(1,keepdim=True)],1)))
class DCM(nn.Module):
 def __init__(self,c):
  super().__init__();self.cbam=CBAM(c);self.cse=CSE(c);self.fuse=Conv(c*2,c,norm='bn');self.dil=nn.Conv2d(c,c,3,padding=2,dilation=2)
 def forward(self,x):
  a=self.cbam(x);b=self.cse(x);return F.relu(self.dil(self.fuse(torch.cat([a,b],1))+a))
class NIF(nn.Module):
 def __init__(self,prev,c):
  super().__init__();self.high=nn.Sequential(nn.Conv2d(prev,c,3,padding=1),nn.ReLU(),nn.MaxPool2d(2));self.fuse=nn.Sequential(nn.Conv2d(c*2,c,3,padding=1),nn.ReLU());self.gate=CSE(c)
 def forward(self,prev,x):return x+self.gate(self.fuse(torch.cat([resize(self.high(prev),x),x],1)))
class FRM(nn.Module):
 def __init__(self,c):
  super().__init__();self.a=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.ReLU());self.b=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.ReLU());self.d=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.ReLU());self.e=nn.Sequential(nn.Conv2d(c,c,3,padding=1),nn.ReLU())
 def forward(self,x):
  a=self.a(x);return self.e(self.d(self.b(a))+a)+x
class DSUS16(nn.Module):
 """Widths16/32/64/128/256; BN encoders; cSE/CBAM, NIF, DCM, FRM per public figures; our declared channel/kernel choices."""
 def __init__(self):
  super().__init__();cs=[16,32,64,128,256];self.enc=nn.ModuleList([Block(3,16,norm='bn')]+[Block(cs[i-1],cs[i],norm='bn') for i in range(1,5)]);self.dcm=DCM(256);self.nif=nn.ModuleList([NIF(cs[i-1],cs[i]) for i in range(1,4)]);self.cse=CSE(16);self.dec=nn.ModuleList([Sep(cs[i+1]+cs[i],cs[i],norm='bn') for i in reversed(range(4))]);self.frm=FRM(16);self.head=nn.Conv2d(16,1,1)
 def forward(self,x):
  feats=[]
  for i,e in enumerate(self.enc):
   x=e(x if i==0 else F.max_pool2d(x,2));feats.append(x)
  skips=[self.cse(feats[0])]+[self.nif[i-1](feats[i-1],feats[i]) for i in range(1,4)]
  x=self.dcm(feats[-1])
  for dec,skip in zip(self.dec,reversed(skips)):x=dec(torch.cat([resize(x,skip),skip],1))
  return self.head(self.frm(x))
class ResidualSep(nn.Module):
 def __init__(self,a,b):
  super().__init__();self.conv=nn.Sequential(Sep(a,b),Sep(b,b));self.skip=nn.Conv2d(a,b,1,bias=False) if a!=b else nn.Identity()
 def forward(self,x):return F.relu(self.conv(x)+self.skip(x))
class Enhanced(nn.Module):
 def __init__(self):
  super().__init__();self.stem=Block(3,16);self.e2=ResidualSep(16,32);self.e3=ResidualSep(32,64);self.b=ResidualSep(64,128);self.ctx=nn.ModuleList([Sep(128,32,d=d) for d in [1,2,4]]);self.fuse=Conv(96,128,1);self.d3=ResidualSep(192,64);self.d2=ResidualSep(96,32);self.d1=ResidualSep(48,16);self.head=nn.Conv2d(16,1,1);self.aux=nn.Conv2d(32,1,1)
 def forward(self,x):
  a=self.stem(x);b=self.e2(F.max_pool2d(a,2));c=self.e3(F.max_pool2d(b,2));d=self.b(F.max_pool2d(c,2));d=d+self.fuse(torch.cat([m(d) for m in self.ctx],1));d=self.d3(torch.cat([resize(d,c),c],1));e=self.d2(torch.cat([resize(d,b),b],1));out=self.head(self.d1(torch.cat([resize(e,a),a],1)))
  return (out,resize(self.aux(e),a)) if self.training else out

def build(name):return {'standard':lambda:SmallUNet(False),'separable':lambda:SmallUNet(True),'dsu_s16':DSUS16,'enhanced':Enhanced}[name]()
