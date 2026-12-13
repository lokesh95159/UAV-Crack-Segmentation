import sys,json
from pathlib import Path
import numpy as np
import torch
from models import build
from train import metrics,loss,getbatch

def test():
 m=json.loads(Path(sys.argv[1]).read_text());rows=m['images'];assert len(rows)==716
 assert len({r['image_pixel_sha256'] for r in rows})==len(rows)
 assert sum(r['dataset']=='cfd' and r['split']!='test' for r in rows)==0
 for ds in ['deepcrack']:
  groups={s:{r['group'] for r in rows if r['dataset']==ds and r['split']==s} for s in ['train','val','test']}
  assert not groups['train']&groups['val'] and not groups['train']&groups['test'] and not groups['val']&groups['test']
 assert metrics([3,1,2])==dict(precision=.75,recall=.6,f1=6/9,iou=.5)
 torch.set_num_threads(2)
 for v in ['standard','separable','dsu_s16','enhanced']:
  model=build(v);x=torch.rand(2,3,64,80);g=(torch.rand(2,1,64,80)>.98).float();z=model(x);main=z[0] if isinstance(z,tuple) else z;assert main.shape==g.shape;objective=loss(main,g);assert torch.isfinite(objective);objective.backward();model.eval()
  with torch.no_grad():assert model(x).shape==g.shape
 # The balanced objective must equal the arithmetic mean of separate image losses.
 z=torch.randn(2,1,32,32);g=torch.zeros_like(z);g[0,0,2,2]=1;g[1,0,:16,:16]=1
 assert torch.allclose(loss(z,g),(loss(z[:1],g[:1])+loss(z[1:],g[1:]))/2,atol=1e-6)
 import random
 y=np.zeros((192,192),np.uint8);y[90,90]=1
 sample={'uav75/train':[(np.zeros((192,192,3),np.uint8),y,'u')],'deepcrack/train':[(np.full((192,192,3),255,np.uint8),y,'d')]}
 x,_=getbatch(sample,random.Random(17),n=4,size=192)
 assert int((x.mean((1,2,3))>.5).sum())==2
 from train import predict
 from evaluate import predict_batched
 rr=[(np.random.default_rng(i).integers(0,256,(64,80,3),dtype=np.uint8),np.zeros((64,80),np.uint8),str(i)) for i in range(3)]
 for v in ['standard','separable','dsu_s16','enhanced']:
  model=build(v).eval();single=predict(model,rr,'cpu');batched=predict_batched(model,rr,'cpu');assert max(np.max(np.abs(a-b)) for a,b in zip(single,batched))<1e-5
 print('PASS:716 unique decoded images; group separation; CFD held out; metric arithmetic; model shapes/gradients; image-wise loss normalization; source-balanced sampling; batched-vs-single inference tolerance1e-5')
if __name__=='__main__':test()
