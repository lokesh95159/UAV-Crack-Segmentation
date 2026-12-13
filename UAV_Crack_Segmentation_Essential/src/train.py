"""Three-seed mixed-domain training with locked, source-only validation. See research/EXPERIMENT_PROTOCOL.md."""
import argparse,hashlib,json,math,platform,random,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
import torch
from torch.nn import functional as F
from models import build

def metrics(c):
 tp,fp,fn=map(float,c);return dict(precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fp+fn,1),iou=tp/max(tp+fp+fn,1))
def load_manifest(path,grayscale=False):
 manifest=json.loads(Path(path).read_text());data={}
 for row in manifest['images']:
  im=Image.open(row['image_path']).convert('RGB');im=im.convert('L').convert('RGB') if grayscale else im;x=np.array(im);y=np.array(Image.open(row['mask_path']).convert('L'))
  y=(y==255) if row['dataset']=='uav75' else (y>=128)
  assert x.shape[:2]==y.shape
  data.setdefault(row['dataset']+'/'+row['split'],[]).append((x,y.astype(np.uint8),row['id']))
 return data

def getbatch(data,rng,n=4,size=192):
 xs=[];ys=[]
 for _ in range(n):
  domain='uav75' if _%2==0 else 'deepcrack';rows=data[domain+'/train'];x,y,_=rows[rng.randrange(len(rows))];h,w=y.shape
  if min(h,w)<size:
   ph=max(0,size-h);pw=max(0,size-w);x=np.pad(x,((0,ph),(0,pw),(0,0)),mode='reflect');y=np.pad(y,((0,ph),(0,pw)));h,w=y.shape
  pts=np.argwhere(y>0)
  if len(pts) and rng.random()<.6:
   cy,cx=pts[rng.randrange(len(pts))];t=rng.randint(max(0,int(cy)-size+1),min(int(cy),h-size));l=rng.randint(max(0,int(cx)-size+1),min(int(cx),w-size))
  else:t=rng.randrange(h-size+1);l=rng.randrange(w-size+1)
  x=x[t:t+size,l:l+size];y=y[t:t+size,l:l+size];k=rng.randrange(4);x=np.rot90(x,k);y=np.rot90(y,k)
  if rng.random()<.5:x=np.fliplr(x);y=np.fliplr(y)
  x=np.clip(x.astype(np.float32)/255*rng.uniform(.85,1.15)+rng.uniform(-.04,.04),0,1)
  xs.append(x.transpose(2,0,1).copy());ys.append(y[None].astype(np.float32).copy())
 return torch.from_numpy(np.stack(xs)),torch.from_numpy(np.stack(ys))

def loss(z,g):
 p=z.sigmoid();axes=(1,2,3);tp=(p*g).sum(axes);tv=(1-(tp+1)/(tp+.3*(p*(1-g)).sum(axes)+.7*((1-p)*g).sum(axes)+1)).mean()
 return F.binary_cross_entropy_with_logits(z,g,pos_weight=torch.tensor(5.,device=z.device))+tv
@torch.inference_mode()
def predict(model,rows,device):
 model.eval();out=[]
 for x,y,name in rows:
  t=torch.from_numpy(x.transpose(2,0,1).copy()).float()[None].to(device)/255;h,w=y.shape
  t=F.pad(t,(0,(-w)%16,0,(-h)%16),mode='reflect')
  out.append(model(t).sigmoid()[0,0,:h,:w].cpu().numpy())
 return out

def counts(rows,ps,t):
 return np.array([[int(((p>=t)&(y>0)).sum()),int(((p>=t)&(y==0)).sum()),int(((p<t)&(y>0)).sum())] for (_,y,_),p in zip(rows,ps)],dtype=np.int64)

def sync(device):
 if device.type=='mps':torch.mps.synchronize()
 if device.type=='cuda':torch.cuda.synchronize()

def train(args):
 out=Path(args.output);out.mkdir(exist_ok=True,parents=True);torch.set_num_threads(4)
 device=torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu');data=load_manifest(args.manifest)
 # No test inference in this script. Lock all12 checkpoints before a separate evaluation call.
 data={k:v for k,v in data.items() if not k.endswith('/test')}
 env=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,device=str(device),platform=platform.platform(),config=vars(args))
 (out/'environment.json').write_text(json.dumps(env,indent=2));runs=[]
 for variant in args.variants.split(','):
  for seed in map(int,args.seeds.split(',')):
   folder=out/f'{variant}_seed{seed}';folder.mkdir(exist_ok=True)
   if (folder/'training_complete.json').exists():runs.append(json.loads((folder/'training_complete.json').read_text()));continue
   torch.manual_seed(seed);random.seed(seed);np.random.seed(seed);rng=random.Random(seed);model=build(variant).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);history=[];best=-1;start=time.perf_counter()
   for epoch in range(1,args.epochs+1):
    lr=.0001+.0009*.5*(1+math.cos(math.pi*(epoch-1)/args.epochs))
    for group in opt.param_groups:group['lr']=lr
    model.train();losses=[]
    for step in range(args.steps):
     x,g=getbatch(data,rng,n=args.batch,size=args.crop);x=x.to(device);g=g.to(device);z=model(x)
     objective=loss(z[0],g)+.3*loss(z[1],g) if isinstance(z,tuple) else loss(z,g)
     opt.zero_grad(set_to_none=True);objective.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();losses.append(float(objective.item()))
    row=dict(epoch=epoch,lr=lr,train_loss=float(np.mean(losses)))
    if epoch%5==0 or epoch==args.epochs:
     vps={d:predict(model,data[d+'/val'],device) for d in ['uav75','deepcrack']};curve=[]
     for t in np.arange(.05,.951,.05):
      m={d:metrics(counts(data[d+'/val'],vps[d],t).sum(0)) for d in vps};curve.append(dict(threshold=round(float(t),2),score=float(np.mean([q['f1'] for q in m.values()])),domains=m))
     chosen=max(curve,key=lambda v:v['score']);row.update(val_score=chosen['score'],threshold=chosen['threshold'],domains=chosen['domains'])
     if chosen['score']>best:
      best=chosen['score'];state={k:v.detach().cpu() for k,v in model.state_dict().items()};torch.save(dict(state=state,variant=variant,seed=seed,epoch=epoch,threshold=chosen['threshold'],val_score=best),folder/'best.pt');(folder/'validation_curve.json').write_text(json.dumps(curve,indent=2))
    history.append(row);(folder/'history.json').write_text(json.dumps(history,indent=2));print(variant,seed,epoch,round(row['train_loss'],4),round(row.get('val_score',-1),4),flush=True)
   sync(device);record=dict(variant=variant,seed=seed,parameters=sum(p.numel() for p in model.parameters()),train_seconds=time.perf_counter()-start,best_val_score=best,updates=args.epochs*args.steps,checkpoint_bytes=(folder/'best.pt').stat().st_size)
   (folder/'training_complete.json').write_text(json.dumps(record,indent=2));runs.append(record);(out/'training_summary.json').write_text(json.dumps(runs,indent=2));print('COMPLETE',json.dumps(record),flush=True);del model,opt
   if device.type=='mps':torch.mps.empty_cache()
 (out/'ALL_TRAINING_COMPLETE.json').write_text(json.dumps({'runs':len(runs),'test_inference_performed':False,'protocol_sha256':hashlib.sha256((out.parent/'research/EXPERIMENT_PROTOCOL.md').read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output',default='results');p.add_argument('--variants',default='standard,separable,dsu_s16,enhanced');p.add_argument('--seeds',default='17,42,2026');p.add_argument('--epochs',type=int,default=40);p.add_argument('--steps',type=int,default=30);p.add_argument('--batch',type=int,default=4);p.add_argument('--crop',type=int,default=192);train(p.parse_args())
