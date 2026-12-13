"""One declared exploratory adaptation recipe. No test inference or test-based model selection."""
import argparse,json,random,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from models import build
from train import load_manifest,getbatch,predict,counts,metrics,sync

def objective(z,g):
 p=z.sigmoid();axes=(1,2,3);tp=(p*g).sum(axes);tv=(1-(tp+1)/(tp+.7*(p*(1-g)).sum(axes)+.3*((1-p)*g).sum(axes)+1)).mean()
 return F.binary_cross_entropy_with_logits(z,g,pos_weight=torch.tensor(2.,device=z.device))+tv

def run(project):
 root=Path(project);out=root/'results';out.mkdir(exist_ok=True);source=root/'joint_stage/results';torch.set_num_threads(4);device=torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu');data=load_manifest(root/'research/dataset_manifest.json',grayscale=True);rows=data['uav75/train'];sampling={'uav75/train':rows,'deepcrack/train':rows};summaries=[]
 (out/'environment.json').write_text(json.dumps({'stage':'exploratory_UAV_adaptation','input_mode':'grayscale_luminance_replicated','epochs':20,'steps':15,'updates':300,'batch':4,'crop':192,'lr':.0002,'positive_weight':2,'tversky_fp':.7,'tversky_fn':.3,'selection':'UAV75 validation only','joint_stage_test_previously_inspected':True,'torch':torch.__version__,'device':str(device)},indent=2))
 for variant in ['standard','separable','dsu_s16','enhanced']:
  for seed in [17,42,2026]:
   folder=out/f'{variant}_seed{seed}';folder.mkdir(exist_ok=True)
   if (folder/'training_complete.json').exists():summaries.append(json.loads((folder/'training_complete.json').read_text()));continue
   torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);rng=random.Random(seed);ck=torch.load(source/f'{variant}_seed{seed}/best.pt',map_location='cpu',weights_only=False);model=build(variant).to(device);model.load_state_dict(ck['state']);opt=torch.optim.AdamW(model.parameters(),lr=.0002,weight_decay=.0001);history=[];best=-1;start=time.perf_counter()
   for epoch in range(1,21):
    model.train();losses=[]
    for _ in range(15):
     x,g=getbatch(sampling,rng,n=4,size=192);x=x.to(device);g=g.to(device);z=model(x);loss=objective(z[0],g)+.3*objective(z[1],g) if isinstance(z,tuple) else objective(z,g);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();losses.append(float(loss.item()))
    row=dict(epoch=epoch,train_loss=float(np.mean(losses)))
    if epoch%5==0:
     ps=predict(model,data['uav75/val'],device);curve=[dict(threshold=round(float(t),3),**metrics(counts(data['uav75/val'],ps,t).sum(0))) for t in list(np.arange(.05,.951,.05))+[.975,.99]];chosen=max(curve,key=lambda q:q['f1']);row.update(val_score=chosen['f1'],threshold=chosen['threshold'])
     if chosen['f1']>best:
      best=chosen['f1'];torch.save(dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},variant=variant,seed=seed,epoch=epoch,threshold=chosen['threshold'],val_score=best,input_mode='grayscale',stage='UAV_adaptation',joint_epoch=ck['epoch']),folder/'best.pt');(folder/'validation_curve.json').write_text(json.dumps(curve,indent=2))
    history.append(row);(folder/'history.json').write_text(json.dumps(history,indent=2));print('ADAPT',variant,seed,epoch,round(row['train_loss'],4),round(row.get('val_score',-1),4),flush=True)
   sync(device);seconds=time.perf_counter()-start;joint=json.loads((source/f'{variant}_seed{seed}/training_complete.json').read_text());record=dict(variant=variant,seed=seed,parameters=sum(p.numel() for p in model.parameters()),train_seconds=joint['train_seconds']+seconds,joint_train_seconds=joint['train_seconds'],adaptation_seconds=seconds,best_val_score=best,updates=1500,adaptation_updates=300,checkpoint_bytes=(folder/'best.pt').stat().st_size,input_mode='grayscale',stage='exploratory_adaptation');(folder/'training_complete.json').write_text(json.dumps(record,indent=2));summaries.append(record);(out/'training_summary.json').write_text(json.dumps(summaries,indent=2));print('ADAPT_COMPLETE',json.dumps(record),flush=True);del model,opt
   if device.type=='mps':torch.mps.empty_cache()
 (out/'ALL_TRAINING_COMPLETE.json').write_text(json.dumps({'runs':12,'test_inference_performed':False,'stage':'adaptation','protocol_sha256':hashlib.sha256((root/'research/ADAPTATION_PROTOCOL.md').read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('project');run(p.parse_args().project)
