"""Evaluate frozen checkpoints. Test labels never select checkpoints, thresholds, runs or postprocessing."""
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch
from models import build
from train import load_manifest,predict,counts,metrics,sync

@torch.inference_mode()
def predict_batched(model,rows,device,batch_size=4):
 model.eval();out=[None]*len(rows);byshape={}
 for i,(x,y,name) in enumerate(rows):byshape.setdefault(x.shape[:2],[]).append(i)
 for (h,w),indices in byshape.items():
  for start in range(0,len(indices),batch_size):
   ix=indices[start:start+batch_size];x=torch.from_numpy(np.stack([rows[i][0].transpose(2,0,1) for i in ix])).float().to(device)/255
   x=torch.nn.functional.pad(x,(0,(-w)%16,0,(-h)%16),mode='reflect');ps=model(x).sigmoid()[:,0,:h,:w].cpu().numpy()
   for i,p in zip(ix,ps):out[i]=p
 return out

def evaluate(manifest,out,grayscale=False):
 out=Path(out);assert (out/'ALL_TRAINING_COMPLETE.json').exists();torch.set_num_threads(4);device=torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu');data=load_manifest(manifest,grayscale=grayscale);summaries=[]
 cks=sorted(out.glob('*_seed*/best.pt'));assert len(cks)==12
 (out/'evaluation_code_lock.json').write_text(json.dumps({'evaluation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'model_sha256':hashlib.sha256((Path(__file__).parent/'models.py').read_bytes()).hexdigest(),'manifest_sha256':hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),'native_test_batch_size':4,'test_tuning':False},indent=2))
 (out/'checkpoint_lock.json').write_text(json.dumps([{ 'path':str(p.relative_to(out)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in cks],indent=2))
 for ckpath in cks:
  folder=ckpath.parent;ck=torch.load(ckpath,map_location='cpu',weights_only=False);model=build(ck['variant']).to(device);model.load_state_dict(ck['state']);model.eval();training=json.loads((folder/'training_complete.json').read_text());domains={}
  for ds in ['uav75','deepcrack','cfd']:
   rows=data[ds+'/test'];ps=predict_batched(model,rows,device);c=counts(rows,ps,ck['threshold']);per=[];preds=folder/'predictions'/ds;preds.mkdir(exist_ok=True,parents=True)
   for (x,y,name),p,ci in zip(rows,ps,c):
    b=p>=ck['threshold'];gt=y>0;near_ref=ndi.binary_dilation(gt,iterations=2);near_pred=ndi.binary_dilation(b,iterations=2);pr=float((b&near_ref).sum()/max(b.sum(),1));re=float((gt&near_pred).sum()/max(gt.sum(),1));lab,n=ndi.label(b);sz=np.bincount(lab.ravel())[1:]
    Image.fromarray((b*255).astype(np.uint8)).save(preds/(name.split('/')[-1]+'.png'))
    per.append(dict(image=name,tp=int(ci[0]),fp=int(ci[1]),fn=int(ci[2]),**metrics(ci),tolerant_precision=pr,tolerant_recall=re,tolerant_f1=2*pr*re/max(pr+re,1e-12),positive_pixel_fraction=float(b.mean()),component_count=int(n),largest_component_pixels=int(sz.max()) if len(sz) else 0,width_mm=None,engineering_severity=None))
   (folder/f'{ds}_per_image.json').write_text(json.dumps(per,indent=2));mm=metrics(c.sum(0));domains[ds]=dict(images=len(rows),**mm,tp=int(c[:,0].sum()),fp=int(c[:,1].sum()),fn=int(c[:,2].sum()),macro_image_f1=float(np.mean([q['f1'] for q in per])),macro_tolerant_f1=float(np.mean([q['tolerant_f1'] for q in per])))
   print('TEST',ck['variant'],ck['seed'],ds,json.dumps(domains[ds]),flush=True)
  tensor=torch.rand(1,3,512,512,device=device);times=[]
  with torch.inference_mode():
   for _ in range(5):model(tensor)
   sync(device)
   for _ in range(30):
    sync(device);start=time.perf_counter();model(tensor);sync(device);times.append((time.perf_counter()-start)*1000)
  record=dict(**training,epoch=ck['epoch'],threshold=ck['threshold'],domains=domains,latency_median_ms=float(np.median(times)),latency_p95_ms=float(np.quantile(times,.95)),timings_ms=times);(folder/'evaluation.json').write_text(json.dumps(record,indent=2));summaries.append(record);(out/'evaluation_summary.json').write_text(json.dumps(summaries,indent=2));del model
  if device.type=='mps':torch.mps.empty_cache()
 aggregate={};variants=['standard','separable','dsu_s16','enhanced']
 for v in variants:
  rr=[r for r in summaries if r['variant']==v];assert len(rr)==3;dd={}
  for ds in ['uav75','deepcrack','cfd']:
   dd[ds]={k:dict(mean=float(np.mean([r['domains'][ds][k] for r in rr])),sd=float(np.std([r['domains'][ds][k] for r in rr],ddof=1)),values=[r['domains'][ds][k] for r in rr]) for k in ['precision','recall','f1','iou','macro_image_f1','macro_tolerant_f1']}
  aggregate[v]=dict(parameters=rr[0]['parameters'],domains=dd,train_seconds_mean=float(np.mean([r['train_seconds'] for r in rr])),latency_median_ms_mean=float(np.mean([r['latency_median_ms'] for r in rr])),checkpoint_bytes=rr[0]['checkpoint_bytes'])
 (out/'aggregate.json').write_text(json.dumps(aggregate,indent=2))
 # Resample conservative filename-group units in DeepCrack; image units elsewhere. Average run-level contrasts after each resample.
 mf=json.loads(Path(manifest).read_text());groups={r['id']:r['group'] for r in mf['images']};contrasts=[]
 for ds in ['uav75','deepcrack','cfd']:
  for other in ['standard','separable','dsu_s16']:
   arrays={}
   names=None
   for v in ['enhanced',other]:
    per_runs=[json.loads((out/f'{v}_seed{s}'/f'{ds}_per_image.json').read_text()) for s in [17,42,2026]]
    if names is None:names=[r['image'] for r in per_runs[0]]
    assert all([r['image'] for r in rr]==names for rr in per_runs)
    arrays[v]=np.array([[[r['tp'],r['fp'],r['fn']] for r in rr] for rr in per_runs])
   keys=sorted({groups[n] for n in names});members=[np.array([i for i,n in enumerate(names) if groups[n]==g]) for g in keys];rng=np.random.default_rng(2026);boot=[]
   for _ in range(2000):
    ix=np.concatenate([members[j] for j in rng.integers(0,len(keys),len(keys))]);boot.append(float(np.mean([metrics(arrays['enhanced'][s,ix].sum(0))['f1']-metrics(arrays[other][s,ix].sum(0))['f1'] for s in range(3)])))
   delta=float(np.mean([metrics(arrays['enhanced'][s].sum(0))['f1']-metrics(arrays[other][s].sum(0))['f1'] for s in range(3)]));contrasts.append(dict(dataset=ds,comparison='enhanced minus '+other,mean_seed_f1_difference=delta,conditional_bootstrap_ci95=np.quantile(boot,[.025,.975]).tolist(),units=len(keys),resampling_unit='filename group' if ds=='deepcrack' else 'image',bootstrap_seed=2026,resamples=2000,note='Exploratory conditional interval;3 seeds held fixed; filename groups are unverified proxies; no multiplicity correction or confirmatory significance claim'))
 (out/'paired_contrasts.json').write_text(json.dumps(contrasts,indent=2));rows=[]
 for r in summaries:
  for ds,m in r['domains'].items():rows.append({k:r[k] for k in ['variant','seed','parameters','epoch','threshold','train_seconds','latency_median_ms']}|{'dataset':ds}|{k:m[k] for k in ['images','tp','fp','fn','precision','recall','f1','iou']})
 with (out/'all_runs.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 from verify_results import verify
 verify(manifest,out)
 (out/'EVALUATION_COMPLETE.json').write_text(json.dumps({'runs':len(summaries),'test_predictions':sum(sum(d['images'] for d in r['domains'].values()) for r in summaries),'unrounded_metrics_archived':True},indent=2));print('EVALUATION COMPLETE',json.dumps(aggregate),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--grayscale',action='store_true');a=p.parse_args();evaluate(a.manifest,a.output,a.grayscale)
