"""Recompute every exported confusion count from saved binary masks and retained reference targets."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image

def verify(manifest,out):
 out=Path(out);mf=json.loads(Path(manifest).read_text());targets={}
 for q in mf['images']:
  if q['split']=='test':
   y=np.array(Image.open(q['mask_path']).convert('L'));targets[q['id']]=(y==255) if q['dataset']=='uav75' else (y>=128)
 runs=json.loads((out/'evaluation_summary.json').read_text());aggregate=json.loads((out/'aggregate.json').read_text());checked=0
 for r in runs:
  folder=out/f"{r['variant']}_seed{r['seed']}"
  for ds in ['uav75','deepcrack','cfd']:
   per=json.loads((folder/f'{ds}_per_image.json').read_text());pool=np.zeros(3,dtype=np.int64)
   for row in per:
    q=np.array(Image.open(folder/'predictions'/ds/(row['image'].split('/')[-1]+'.png')));assert set(np.unique(q))<={0,255};b=q>0;g=targets[row['image']];assert b.shape==g.shape
    c=np.array([(b&g).sum(),(b&~g).sum(),(~b&g).sum()],dtype=np.int64);assert c.tolist()==[row['tp'],row['fp'],row['fn']],(folder.name,row['image']);pool+=c;checked+=1
   assert pool.tolist()==[r['domains'][ds][k] for k in ['tp','fp','fn']]
 for v in ['standard','separable','dsu_s16','enhanced']:
  rr=[r for r in runs if r['variant']==v];assert {r['seed'] for r in rr}=={17,42,2026}
  for ds in ['uav75','deepcrack','cfd']:
   for k in ['precision','recall','f1','iou']:
    values=np.array([r['domains'][ds][k] for r in rr]);a=aggregate[v]['domains'][ds][k];assert abs(values.mean()-a['mean'])<1e-12 and abs(values.std(ddof=1)-a['sd'])<1e-12
 assert checked==4416
 report=dict(status='passed',final_runs=len(runs),exported_masks_and_confusion_counts_checked=checked,test_images_per_run=len(targets),aggregate_mean_sd_checks='passed',note='Counts independently recomputed from exported PNG masks and retained target files; this does not establish label validity or field generalization')
 (out/'result_verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);a=p.parse_args();verify(a.manifest,a.output)
