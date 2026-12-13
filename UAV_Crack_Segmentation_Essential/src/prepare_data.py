"""Create auditable, conservative source-name groups and paired binary masks before training."""
import argparse,hashlib,json,random
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from PIL import Image
from scipy.io import loadmat

def sha(b):return hashlib.sha256(b).hexdigest()
def group(stem):return stem.rsplit('-',1)[0]
def prepare(data_root,out):
 root=Path(data_root).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True);images=[];excluded=[];seen={};percept=[]
 def add(ds,split,im,mask,g=None):
  x=np.array(Image.open(im).convert('RGB'));y=np.array(Image.open(mask).convert('L'));binary=(y==255) if ds=='uav75' else (y>=128);assert x.shape[:2]==y.shape
  h=sha(x.tobytes());name=ds+'/'+im.stem
  if h in seen:
   raise AssertionError('Duplicate decoded image '+name+' vs '+seen[h])
  seen[h]=name
  images.append(dict(id=name,dataset=ds,split=split,group=g or im.stem,image_path=str(im),mask_path=str(mask),image_file_sha256=sha(im.read_bytes()),image_pixel_sha256=h,mask_file_sha256=sha(mask.read_bytes()),binary_mask_sha256=sha(binary.tobytes()),shape=list(x.shape),positive_pixels=int(binary.sum()),total_pixels=int(binary.size)))
 for split in ['train','val','test']:
  ims={p.stem:p for p in (root/'uav75'/f'{split}_img').iterdir()};masks={p.stem:p for p in (root/'uav75'/f'{split}_lab').iterdir()};assert ims.keys()==masks.keys()
  for k in sorted(ims):add('uav75',split,ims[k],masks[k])
 deep=root/'DeepCrack';train=sorted((deep/'train_img').glob('*.jpg'));test=sorted((deep/'test_img').glob('*.jpg'));tg={group(p.stem) for p in test};groups=defaultdict(list)
 for p in train:
  if group(p.stem) in tg:excluded.append(dict(dataset='deepcrack',id=p.stem,reason='Filename group appears in original test partition'))
  else:groups[group(p.stem)].append(p)
 gs=sorted(groups);random.Random(771).shuffle(gs);vg=set();count=0
 for g in gs:
  if count>=50:break
  vg.add(g);count+=len(groups[g])
 for g,ps in sorted(groups.items()):
  for p in ps:add('deepcrack','val' if g in vg else 'train',p,deep/'train_lab'/(p.stem+'.png'),g)
 for p in test:
  if p.stem=='11216':excluded.append(dict(dataset='deepcrack',id=p.stem,reason='Reviewed near-identical full frame to training11158; excluded before test inference'))
  else:add('deepcrack','test',p,deep/'test_lab'/(p.stem+'.png'),group(p.stem))
 cfd=next((root/'cfd').iterdir());mdir=root/'cfd_masks';mdir.mkdir(exist_ok=True)
 for p in sorted((cfd/'groundTruth').glob('*.mat')):
  if p.stem=='042':excluded.append(dict(dataset='cfd',id='042',reason='Previously documented image-mask mismatch, excluded before inference'));continue
  a=loadmat(p)['groundTruth'][0,0]['Segmentation'];assert set(np.unique(a))<={1,2,3,4};mask=mdir/(p.stem+'.png');Image.fromarray(((a==2)*255).astype(np.uint8)).save(mask);im=cfd/'image'/(p.stem+'.jpg');assert im.exists();add('cfd','test',im,mask)
 # Enforce known name groups separated within DeepCrack after exclusions.
 sets={s:{r['group'] for r in images if r['dataset']=='deepcrack' and r['split']==s} for s in ['train','val','test']}
 assert not sets['train']&sets['test'] and not sets['val']&sets['test'] and not sets['train']&sets['val']
 record=dict(images=images,excluded=excluded,counts=dict(Counter(r['dataset']+'/'+r['split'] for r in images)),exact_decoded_image_duplicates=0,deepcrack_filename_group_overlap_after_exclusion=0,notes=['Filename prefixes are conservative proxies, not verified structure identities.','CFD uses Segmentation class2 only; classes1,3,4 are negative.','HF xcll mirror not used: incomplete train subset and documented resizing/rotation; canonical sources used instead.'],revisions={'uav75':'eb552d046fe50b3325e89644aa9ae75e7bc7cbcc','deepcrack':'8202a60701068645c883ed68b95fd3f30914d90c','cfd':'ed57c2d96754e6c7d105805cd29aeeb3a799f267','hf_inspected':'69296c3d2c3076b68e399c2fc5936145f41d7981'})
 (out/'dataset_manifest.json').write_text(json.dumps(record,indent=2));print(json.dumps({k:v for k,v in record.items() if k!='images'},indent=2));return record
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data-root',required=True);p.add_argument('--output',required=True);a=p.parse_args();prepare(a.data_root,a.output)
