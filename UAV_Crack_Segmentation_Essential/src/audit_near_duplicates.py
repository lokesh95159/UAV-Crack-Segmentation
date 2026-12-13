"""Screen retained data for near-identical full frames; candidates are not automatic exclusions."""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.fft import dctn

def main(root):
 root=Path(root);m=json.loads((root/'research/dataset_manifest.json').read_text());rows=m['images'];hashes=[];thumbs=[]
 for r in rows:
  a=np.array(Image.open(r['image_path']).convert('L').resize((32,32),Image.Resampling.LANCZOS),float);d=dctn(a,norm='ortho')[:8,:8].ravel()[1:];hashes.append(d>np.median(d));thumbs.append(a)
 hashes=np.array(hashes);candidates=[]
 for i in range(len(rows)):
  dist=(hashes[i+1:]!=hashes[i]).sum(1)
  for j in np.flatnonzero(dist<=4)+i+1:
   a,b=rows[i],rows[j]
   if a['dataset']==b['dataset'] and a['split']==b['split']:continue
   aa=thumbs[i].ravel();bb=thumbs[j].ravel();corr=float(np.corrcoef(aa,bb)[0,1]) if aa.std()>0 and bb.std()>0 else None
   candidates.append(dict(first=a['id'],first_split=a['split'],second=b['id'],second_split=b['split'],phash_hamming=int((hashes[i]!=hashes[j]).sum()),thumbnail_correlation=corr,thumbnail_mae=float(np.mean(np.abs(aa-bb)))))
 out=dict(method='32x32 grayscale LANCZOS thumbnail; top-left8x8 DCT minus DC; threshold median; Hamming<=4; cross-partition or cross-collection pairs only',candidates=candidates,limitations='A negative screen cannot prove independent structures or exclude partial crops, rotations and local overlap; positive candidates need review before exclusion')
 (root/'research/near_duplicate_screen.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main(sys.argv[1])
