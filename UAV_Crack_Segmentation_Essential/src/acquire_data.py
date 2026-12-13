"""Fetch pinned canonical sources for non-commercial research. Raw datasets are not distributed with the package."""
import argparse,concurrent.futures,hashlib,json,shutil,urllib.request,zipfile
from pathlib import Path
REVS={'uav75':'eb552d046fe50b3325e89644aa9ae75e7bc7cbcc','deepcrack':'8202a60701068645c883ed68b95fd3f30914d90c','cfd':'ed57c2d96754e6c7d105805cd29aeeb3a799f267'}
def fetch(url,path):
 path.parent.mkdir(parents=True,exist_ok=True)
 with urllib.request.urlopen(url,timeout=120) as r,path.open('wb') as f:shutil.copyfileobj(r,f)
 return dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),url=url)
def unzip(path,dest):
 dest.mkdir(exist_ok=True,parents=True)
 with zipfile.ZipFile(path) as z:
  for name in z.namelist():
   target=(dest/name).resolve()
   if not target.is_relative_to(dest.resolve()):raise ValueError('Unsafe archive path')
  z.extractall(dest)
def acquire(root):
 root=Path(root);root.mkdir(exist_ok=True,parents=True);downloads=[];repo='ben-z-original/uav75';rev=REVS['uav75']
 tree=json.load(urllib.request.urlopen(f'https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1'))
 files=[x['path'] for x in tree['tree'] if x['type']=='blob' and (x['path'].split('/')[0] in ['train_img','train_lab','val_img','val_lab','test_img','test_lab'] or x['path'] in ['LICENSE','README.md'])]
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:downloads+=list(ex.map(lambda p:fetch(f'https://raw.githubusercontent.com/{repo}/{rev}/{p}',root/'uav75'/p),files))
 z=root/'DeepCrack.zip';downloads.append(fetch(f'https://raw.githubusercontent.com/yhlleo/DeepCrack/{REVS["deepcrack"]}/dataset/DeepCrack.zip',z));unzip(z,root/'DeepCrack');z.unlink()
 z=root/'CFD.zip';downloads.append(fetch(f'https://codeload.github.com/cuilimeng/CrackForest-dataset/zip/{REVS["cfd"]}',z));unzip(z,root/'cfd');z.unlink()
 (root/'acquisition.json').write_text(json.dumps(dict(revisions=REVS,downloads=downloads),indent=2));print('Pinned datasets acquired. Respect source non-commercial research terms.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--destination',default='data');acquire(p.parse_args().destination)
