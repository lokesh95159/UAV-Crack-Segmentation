"""Compare scientific inputs independently of machine-specific paths and PNG compression."""
import argparse,json
from pathlib import Path

def main(a):
 fields=['id','dataset','split','group','image_pixel_sha256','binary_mask_sha256','shape','positive_pixels','total_pixels']
 def canonical(path):
  rows=json.loads(Path(path).read_text())['images'];return {r['id']:{k:r[k] for k in fields} for r in rows}
 reference=canonical(a.reference);current=canonical(a.current);assert reference.keys()==current.keys(),'Retained image ids differ';bad=[k for k in reference if reference[k]!=current[k]];assert not bad,('Inputs or split definitions differ',bad)
 print(f'PASS:{len(reference)} image/target pairs, target definitions and split/group assignments match the archived reference')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reference',default='research/reference_manifest.json');p.add_argument('--current',default='research/dataset_manifest.json');main(p.parse_args())
