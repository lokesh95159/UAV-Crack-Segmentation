"""Native-resolution inference. Exports an uncalibrated image-space descriptor, never severity."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch
from models import build
from train import predict

def main(a):
 ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False);model=build(ck['variant']);model.load_state_dict(ck['state']);device=torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu');model.to(device);x=np.array(Image.open(a.image).convert('RGB'));input_x=np.array(Image.fromarray(x).convert('L').convert('RGB')) if ck.get('input_mode')=='grayscale' else x;p=predict(model,[(input_x,np.zeros(x.shape[:2],np.uint8),Path(a.image).name)],device)[0];b=p>=ck['threshold'];root=Path(a.output);root.mkdir(exist_ok=True,parents=True);Image.fromarray((b*255).astype(np.uint8)).save(root/'mask.png');overlay=x.copy();overlay[b]=(0.4*overlay[b]+.6*np.array([255,0,0])).astype(np.uint8);Image.fromarray(overlay).save(root/'overlay.png');lab,n=ndi.label(b);sizes=np.bincount(lab.ravel())[1:];(root/'assessment.json').write_text(json.dumps(dict(variant=ck['variant'],seed=ck['seed'],threshold=ck['threshold'],positive_pixel_fraction=float(b.mean()),component_count=int(n),largest_component_pixels=int(sizes.max()) if len(sizes) else 0,width_mm=None,engineering_severity=None,interpretation='Uncalibrated image-space descriptors; engineer review and independent validation required'),indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--image',required=True);p.add_argument('--output',default='inference');main(p.parse_args())
