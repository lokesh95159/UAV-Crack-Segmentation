"""Analytical convolution MAC counts at1x3x512x512; excludes normalization, pooling, interpolation and elementwise operations."""
import json,sys
from pathlib import Path
import torch
from models import build

def main(root):
 torch.set_num_threads(2);out={}
 for v in ['standard','separable','dsu_s16','enhanced']:
  m=build(v).eval();counts=[]
  def hook(layer,inputs,output):
   counts.append(int(output.numel()*(layer.in_channels//layer.groups)*layer.kernel_size[0]*layer.kernel_size[1]))
  handles=[layer.register_forward_hook(hook) for layer in m.modules() if isinstance(layer,torch.nn.Conv2d)]
  with torch.inference_mode():m(torch.zeros(1,3,512,512))
  out[v]=dict(parameters=sum(p.numel() for p in m.parameters()),convolution_macs=sum(counts),convolution_gmacs=sum(counts)/1e9,executed_conv_layers=len(counts),input_shape=[1,3,512,512],note='Analytical multiply-accumulate count for executed Conv2d layers; main-head inference only; excludes other operations; not a timing or energy measurement')
  for h in handles:h.remove()
 (Path(root)/'results/complexity.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main(sys.argv[1])
