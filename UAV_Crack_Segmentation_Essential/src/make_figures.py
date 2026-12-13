"""Publication figures from measured histories, frozen predictions and archived counts."""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from train import load_manifest
NAMES={'standard':'Small U-Net','separable':'Separable','dsu_s16':'DSU-S16','enhanced':'Enhanced'}
COLORS=['#7c8fa1','#1f77a4','#c28b3e','#26754a']

def main(project):
 root=Path(project);r=root/'results';fdir=root/'figures';fdir.mkdir(exist_ok=True);agg=json.loads((r/'aggregate.json').read_text());runs=json.loads((r/'evaluation_summary.json').read_text());data=load_manifest(root/'research/dataset_manifest.json');variants=list(NAMES)
 plt.rcParams.update({'font.family':'Arial','font.size':13,'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':13,'axes.labelsize':13,'legend.fontsize':12,'svg.fonttype':'none','ps.fonttype':42})
 def save(fig,name):
  fig.savefig(fdir/(name+'.png'),dpi=600,bbox_inches='tight',facecolor='white');
  if name not in ['Fig6_cross_domain_examples','Fig7_uav_failures']:
   fig.savefig(fdir/(name+'.svg'),bbox_inches='tight',facecolor='white');fig.savefig(fdir/(name+'.eps'),bbox_inches='tight',facecolor='white')
  plt.close(fig)
 # Protocol: original vector schematic with no photographs.
 f,ax=plt.subplots(figsize=(9,5.1));ax.set(xlim=(0,9),ylim=(0,5.1));ax.axis('off')
 boxes=[(.1,3.95,2.6,.85,'UAV75\n50 train / 10 val / 15 test'),(3.2,3.95,2.6,.85,'DeepCrack\n238 train / 50 val / 236 test'),(6.3,3.95,2.5,.85,'CrackForest\n117 external test images'),(1.65,2.35,3.55,.8,'Joint training: 1,200 updates\nUAV adaptation: 300 updates\n4 models x 3 seeds'),(1.65,.8,3.55,.8,'Validation-only selection\nCheckpoint + threshold\nLock all 12 checkpoints'),(6.1,.8,2.7,.8,'Three-collection test\nReport every seed')]
 for x,y,w,h,t in boxes:ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.03',fc='#edf3f8',ec='#284c67'));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=10)
 for a,b in [((1.4,3.9),(2.5,3.2)),((4.5,3.9),(4.1,3.2)),((3.4,2.3),(3.4,1.65)),((5.3,1.2),(6.05,1.2)),((7.5,3.9),(7.5,1.65))]:ax.add_patch(FancyArrowPatch(a,b,arrowstyle='->',mutation_scale=13,color='#284c67'))
 ax.text(6.2,2.8,'No external images\nin optimization or selection',fontsize=12,color='#333333');save(f,'Fig1_protocol')
 # Enhanced architecture, original rendering of code.
 f,ax=plt.subplots(figsize=(9.3,5.3));ax.set(xlim=(0,9.3),ylim=(0,5.3));ax.axis('off')
 boxes=[(.1,4.25,1.2,.7,'Luminance x3\nnative scale'),(1.65,4.25,1.6,.7,'Dense stem\n16 channels'),(3.65,4.25,1.7,.7,'Decoder 1\n16 channels'),(5.8,4.25,1.5,.7,'Main head\n1 crack logit'),(1.65,2.85,1.6,.7,'Residual sep\n32 channels'),(3.65,2.85,1.7,.7,'Decoder 2\n32 channels'),(5.8,2.85,1.5,.7,'Auxiliary head\ntraining only'),(1.65,1.5,1.6,.7,'Residual sep\n64 channels'),(3.65,1.5,1.7,.7,'Decoder 3\n64 channels'),(1.65,.1,3.7,.75,'128-channel bottleneck + parallel\ndilation 1 / 2 / 4 and residual fusion')]
 for x,y,w,h,t in boxes:ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.03',fc='#edf3f8',ec='#284c67'));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=10)
 for a,b in [((1.35,4.6),(1.6,4.6)),((2.45,4.2),(2.45,3.6)),((2.45,2.8),(2.45,2.25)),((2.45,1.45),(2.45,.9)),((4.5,.9),(4.5,1.45)),((4.5,2.25),(4.5,2.8)),((4.5,3.6),(4.5,4.2)),((3.3,4.6),(3.6,4.6)),((3.3,3.2),(3.6,3.2)),((3.3,1.85),(3.6,1.85)),((5.4,4.6),(5.75,4.6)),((5.4,3.2),(5.75,3.2))]:ax.add_patch(FancyArrowPatch(a,b,arrowstyle='->',mutation_scale=12,color='#284c67'))
 ax.text(6,1.75,'Group normalization\nBilinear upsampling\nEncoder skip concatenation\n120,370 trainable parameters',va='center',fontsize=10);save(f,'Fig2_architecture')
 # Histories, retain both loss and balanced validation mean.
 f,axs=plt.subplots(1,2,figsize=(9.1,3.5),layout='constrained')
 for v,col in zip(variants,COLORS):
  hs=[json.loads((r/f'{v}_seed{s}/history.json').read_text()) for s in [17,42,2026]];loss=np.array([[a['train_loss'] for a in h] for h in hs]);vals=np.array([[a['val_score'] for a in h if 'val_score' in a] for h in hs]);ep=np.arange(1,len(hs[0])+1);ev=np.array([a['epoch'] for a in hs[0] if 'val_score' in a])
  axs[0].plot(ep,loss.mean(0),label=NAMES[v],color=col);axs[1].plot(ev,vals.mean(0),label=NAMES[v],color=col);axs[1].fill_between(ev,vals.mean(0)-vals.std(0,ddof=1),vals.mean(0)+vals.std(0,ddof=1),color=col,alpha=.12)
 axs[0].set(xlabel='Adaptation epoch (15 updates)',ylabel='Training objective');axs[1].set(xlabel='Epoch',ylabel='UAV validation F1',ylim=(0,1));axs[0].legend(frameon=False)
 for ax in axs:ax.grid(alpha=.2)
 save(f,'Fig3_learning')
 # Primary results: every point visible, SD over seeds.
 f,axs=plt.subplots(1,3,figsize=(10.1,3.5),layout='constrained')
 for ax,ds,title in zip(axs,['uav75','deepcrack','cfd'],['UAV75 (15 test)','DeepCrack (236 test)','CrackForest (117 external)']):
  for i,(v,col) in enumerate(zip(variants,COLORS)):
   a=agg[v]['domains'][ds]['f1'];ax.bar(i,a['mean'],color=col,alpha=.7,width=.65);ax.errorbar(i,a['mean'],yerr=a['sd'],fmt='none',color='black',capsize=3,lw=1);ax.scatter(i+np.array([-.12,0,.12]),a['values'],c='black',s=13,zorder=4)
  ax.set(title=title,ylim=(0,1),ylabel='Exact-pixel crack F1');ax.set_xticks(range(4),['Small\nU-Net','Sep.','DSU-\nS16','Enhanced']);ax.tick_params(axis='x',labelsize=10);ax.grid(axis='y',alpha=.2)
 save(f,'Fig4_repeated_f1')
 f,axs=plt.subplots(1,3,figsize=(9.5,3.3),layout='constrained')
 for ax,ds,title in zip(axs,['uav75','deepcrack','cfd'],['UAV75','DeepCrack','CrackForest external']):
  for v,col in zip(variants,COLORS):
   d=agg[v]['domains'][ds];ax.scatter(d['recall']['values'],d['precision']['values'],color=col,label=NAMES[v],s=30,alpha=.8);ax.scatter(d['recall']['mean'],d['precision']['mean'],marker='x',s=90,lw=2,color=col)
  ax.set(title=title,xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1));ax.grid(alpha=.2)
 handles,labels=axs[-1].get_legend_handles_labels();f.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.12),ncol=4,frameon=False,fontsize=12);save(f,'Fig5_precision_recall')
 # Qualitative comparison: median enhanced image by per-image F1, seed42 in every domain.
 chosen=[]
 for ds in ['uav75','deepcrack','cfd']:
  per=json.loads((r/'enhanced_seed42'/f'{ds}_per_image.json').read_text());chosen.append((ds,sorted(per,key=lambda d:d['f1'])[len(per)//2]['image']))
 def montage(cases,name):
  f,axs=plt.subplots(len(cases),4,figsize=(9.6,2.65*len(cases)),layout='constrained',squeeze=False)
  for ridx,(ds,imname) in enumerate(cases):
   x,y,_=next(a for a in data[ds+'/test'] if a[2]==imname);p=np.array(Image.open(r/'enhanced_seed42/predictions'/ds/(imname.split('/')[-1]+'.png')))>0;d=np.array(Image.open(r/'dsu_s16_seed42/predictions'/ds/(imname.split('/')[-1]+'.png')))>0
   for j,a in enumerate([x,y,d,p]):axs[ridx,j].imshow(a,cmap='gray',vmin=0,vmax=1 if j else 255,interpolation='nearest');axs[ridx,j].set_axis_off()
   axs[ridx,0].set_title(ds.upper()+'\n'+imname.split('/')[-1],fontsize=12)
   for j,title in enumerate(['Input','Reference','DSU-S16','Enhanced']):
    if j or ridx==0:axs[ridx,j].set_title(title if j else axs[ridx,j].get_title(),fontsize=12)
  save(f,name)
 montage(chosen,'Fig6_cross_domain_examples')
 per=json.loads((r/'enhanced_seed42/uav75_per_image.json').read_text());ordered=sorted(per,key=lambda d:d['f1']);montage([('uav75',ordered[i]['image']) for i in [0,len(per)//2,-1]],'Fig7_uav_failures')
 (fdir/'selection.json').write_text(json.dumps({'cross_domain_medians_seed42':chosen,'uav_worst_median_best_seed42':[ordered[i]['image'] for i in [0,len(per)//2,-1]],'selection_rule':'Fixed median and worst/median/best rules; not manual aesthetic selection'},indent=2))
 # Empirical efficiency, no claim latency inferred from params.
 f,axs=plt.subplots(1,2,figsize=(8.6,3.4),layout='constrained');x=np.arange(4)
 axs[0].bar(x,[agg[v]['parameters']/1000 for v in variants],color=COLORS);axs[0].set(ylabel='Trainable parameters (thousands)');axs[0].set_yscale('log')
 for i,v in enumerate(variants):
  vals=[q['latency_median_ms'] for q in runs if q['variant']==v];axs[1].bar(i,np.mean(vals),color=COLORS[i]);axs[1].scatter(i+np.array([-.12,0,.12]),vals,c='black',s=12)
 axs[1].set(ylabel='Median forward latency (ms)')
 for ax in axs:ax.set_xticks(x,['Small\nU-Net','Sep.','DSU-S16','Enhanced']);ax.tick_params(axis='x',labelsize=10);ax.grid(axis='y',alpha=.2)
 save(f,'Fig8_efficiency')
 print('Eight600dpi figures and SVG sources created from12 measured runs')
if __name__=='__main__':main(sys.argv[1])
