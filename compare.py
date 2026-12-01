"""Generate the comparisons used by the paper and poster."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from sklearn.metrics import confusion_matrix
root=Path(__file__).resolve().parent
res=root/'results'
paper=root/'paper'
figdir=paper/'figures'
figdir.mkdir(parents=True,exist_ok=True)
models=['lstm','tiny','base']
names=['BiLSTM','BERT-Tiny','BERT-base']
colors=['#146664','#b66b37','#324c87']
def load(name):
    return json.loads((res/(name+'.json')).read_text())
stats={m:load(m) for m in models}
analysis=load('analysis')
tables={m:pd.read_csv(res/(m+'.csv')).set_index('id').sort_index() for m in models}
for m in models:
    s=stats[m]; d=tables[m]
    s['seconds']=sum(e['train_seconds'] for e in s['history'])
    s['correct']=int((d.label==d.prediction).sum())
    s['truncated']=100*(d.token_count>(96 if m=='lstm' else 94)).mean()
    s['median_length']=int(d.token_count.median())
    s['peak']=s['history'][s['best_epoch']-1][s['best_window']]
    s['positive_recall']=s['confusion'][1][1]/12500
    s['negative_recall']=s['confusion'][0][0]/12500
    assert s['correct']==np.trace(confusion_matrix(d.label,d.prediction)) and abs(s['correct']/25000-s['accuracy'])<1e-8
pair=analysis['pairs']['lstm_base']
first=stats['lstm']; last=stats['base']
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans','pdf.fonttype':42,'text.color':'#203440'})
def finish(fig,name):
    fig.tight_layout(pad=.45)
    for ext in ['png','pdf']:fig.savefig(figdir/f'{name}.{ext}',dpi=230,bbox_inches='tight')
    plt.close(fig)
fig,ax=plt.subplots(figsize=(4.5,1.95))
ax.axis('off')
for x,y,w,h,label,fill in [(.26,.71,.48,.20,'50,000 labeled reviews','#ddebe5'),(.03,.34,.44,.2,'25,000 official train','#e4eef1'),(.54,.34,.43,.2,'25,000 official test','#f6e9dd')]:
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.009',fc=fill,ec='none'))
    ax.text(x+w/2,y+h/2,label,ha='center',va='center')
for xy,start in [((.25,.55),(.42,.71)),((.75,.55),(.59,.71))]:
    ax.annotate('',xy,start,arrowprops=dict(arrowstyle='->',color='#557075'))
ax.text(.25,.16,'22,500 fit  /  2,500 select',ha='center')
ax.text(.75,.16,'12,500 per class',ha='center')
finish(fig,'split')
fig,ax=plt.subplots(figsize=(4.8,2.15)); ax.axis('off')
for i,(title,middle,end) in enumerate([('BiLSTM','100d GloVe','2 recurrent layers'),('BERT-Tiny','WordPiece','2 encoder layers'),('BERT-base','WordPiece','12 encoder layers')]):
    left=.006+i/3
    ax.add_patch(FancyBboxPatch((left,.12),.307,.69,boxstyle='round,pad=.008',fc=['#dcece6','#f5e9df','#e2e8f4'][i],ec='none'))
    ax.text(left+.153,.64,title,weight='bold',ha='center',color=colors[i])
    ax.text(left+.153,.44,middle,ha='center',fontsize=8)
    ax.text(left+.153,.29,end,ha='center',fontsize=8)
ax.text(.5,.92,'Same review IDs and input width',ha='center',weight='bold')
finish(fig,'architectures')
fig,ax=plt.subplots(figsize=(4.5,2.35))
for i,m in enumerate(models):
    h=stats[m]['history']; ep=[e['epoch'] for e in h]
    for k,style in [('head','--'),('tail','-')]:
        ax.plot(ep,[100*e[k] for e in h],color=colors[i],marker=['o','s','^'][i],linestyle=style,label=names[i]+' '+k)
ax.set(xticks=[1,2,3],xlabel='Training epoch',ylabel='Validation accuracy (%)')
ax.legend(fontsize=6.4,ncol=2,frameon=False);ax.grid(axis='y',alpha=.18);finish(fig,'val_all')
fig,ax=plt.subplots(figsize=(4.5,2.5))
groups=['Under 100 words','100–299 words','300+ words']
for i,m in enumerate(models):
    ax.plot(range(3),[analysis['groups'][g][m]*100 for g in groups],marker=['o','s','^'][i],label=names[i],color=colors[i],lw=2)
ax.set(xticks=range(3),xticklabels=['<100','100–299','≥300'],xlabel='Words in original review',ylabel='Test accuracy (%)')
ax.legend(frameon=False,fontsize=8);ax.grid(axis='y',alpha=.2);finish(fig,'length_all')
fig,ax=plt.subplots(figsize=(4.5,2.5))
vals=[pair[k] for k in ['both_correct','left_only','right_only','both_wrong']]
ax.barh(range(4),vals,color=['#b3d0c4',colors[0],colors[2],'#798799'])
ax.set(yticks=range(4),yticklabels=['Both correct','Only BiLSTM correct','Only BERT-base correct','Both wrong'],xlabel='Test reviews',xlim=(0,25500))
for i,v in enumerate(vals):ax.text(v+240,i,f'{v:,}',va='center')
ax.invert_yaxis();finish(fig,'paired_all')
fig,ax=plt.subplots(figsize=(4.65,2.35))
ax.barh(range(3),[stats[m]['accuracy']*100 for m in models],color=colors,height=.52)
ax.set(yticks=range(3),yticklabels=names,xlim=(0,103),xlabel='Test accuracy (%)')
for i,m in enumerate(models):ax.text(100*stats[m]['accuracy']+1,i,f"{stats[m]['accuracy']*100:.2f}%",va='center',weight='bold')
ax.invert_yaxis();ax.axvline(90,ls=':',color='#555',lw=.8);finish(fig,'accuracy_all')
env=Environment(loader=FileSystemLoader(paper),variable_start_string='<<',variable_end_string='>>',comment_start_string='<#',comment_end_string='#>',block_start_string='<%',block_end_string='%>',undefined=StrictUndefined,autoescape=False)
env.filters.update(pct=lambda x:f'{100*x:.2f}',num=lambda x:f'{x:,}',f2=lambda x:f'{x:.2f}',f4=lambda x:f'{x:.4f}')
keys=['neg/1961_1.txt','pos/7357_10.txt','neg/8069_4.txt','neg/10678_2.txt']
case={k:{m:float(tables[m].loc[k,'positive_probability']) for m in models} for k in keys}
ctx=dict(stats=stats,groups=analysis['groups'],pair=pair,case=case,models=models,names=dict(zip(models,names)),base=last,lstm=first,tiny=stats['tiny'])
(paper/'report.tex').write_text(env.get_template('report.template').render(**ctx))

benchmark = load("robustness")
bench = benchmark["results"]
limits = {"latency": 25, "accuracy": 85}
eligible_latency = [m for m in models if bench[m]["p95_ms"] <= limits["latency"]]
eligible_accuracy = [m for m in models if 100 * stats[m]["accuracy"] >= limits["accuracy"]]
budgets = {
    "latency": ctx["names"][max(eligible_latency, key=lambda m: stats[m]["accuracy"])] if eligible_latency else None,
    "accuracy": ctx["names"][min(eligible_accuracy, key=lambda m: bench[m]["checkpoint_mib"])] if eligible_accuracy else None,
}
families = list(bench["base"]["probes"])
ctx.update(benchmark=benchmark, bench=bench, limits=limits, budgets=budgets, families=families)
(paper / "robustness.tex").write_text(env.get_template("robustness.template").render(**ctx))
