"""Render editable-source, vector PDF figures from the snapshot and archived estimates.
Run with python paper/draw.py. The local manuscript can compile without Python.
"""
from pathlib import Path
import sys, re
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import linkage, fcluster
base = Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'code'))
import common_data as cd
cd.verify_archive()
fonts={f.name for f in fm.fontManager.ttflist}
face=next(f for f in ['Microsoft YaHei','Noto Sans CJK SC','PingFang SC','SimHei'] if f in fonts)
from palette import (INK as ink, SUB as muted, BLUE as blue, TEAL as sea, ORANGE as rust,
                     SLATE as lav, OCHRE as gold, GRID as pale, NEUTRAL, DIVERGING, tint, text_on)
mpl.rcParams.update({'font.family':['DejaVu Sans',face],'font.size':8,'axes.unicode_minus':False,
 'pdf.fonttype':42,'pdf.use14corefonts':False,'axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'axes.spines.bottom':True,'text.color':ink,'axes.labelcolor':muted,
 'xtick.color':muted,'ytick.color':ink,'xtick.major.size':0,'ytick.major.size':0,
 'xtick.labelsize':7.6,'ytick.labelsize':8,'legend.frameon':False,'lines.linewidth':1.3})
W=6.30
(base/'figures').mkdir(exist_ok=True)
def save(f,i):
 f.savefig(base/'figures'/f'f{i}.pdf',metadata={'CreationDate':None})
 plt.close(f)
def grid(a,axis='x'):
 a.set_axisbelow(True);a.grid(axis=axis,color=pale,lw=.55)
def head(f,x,t): f.text(x,.963,t,fontsize=8.6,va='top',weight='bold')
def rows(k):
 return [s for s in next((base/'tables').glob(f'tab{k:02}*')).read_text(encoding='utf-8-sig').splitlines() if ' & ' in s and s.count('$')>3]
def nth(s,j):
 return float(re.search(r'[-+]?\d+\.?\d*',s.split(' & ')[j])[0])
core=cd.load_core4();c=core['main']
assert c.shape==(54,4)
x=c.loc[['claude-sonnet-5-5_max','kimi-k3.1-pro-together_max']].values*100
assert np.allclose(x.mean(1),[75.27,75.35],atol=.005)

from matplotlib.patches import Rectangle
from matplotlib import patheffects as pe
from scipy.stats import gaussian_kde
from matplotlib.lines import Line2D
import importlib
import matplotlib.ticker as mt
from matplotlib.colors import to_rgb
mpl.rcParams.update({'axes.linewidth':.6,'axes.edgecolor':tint(muted,.57),'axes.labelpad':3,
 'legend.handletextpad':.45,'legend.borderaxespad':.1,'legend.columnspacing':1.1,
 'xtick.major.pad':3.5,'ytick.major.pad':3.5,'axes.labelsize':7.6,'ytick.labelsize':7.4,'xtick.labelsize':7.4})
lite=tint(blue,.07)
def legend(a,n=2,y=1.06,fs=7.3):
 a.legend(loc='lower center',bbox_to_anchor=(.5,y),ncol=n,fontsize=fs,handlelength=1.5)
def mark(a,x,y,s,col=ink,size=7.3,**kw):
 a.text(x,y,s,color=col,size=size,va='center',path_effects=[pe.withStroke(linewidth=2.1,foreground='white')],**kw)
def hide(a):
 for sp in a.spines.values():sp.set_visible(False)
def paint(a,arr,xx,yy,l,fmt,fs=7.1,cols=None):
 hide(a);cols=cols or DIVERGING
 cmap=LinearSegmentedColormap.from_list('n',cols)
 n,m=arr.shape
 for (i,j),v in np.ndenumerate(arr):
  fc=cmap(np.clip(.5+v/(2*l),0,1))
  a.add_patch(Rectangle((j-.486,i-.48),.972,.96,color=fc,lw=0))
  a.text(j,i,format(v,fmt).replace('-0.00','0.00'),ha='center',va='center',fontsize=fs,color=text_on(fc))
 a.set(xlim=(-.5,m-.5),ylim=(n-.5,-.5),xticks=range(m),xticklabels=xx,yticks=range(n),yticklabels=yy);a.xaxis.tick_top()
 a.tick_params(axis='both',pad=3)
# 1. A pair of profiles with nearly equal aggregate scores, shown against the full sample.
f=plt.figure(figsize=(3.03,2.22));a=f.add_axes([.125,.18,.85,.63])
idx=[0,1,2,3]; v=np.c_[c.values*100,c.values.mean(axis=1)*100]
grid(a,'y')
for i in range(5):
 a.axvline(i,color=tint(muted,.39),lw=.55,zorder=1)
a.plot(range(5),v.T,color=tint(muted,.48),alpha=.36,lw=.54,zorder=2)
a.fill_between([2,3],x[0,2:],x[1,2:],alpha=.09,color=blue)
for i,(name,col,m) in enumerate([('Claude Sonnet 5.5',blue,'o'),('Kimi K3.1 Pro',rust,'D')]):
 t=np.r_[x[i],x[i].mean()]
 a.plot(range(5),t,color=col,lw=1.45,marker=m,ms=4.7 if i==0 else 3.7,mew=.6,mec='white',label=name,zorder=6)
 for j in [2,3,4]:
  above= (i==1 if j in [2,4] else i==0)
  val=f'{t[j]:.2f}' if j==4 else f'{t[j]:.1f}'
  mark(a,j+(.03 if j==4 else 0),t[j]+((10 if above else -12) if j==4 else (9 if above else -9)),val,col,size=7.5,ha='right' if j==4 else 'center',weight='bold',zorder=8)
a.set(xlim=(-.075,4.11),ylim=(-1,106),xticks=range(5),xticklabels=['科学','数学','问答','棋局','均分'],yticks=[0,25,50,75,100],yticklabels=['0','25','50','75','100%'])
a.get_xticklabels()[-1].set_weight('bold');a.spines['bottom'].set_visible(False)
legend(a,2,1.05,7.2);save(f,1)
# 2. Measured scores and a simulated sampling distribution, not a fitted reference band.
def score(z):
 z=(z-z.mean(0))/z.std(0);p=np.linalg.eigh(z.T@z)[1][:,-1];return z@p*np.sign(p.sum())
m=c.values;ref=score(m);ii,jj=np.triu_indices(len(m),1)
def swaps(u):return int(((u[ii]-u[jj])*(ref[ii]-ref[jj])<0).sum())
rng=np.random.default_rng(20261115);err=core['stderr_main'][cd.CORE4_COLS].values
sim=np.array([swaps(score(np.clip(m+rng.normal(0,err),0,1))) for _ in range(1000)])
print('sim',np.percentile(sim,[2.5,50,97.5]))
assert np.allclose(np.percentile(sim,[2.5,50,97.5]),[60,84,111],atol=.51)
f=plt.figure(figsize=(W,2.43));head(f,.006,'(a)   得分分布与上界');head(f,.503,'(b)   逆序对数的模拟分布及四种汇总规则')
a=f.add_axes([.092,.185,.356,.62]);b=f.add_axes([.598,.185,.382,.62]);grid(a)
for i,v in enumerate(m.T*100):
 xx=np.linspace(v.min(),v.max(),200);yy=gaussian_kde(v)(xx);yy=yy/yy.max()*.37
 col=[blue,rust,sea,lav][i]
 a.fill_between(xx,i-.035,i-.035-yy,color=col,alpha=.26,lw=0)
 a.plot(xx,i-.035-yy,color=col,lw=1)
 a.scatter(v,i+np.random.default_rng(i+22).uniform(.07,.34,len(v)),s=6.5,color=col,alpha=.61,lw=.15,ec='white',zorder=2)
 l,mid,h=np.percentile(v,[25,50,75]);a.plot([l,h],[i,i],c=col,lw=2.7,solid_capstyle='round')
 a.scatter(mid,i,s=15,ec=ink,fc='white',lw=.85,zorder=4)
a.set(xlim=(0,102),ylim=(3.53,-.57),yticks=range(4),yticklabels=['科学推理','竞赛数学','事实问答','策略棋局'],xticks=[0,20,40,60,80,100],xlabel='实测得分（%）')
a.axvline(95,lw=.7,c=rust,ls='--')
b.set(xlim=(0,135),ylim=(0,.052),xticks=[0,20,40,60,80,100,120],xlabel='逆序对数（共 1,431 对）',yticks=[0,.01,.02,.03,.04],yticklabels=['0','.01','.02','.03','.04'])
grid(b,'y')
b.hist(sim,bins=np.arange(32,138,4),density=True,color=tint(blue,.31),edgecolor='white',lw=.48)
xs=np.linspace(30,135,400);b.plot(xs,gaussian_kde(sim)(xs),color=blue,lw=1.3)
b.axvline(84,c=blue,ls='--',lw=.9,ymax=.8)
b.annotate('',(60,.044),(111,.044),arrowprops=dict(arrowstyle='|-|',shrinkA=0,shrinkB=0,color=blue,lw=.9))
mark(b,85.5,.049,'95% 区间  60–111',blue,7.2,ha='center')
for j,(v,y,lab,tx) in enumerate([(6,.035,'标准化均分  6',2),(49,.024,'Logit-PC1  49',7),(59,.011,'原始均分  59',15),(100,.033,'协方差 PC1',98)]):
 b.vlines(v,0,y-.003,lw=.75,ls=':',color=rust)
 b.scatter(v,0,s=21,marker='^',color=rust,clip_on=False,zorder=6)
 mark(b,tx,y,lab,rust,6.9,ha='left')
mark(b,100,.027,'100',rust,6.9)
mark(b,84,.038,'84',blue,7.3,ha='center',weight='bold')
b.set_ylabel('概率密度',labelpad=2)
save(f,2)
# 3. One row per benchmark. Scales for pattern coefficients and variance shares are distinct.
lines=[s for s in rows(6) if not s.startswith('基准') and s[0]!=' ']
order=[0,3,4,5,6,1,2,8,9,7]
z=np.array([[nth(s,i) for i in [1,2,3,10]] for s in lines])[order];assert z.shape==(10,4)
f=plt.figure(figsize=(W,2.98))
head(f,.005,'(a)   斜交模式载荷');head(f,.348,'(b)   共同方差构成');head(f,.635,'(c)   跨域典型相关')
a=f.add_axes([.107,.107,.205,.701]);b=f.add_axes([.343,.107,.223,.701]);d=f.add_axes([.711,.166,.259,.642])
paint(a,z[:,:3],['F1','F2','F3'],['科学推理','前沿物理','科学编程','抽象推理','决策推理','竞赛数学','前沿数学','策略棋局','策略谜题','事实问答'],1,'.2f',7.35)
for y in (4.5,8.5):a.axhline(y,lw=1.4,c='white')
b.barh(range(10),z[:,3],height=.72,color=blue,label='通用')
b.barh(range(10),1-z[:,3],left=z[:,3],height=.72,color=tint(rust,.68),label='领域')
for j,q in enumerate(z[:,3]): b.text(.04,j,f'{100*q:.0f}%',ha='left',va='center',color='white',size=6.8,weight='bold')
b.set(ylim=(9.5,-.5),xlim=(0,1),yticks=[],xticks=[0,.5,1],xticklabels=['0','50','100%'])
hide(b);legend(b,2,1,7.0)
u=np.array([.806,.310,.928,.403,.980,.605]);v=np.array([.758,.318,.879,.254,.960,-.015])
y=np.array([0,1,2.65,3.65,5.3,6.3])
d.set(ylim=(6.95,-.53),xlim=(-.095,1.059),xticks=[0,.5,1],yticks=y,yticklabels=['四项  Ⅰ','Ⅱ','六项  Ⅰ','Ⅱ','十项  Ⅰ','Ⅱ'])
grid(d);d.axvline(0,color=tint(muted,.8),lw=.7)
for j in (1.82,4.47):d.axhline(j,c=pale,lw=.6)
d.hlines(y,u,v,color=tint(muted,.52),lw=2.2)
d.scatter(u,y,s=25,fc='white',ec=blue,lw=1.2,label='样本内',zorder=4)
d.scatter(v,y,s=20,color=rust,marker='D',label='留出',zorder=5)
for val,j in zip(v,y):
 mark(d,val+(.082 if val<.45 else -.095),j+(.29 if j in [3.65,6.3] else 0),f'{val:.3f}',rust,6.7,ha='left' if val<.45 else 'right',zorder=7)
legend(d,2,1,6.8);d.set_xlabel('相关系数');save(f,3)

# 4. Model-level coordinates and lab-level profiles, computed from the same complete cases.
r=cd.load_eci_residuals();d=r['resid9_cc'];lab=r['meta9_cc'].organization
gr=d.groupby(lab);n=gr.size().sort_values(ascending=False);n=n[n>=3]
assert list(n)==[17,12,7,4,3]
z=((d-d.mean())/d.std()).values
ev,V=np.linalg.eigh(np.corrcoef(z.T));V=V[:,::-1][:,:2]
V*=np.sign(V[np.argmax(abs(V),axis=0),np.arange(2)])
pc=z@V
f=plt.figure(figsize=(W,2.85));head(f,.005,'(a)   模型残差的主成分投影');head(f,.408,'(b)   各实验室相对自身预期的平均偏差')
a=f.add_axes([.081,.191,.293,.597]);b=f.add_axes([.537,.221,.45,.483])
a.axhline(0,c=tint(muted,.53),ls='--',lw=.7);a.axvline(0,c=tint(muted,.53),ls='--',lw=.7)
palette=[blue,rust,sea,lav,gold]
for j,(name,ct) in enumerate(n.items()):
 xy=pc[lab.values==name];mx,my=xy.mean(0);col=palette[j];mk=['o','D','^','s','P'][j]
 a.scatter(*xy.T,color=col,s=15,marker=mk,lw=.4,ec='white',alpha=.87,zorder=3)
 for x1,y1 in xy:a.plot([mx,x1],[my,y1],lw=.55,c=col,alpha=.48,zorder=1)
 a.scatter(mx,my,marker=mk,s=65,ec='white',lw=.8,fc=col,zorder=4)
a.margins(.13);grid(a,'both');a.set_xlabel('PC1（34.36%）');a.set_ylabel('PC2（19.77%）')
a.xaxis.set_major_locator(mt.MaxNLocator(5,integer=True));a.yaxis.set_major_locator(mt.MaxNLocator(5,integer=True))
z=gr.mean().loc[n.index].values*100
paint(b,z,['科学','竞赛\n数学','决策','长程\n代理','数学\nⅠ','事实\n问答','棋局','策略','数学\nⅡ'],['']*5,20,'+.1f',6.4)
b.set_yticklabels([])
for j,(name,count) in enumerate(n.items()):
 col=palette[j];short='DeepMind' if j==2 else name
 b.text(-2.91,j,f'{short} ({count})',va='center',ha='left',fontsize=6.32,color=col,weight='bold')
 b.scatter(-3.15,j,c=col,marker=['o','D','^','s','P'][j],s=16,clip_on=False)
b.tick_params(axis='x',labelsize=6.8)
cb=f.add_axes([.577,.123,.353,.03])
for i,v in enumerate(np.linspace(-1,1,220)):
 c0=np.array(to_rgb(NEUTRAL));c1=np.array(to_rgb(rust if v<0 else blue));cb.axvspan(i,i+1,color=(1-abs(v))*c0+abs(v)*c1,lw=.6)
cb.set(xlim=(0,220),yticks=[],xticks=[0,110,220],xticklabels=['−20','0','+20 pp']);hide(cb)
save(f,4)
# 5. Display assignment and release year in the same projection. Silhouette scores quantify overlap.
b10=cd.load_broad10();raw=cd.mvn_em(cd.laplace_logit(b10['scores'].values))['X_completed']
zz=(raw-raw.mean(0))/raw.std(0,ddof=1)
lab=fcluster(linkage(zz,method='ward'),2,criterion='maxclust')
# Singular vectors can flip sign between LAPACK builds. Fix the PC2
# orientation by its largest absolute loading, matching the original figure.
directions=np.linalg.svd(zz,full_matrices=False)[2][:2].T
if directions[np.argmax(abs(directions[:,1])),1]>0: directions[:,1]*=-1
pc=zz@directions
if np.corrcoef(pc[:,0],zz.mean(1))[0,1]<0:pc[:,0]*=-1
if pc[lab==1,0].mean()>0: lab=3-lab
from sklearn.metrics import silhouette_samples
sil=silhouette_samples(zz,lab)
assert round(sil.mean(),2)==.45
print('Projection limits',pc.min(0),pc.max(0), 'sil < 0',sum(sil<0))
f=plt.figure(figsize=(W,2.57))
head(f,.002,'(a)   Ward 聚类');head(f,.365,'(b)   模型发布年份');head(f,.728,'(c)   样本轮廓系数')
for k,(labs,pos) in enumerate([(lab,.067),(b10['meta']['year'].values,.417)]):
 a=f.add_axes([pos,.181,.263,.605]);grid(a,'both')
 for i,g in enumerate(sorted(set(labs))):
  xx=pc[labs==g];color=([rust,blue] if k==0 else [lav,sea])[i];mk=['o','^'][i]
  a.scatter(*xx.T,s=15,marker=mk,edgecolors='white',lw=.38,fc=color,alpha=.87,label=(['组 1','组 2'][i] if not k else str(int(g)))+f' ({len(xx)})')
  a.scatter(*xx.mean(0),s=50,c=color,marker='X',lw=.7,edgecolors=ink,zorder=5)
 a.set(xticks=[-8,-4,0,4],xlim=(-10,6.8),ylim=(-2.35,2.35),yticks=[-2,-1,0,1,2],xlabel='PC1')
 if not k:a.set_ylabel('PC2',labelpad=1)
 legend(a,2,1.005,6.6)
a=f.add_axes([.749,.181,.228,.605]);grid(a)
n1=(lab==1).sum()
for i,g in enumerate([1,2]):
 v=np.sort(sil[lab==g]);yy=np.arange(len(v))+(n1+4)*i
 a.barh(yy,v,height=1.15,color=[rust,blue][i],edgecolor=[rust,blue][i],lw=.22)
a.set(ylim=(-2,88),yticks=[],xlim=(-.34,.84),xticks=[-.2,0,.4,.8],xlabel='轮廓系数')
a.axvline(0,c=ink,lw=.65);a.axvline(sil.mean(),lw=1,ls='--',color=ink)
a.text(.5,1.06,'平均值 0.45',transform=a.transAxes,fontsize=7.3,ha='center')
save(f,5)
# 6. Recreate actual out-of-organization predictions for every observed cell.
mod=importlib.import_module('01_core4_scale_cv')
v=mod.run_grouped_masked_cv(c,core['meta_main']['organization'].to_numpy(),'org_loo')
f=plt.figure(figsize=(W,2.86));head(f,.005,'(a)   线性 PCA1');head(f,.339,'(b)   Logit-PCA1');head(f,.68,'(c)   单项预测误差')
colors=[blue,rust,sea,lav];marks=['o','^','D','s'];names=['科学推理','竞赛数学','事实问答','策略棋局']
errs=[]
for k,mid in enumerate(['Linear_PCA1','Logit_PCA1_sigmoid']):
 q=v[v.method_id==mid];pr=q.prediction.values*100;print('Prediction range',pr.min(),pr.max())
 assert len(pr)==216 and np.count_nonzero((pr<0)|(pr>100))==[14,0][k]
 a=f.add_axes([.073+.326*k,.235,.228,.565]);grid(a,'both')
 a.axhspan(100,120,color=tint(rust,.115));a.axhspan(-21,0,color=tint(rust,.115))
 a.plot([0,100],[0,100],c=muted,lw=.9,ls=(0,(3,2)))
 m=[]
 for j,key in enumerate(cd.CORE4_COLS):
  t=q[q.benchmark==key]
  a.scatter(t.actual*100,t.prediction*100,alpha=.74,s=11,marker=marks[j],edgecolors='white',lw=.25,c=colors[j],label=names[j],zorder=4)
  m.append(100*np.sqrt(np.mean((t.prediction-t.actual)**2)))
 errs.append(m)
 a.set(xlim=(-3,103),ylim=(-19,116),xticks=[0,25,50,75,100],yticks=[0,25,50,75,100],xlabel='实测得分（%）')
 if not k:a.set_ylabel('预测得分（%）',labelpad=1)
 a.text(.5,1.06,'RMSE  %.2f    越界 %d 次'%([9.39,7.76][k],[14,0][k]),ha='center',transform=a.transAxes,size=7.15)
a=f.add_axes([.738,.235,.239,.565]);grid(a)
for j,(u,vv) in enumerate(np.array(errs).T):
 a.hlines(j,u,vv,color=colors[j],lw=1.4)
 a.scatter(vv,j,c=colors[j],marker='D',s=17,zorder=5)
 a.scatter(u,j,c='white',s=22,lw=1,ec=colors[j],zorder=4)
 a.text((u+vv)*.5,j-.27,f'{u:.1f} → {vv:.1f}',size=6.7,ha='center',va='center',color=colors[j],weight='bold')
a.set(ylim=(3.48,-.69),yticks=range(4),yticklabels=['科学','数学','问答','棋局'],xticks=[0,5,10,15],xlim=(-.4,16),xlabel='RMSE（百分点）')
a.text(.5,1.06,'线性 → Logit',ha='center',transform=a.transAxes,size=7.15)
f.legend(*f.axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.002),ncol=4,fontsize=7.4,markerscale=1.45,columnspacing=2.0,handlelength=1)
print('task errors',errs)
save(f,6)

# Protocol diagram: one fold with real cell values, cohort sizes and predictions.
target='claude-sonnet-5-5_max'
meta=core['meta_main']; org=meta.loc[target,'organization']; model=meta.loc[target,'model_group']
assert (meta.organization==org).sum()==9 and (meta.model_group==model).sum()==1
cv0=mod.run_grouped_masked_cv(c,meta.model_group.values,'lomo')
def one_pred(frame):
 t=frame[(frame.configuration==target)&(frame.benchmark=='simpleqa_verified')&(frame.method_id=='Logit_PCA1_sigmoid')]
 return float(t.prediction.iloc[0]*100)
est=[one_pred(cv0),one_pred(v)]
assert np.allclose(est,[73.13,70.16],atol=.005)
f=plt.figure(figsize=(W,2.1))
head(f,.00,'(a)   模型组留出');head(f,.327,'(b)   机构留出');head(f,.654,'(c)   单项遮蔽与重构')
def tile(a,x,y,w,h,fc,ec,lw=.6):
 a.add_patch(Rectangle((x,y),w,h,fc=fc,ec=ec,lw=lw))
for k in range(2):
 a=f.add_axes([.005+.32*k,.025,.301,.813]);a.set_xlim(0,1);a.set_ylim(0,1);a.axis('off')
 for col,t in enumerate(['科学','数学','问答','棋局']):a.text(.44+.15*col,.944,t,ha='center',size=7.0)
 for j,(s,y) in enumerate([('其他机构',.73),('同机构',.47),('目标模型',.21)]):
  a.text(.156,y+.015,s,size=7.15,ha='center',weight='bold' if j==2 else 'normal')
  a.text(.156,y-.068,['45 个配置','8 个配置','1 个配置'][j],size=6.5,ha='center',color=muted)
  for l in range([3,2,1][j]):
   for col in range(4):
    masks=(j==1 and k==1)
    left=.37+.15*col
    if j<2:
     yy=y+(.047 if j==0 else .037)-l*(.069 if j==0 else .103)
     tile(a,left,yy,.136,.054 if j==0 else .082,tint(muted,.13) if masks else [tint(blue,.81),tint(blue,.52)][j],'none',0)
    else:
     if col!=2: tile(a,left,y-.076,.136,.147,tint(sea,.145),sea)
     else:
      tile(a,left,y-.076,.136,.147,tint(rust,.165),rust)
      a.text(left+.068,y,'×',size=10.5,va='center',ha='center',color=rust,weight='bold')
 a.text(.5,.006,['训练 53   /   留出 1','训练 45   /   留出 9'][k],size=7.5,color=blue,weight='bold',ha='center')
a=f.add_axes([.658,.025,.338,.813]);a.axis('off');a.set(xlim=(0,1),ylim=(0,1))
a.text(.5,.935,'Claude Sonnet 5.5',size=8,weight='bold',ha='center')
for j,h in enumerate(x[0]):
 tile(a,.015+.245*j,.696,.226,.156,tint(rust,.165) if j==2 else tint(sea,.145),rust if j==2 else sea)
 a.text(.128+.245*j,.773,'×' if j==2 else f'{h:.1f}',color=rust if j==2 else ink,va='center',ha='center',weight='bold',size=8)
a.annotate('',(.5,.545),(.5,.7),arrowprops={'arrowstyle':'-|>','color':muted,'lw':.8})
a.text(.5,.468,'Logit-PCA1',size=8.3,va='center',ha='center',color=ink,weight='bold')
for j,h in enumerate(est):
 a.annotate('',(.255+.49*j,.30),(.48+.04*j,.421),arrowprops={'arrowstyle':'-|>','color':muted,'lw':.75})
 a.text(.255+.49*j,.20,'('+('ab'[j])+f')  {h:.2f}%',size=7.5,color=blue,ha='center',weight='bold')
a.text(.5,.013,'实测  46.50%',size=7.9,ha='center',color=rust,weight='bold')
save(f,9)

# 7. Numeric comparison with point estimates, not intervals.
f=plt.figure(figsize=(W,2.46));head(f,.005,'(a)   内部六项（520 个观测）');head(f,.557,'(b)   跨域十项（740 个观测）')
lines=[s for s in rows(13) if s.startswith(('Logit-PCA','missMDA-RegPCA','MVN-EM','Logit-Ridge'))]
assert len(lines)==12
for i in [0,1]:
 a=f.add_axes([.137+.43*i,.16,.339,.601]);sub=lines[6*i:6*i+6]
 ix=[3,5,4,2,0,1]
 u,vv=([nth(sub[j],k) for j in ix] for k in (1,5));y=np.arange(6)
 a.axhspan(-.49,.49,lw=0,color=tint(blue,.09))
 a.hlines(y,u,vv,color=tint(muted,.54),lw=1.6)
 a.scatter(u,y,color=blue,s=19,zorder=3,label='按模型组留出')
 a.scatter(vv,y,color=rust,s=17,marker='D',zorder=4,label='按机构留出')
 for j in y:
  a.text(u[j]-.12,j,f'{u[j]:.2f}',ha='right',va='center',size=7,color=blue,weight='bold' if u[j]==min(u) else 'normal')
  a.text(vv[j]+.12,j,f'{vv[j]:.2f}',ha='left',va='center',size=7,color=rust,weight='bold' if vv[j]==min(vv) else 'normal')
  a.text(11.39,j,f'+{vv[j]-u[j]:.2f}',ha='center',va='center',size=7.2,color=muted)
 a.set(xlim=(6.65,10.9),ylim=(5.5,-.5),xticks=[7,8,9,10],yticks=y,yticklabels=(['正则化 PCA2','岭回归','条件期望','正则化 PCA1','PCA1','PCA2'] if i==0 else ['']*6),xlabel='RMSE（百分点）')
 grid(a);a.text(11.34,-.77,'差值',ha='center',va='center',size=7,color=muted)
f.legend(*f.axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.893),ncol=2,fontsize=7.5,columnspacing=2.0,handlelength=1.1)
save(f,7)
# Show high-residual cases and the two examples selected in the introduction.
# The full 54-row matrix is kept in results/core4_scores_residuals.csv.
import pandas as pd
z=cd.laplace_logit(c.values,np.array(list(cd.CORE4_ITEMS.values())))
z=(z-z.mean(0))/z.std(0)
v=np.linalg.svd(z,full_matrices=False)[2][0]
residuals=z-np.outer(z@v,v)
original=pd.read_csv(base.parent/'results/core4_scores_residuals.csv',index_col=0).loc[c.index]
archived=original[[key+'_logit_residual_z' for key in cd.CORE4_COLS]].to_numpy()
np.testing.assert_allclose(residuals, archived, atol=1e-7)
length=np.linalg.norm(residuals,axis=1)
np.testing.assert_allclose(length,original.logit_residual_norm,atol=1e-7)
examples=c.index.get_indexer(['claude-sonnet-5-5_max','kimi-k3.1-pro-together_max'])
assert (examples>=0).all()
order=np.r_[np.argsort(-length)[:8], examples]
assert len(np.unique(order))==10
f=plt.figure(figsize=(W,2.53))
a=f.add_axes([.314,.053,.419,.815])
paint(a,residuals[order],['科学推理','竞赛数学','事实问答','策略棋局'],c.index[order],1.65,'+.2f',7.7)
a.tick_params(axis='y',labelsize=7.1)
a.axhline(7.5,lw=1.6,c='white')
b=f.add_axes([.767,.053,.221,.815])
b.set(xlim=(0,2.78),ylim=(9.5,-.5),xticks=[],yticks=[])
hide(b)
b.text(.5,1.04,'残差向量长度',transform=b.transAxes,ha='center',size=7.6,color=muted)
for i,k in enumerate(order):
 col=blue if i<8 else sea
 b.barh(i,length[k],color=col,height=.48)
 b.text(length[k]+.08,i,f'{length[k]:.2f}',va='center',color=col,size=7.4)
for ax in [a,b]:
 ax.axhline(7.5,color=ink,lw=.7)
for tick in a.get_yticklabels()[-2:]:
 tick.set_color(sea)
save(f,8)

# Render the appendix from the same frozen results as the tables.
from draw_appendix import main as draw_appendix
draw_appendix()
from draw_overview import overview
from draw_heterogeneity import draw as draw_heterogeneity
overview()
draw_heterogeneity()
