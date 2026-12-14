import pandas as pd, numpy as np, warnings, pickle; warnings.filterwarnings('ignore')
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold
P='./'; D=P+'data/'
raw=pd.read_csv(D+'kuan2017_supp/kuan2017_SuppTable4.csv',header=None,skiprows=3).dropna(how='all')
body=raw[[0,1]].dropna(); body.columns=['gene','coef']; body.gene=body.gene.str.strip().replace({'01-Mar':'MARC1'})
exon=raw[[3,4]].dropna(); exon.columns=['gene','coef']; exon.gene=exon.gene.str.strip().replace({'01-Mar':'MARC1'})
W=body.set_index('gene').coef.astype(float); WE=exon.set_index('gene').coef.astype(float)
def ld(f,sep=','): d=pd.read_csv(D+f,sep=sep,index_col=0); return d[~d.index.duplicated()]
ctr=ld('GSE97356_RawCounts.csv')
print('body genes', len(W), 'missing in 2017 counts:', [g for g in W.index if g not in ctr.index], '| MARC1 present', 'MARC1' in ctr.index, 'MARCH1', 'MARCH1' in ctr.index)
cpm=ctr/ctr.sum()*1e6; genes_f=ctr.index[(cpm>=0.5).mean(axis=1)>=0.25]
def norm(c):
    cu=c.reindex(genes_f).dropna(); pos=(cu>0).all(axis=1); ref=np.log(cu[pos]).mean(axis=1)
    sf=np.exp(np.log(cu.loc[ref.index].where(lambda x:x>0)).sub(ref,axis=0).median())
    return c/sf   # DESeq2-style normalized counts (all genes)
def z(n, genes):
    L=np.log2(n.reindex(genes)+1); return L.sub(L.mean(axis=1),axis=0).div(L.std(axis=1).replace(0,1),axis=0).T.fillna(0)
m=pd.read_csv(D+'GSE97356_meta.csv').set_index('title')
cn=m.index[m.ptsd.isin(['never','current'])]; ytr=(m.loc[cn,'ptsd']=='current').astype(int)
mv=pd.read_csv(D+'GSE164877_meta.csv').set_index('title'); cva=ld('GSE164877_RawCounts.csv'); yva=(mv.pcl>=44).astype(int)
mm=pd.read_csv(D+'GSE64813_meta.csv'); mm['sid']=mm.title.str.extract(r'\[(.+?)\]',expand=False); mm=mm[(mm['time-point']=='post-deployment')&mm.condition.isin(['control','case (ptsd)'])].set_index('sid')
cma=ld('GSE64813_RAW_COUNT_MATRIX.txt','\t')[mm.index]; yma=(mm.condition=='case (ptsd)').astype(int)
mc=pd.read_csv(D+'GSE109409_meta.csv').set_index('accession'); cca=ld('GSE109409_counts.csv')[mc.index]; yca=(mc.ptsd_diagnosis=='positive_ptsd').astype(int)
ntr=norm(ctr)  # all 324 training samples, one reference
cohorts={'2017 all 282 (in-sample for Kuan)':(ntr[cn],ytr),'2021 PCL>=44':(norm(cva[mv.index]),yva),'Marine':(norm(cma),yma),'Canada':(norm(cca),yca)}
def boot(y,s,n=2000):
    y=np.asarray(y); s=np.asarray(s); r=np.random.default_rng(0); b=[]
    for _ in range(n):
        i=r.integers(0,len(y),len(y))
        if y[i].min()!=y[i].max(): b.append(roc_auc_score(y[i],s[i]))
    return np.percentile(b,[2.5,97.5])
# refit model on Kuan's 30 genes (2017, within-cohort z)
Xtr=z(ntr[cn],W.index); lr=LogisticRegression(C=1.0,max_iter=2000).fit(Xtr,ytr)
oof=cross_val_predict(LogisticRegression(C=1.0,max_iter=2000),Xtr,ytr,cv=StratifiedKFold(5,shuffle=True,random_state=42),method='predict_proba')[:,1]
rows=[]
for name,(n,y) in cohorts.items():
    miss=[g for g in W.index if g not in n.index]
    frozen=(n.reindex(W.index).fillna(0).T*W).sum(axis=1)   # exact published weights on normalized counts
    frozen_e=(n.reindex(WE.index).fillna(0).T*WE).sum(axis=1)
    refit=oof if name.startswith('2017') else lr.predict_proba(z(n,W.index))[:,1]
    a=roc_auc_score(y,frozen); lo,hi=boot(y,frozen)
    rows.append({'cohort':name,'n':len(y),'missing genes':len(miss),'frozen Kuan model (gene body) AUROC':round(a,3),'95% CI':f'[{lo:.3f}, {hi:.3f}]',
                 'frozen exon model AUROC':round(roc_auc_score(y,frozen_e),3),'refit on 30 genes AUROC':round(roc_auc_score(y,refit),3)})
res=pd.DataFrame(rows).set_index('cohort'); pd.set_option('display.width',250); print(res.to_string())
# past vs never / current with frozen model on 2017
fr=(ntr.reindex(W.index).fillna(0).T*W).sum(axis=1); g=m.ptsd
print('frozen score medians', fr.groupby(g).median().round(3).to_dict(),
      '| past vs never p', round(stats.mannwhitneyu(fr[g=='past'],fr[g=='never']).pvalue,4), '| past vs current p', round(stats.mannwhitneyu(fr[g=='past'],fr[g=='current']).pvalue,4))
s21=(cohorts['2021 PCL>=44'][0].reindex(W.index).fillna(0).T*W).sum(axis=1); print('2021 frozen score vs PCL spearman', stats.spearmanr(s21, mv.loc[s21.index,'pcl']))
# MARC1 alternative
W2=W.rename({'MARC1':'MARCH1'}); n21=cohorts['2021 PCL>=44'][0]
print('MARCH1 variant: 2017', round(roc_auc_score(ytr,(ntr[cn].reindex(W2.index).fillna(0).T*W2).sum(axis=1)),3), '2021', round(roc_auc_score(yva,(n21.reindex(W2.index).fillna(0).T*W2).sum(axis=1)),3))
# overlap with our work
f=pd.read_csv(P+'results_v4/phase2_gene_frequency.csv',index_col=0)
ov=f.reindex(W.index)[['enet_freq','de_freq']].fillna(0).sort_values('enet_freq',ascending=False)
print('Kuan genes: median freq in our 100-split elastic nets', ov.enet_freq.median().round(2), '| selected in >=50% of splits:', (ov.enet_freq>=.5).sum(), '/30')
print('background: median enet_freq among all ever-selected genes', f.enet_freq.median().round(3))
print(ov.round(2).head(12).to_string())
res.to_csv(P+'results_v4/kuan_30gene_transfer.csv'); ov.to_csv(P+'results_v4/kuan_30gene_overlap.csv')
