import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold
D='./data/'
G=['FKBP5','NDUFA1','CCDC85B','SNORD54','SNORD46']; SIGN=np.array([1,-1,-1,-1,-1])
def ld(f,sep=','): d=pd.read_csv(D+f,sep=sep,index_col=0); return d[~d.index.duplicated()]
def zmat(c):
    cpm=c/c.sum()*1e6; keep=(cpm>=0.5).mean(axis=1)>=0.25; cu=c[keep]
    pos=(cu>0).all(axis=1); ref=np.log(cu[pos]).mean(axis=1)
    sf=np.exp(np.log(cu.loc[ref.index].where(lambda x:x>0)).sub(ref,axis=0).median())
    L=np.log2(c/sf+1); L=L.sub(L.mean(axis=1),axis=0).div(L.std(axis=1).replace(0,1),axis=0)
    return L.reindex(G).T.fillna(0)
m=pd.read_csv(D+'GSE97356_meta.csv').set_index('title'); m=m[m.ptsd.isin(['never','current'])]
tr=zmat(ld('GSE97356_RawCounts.csv')[m.index]); ytr=(m.ptsd=='current').astype(int)
mv=pd.read_csv(D+'GSE164877_meta.csv').set_index('title'); va=zmat(ld('GSE164877_RawCounts.csv')[mv.index]); yva=(mv.pcl>=44).astype(int)
mm=pd.read_csv(D+'GSE64813_meta.csv'); mm['sid']=mm.title.str.extract(r'\[(.+?)\]',expand=False); mm=mm[(mm['time-point']=='post-deployment')&mm.condition.isin(['control','case (ptsd)'])].set_index('sid')
ma=zmat(ld('GSE64813_RAW_COUNT_MATRIX.txt','\t')[mm.index]); yma=(mm.condition=='case (ptsd)').astype(int)
mc=pd.read_csv(D+'GSE109409_meta.csv').set_index('accession'); ca=zmat(ld('GSE109409_counts.csv')[mc.index]); yca=(mc.ptsd_diagnosis=='positive_ptsd').astype(int)
print('missing genes: marine',[g for g in G if (ma[g]==0).all()],'canada',[g for g in G if (ca[g]==0).all()])
lr=LogisticRegression(C=1.0,max_iter=1000).fit(tr,ytr)
oof=cross_val_predict(LogisticRegression(C=1.0,max_iter=1000),tr,ytr,cv=StratifiedKFold(5,shuffle=True,random_state=42),method='predict_proba')[:,1]
rows=[]
for name,X,y in [('2017 (all 282)',tr,ytr),('2021 PCL>=44',va,yva),('Marine',ma,yma),('Canada',ca,yca)]:
    score=(X.values*SIGN).sum(1)
    rows.append({'cohort':name,'n':len(y),'cases':int(y.sum()),
      'FKBP5 alone':roc_auc_score(y,X['FKBP5']),
      '5-gene signed score (no fitting)':roc_auc_score(y,score),
      '5-gene logistic (fit on 2017)':roc_auc_score(y,oof) if name.startswith('2017') else roc_auc_score(y,lr.predict_proba(X)[:,1])})
r=pd.DataFrame(rows).set_index('cohort'); print(r.round(3)); print('coefs',dict(zip(G,lr.coef_[0].round(2))))
# bootstrap CI on 2021 signed score
rng=np.random.default_rng(0); s=(va.values*SIGN).sum(1); yv=yva.values; b=[]
for _ in range(2000):
    i=rng.integers(0,len(yv),len(yv))
    if yv[i].min()!=yv[i].max(): b.append(roc_auc_score(yv[i],s[i]))
print('2021 signed score CI', np.percentile(b,[2.5,97.5]).round(3))
r.to_csv('./results_v4/kuan_5gene_transfer.csv')
from scipy import stats
f=va['FKBP5'].values; b=[]
for _ in range(2000):
    i=rng.integers(0,len(yv),len(yv))
    if yv[i].min()!=yv[i].max(): b.append(roc_auc_score(yv[i],f[i]))
print('2021 FKBP5 AUROC CI', np.percentile(b,[2.5,97.5]).round(3), 'MWU p', stats.mannwhitneyu(f[yv==1],f[yv==0],alternative='greater').pvalue.round(4), 'rho vs PCL', stats.spearmanr(f, mv.pcl.values))
