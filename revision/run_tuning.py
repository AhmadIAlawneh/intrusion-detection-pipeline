#!/usr/bin/env python3
"""Budgeted, group-isolated nested holdout tuning for PeerJ IoT IDS revision.

Original classifiers only. Fix the classifier comparison to training-derived
RF-importance top-20 *binary*-ranked features. Inner CV uses a stratified sample
of the outer training data (not the outer test). Every inner training fold fits
its OWN imputer, encoder, Pearson filter, feature ranker, scaler, and SMOTE.
The outer holdout is assessed only after hyperparameter selection. All results
are exploratory because historical test sets on these datasets were previously
inspected and selected features/algorithm were pre-specified from prior work.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='2'
import argparse, hashlib, json, platform, time, warnings, gc, traceback
from pathlib import Path
from collections import Counter
import numpy as np, pandas as pd, sklearn, scipy, imblearn
from scipy import sparse
from sklearn.model_selection import StratifiedGroupKFold,train_test_split
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score,classification_report
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import NearestNeighbors,KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

BASE=Path(__file__).resolve().parent
import sys
sys.path.insert(0,str(BASE/'source'/'ton'/'code'))
from peerj_revision_run import frame_split,pearson_train_only,rf_select,DROP

SEED=20261124
N_TUNE=48000
K=20
MODEL_NAMES=('rf','dt','nb','lr','xgb','mlp','knn','gb')

# Fixed small, pre-declared grids. 'base' is the pre-revision classifier config.
GRIDS={
 'rf':[('base',{'n_estimators':100,'max_depth':None,'min_samples_leaf':1,'max_features':'sqrt'}),
       ('depth24_leaf2',{'n_estimators':120,'max_depth':24,'min_samples_leaf':2,'max_features':'sqrt'}),
       ('depth16_half',{'n_estimators':100,'max_depth':16,'min_samples_leaf':2,'max_features':0.5}),
       ('depth32_leaf1',{'n_estimators':80,'max_depth':32,'min_samples_leaf':1,'max_features':'sqrt'})],
 'dt':[('base',{}),('depth18_leaf2',{'max_depth':18,'min_samples_leaf':2}),('depth10_leaf5',{'max_depth':10,'min_samples_leaf':5})],
 'nb':[('base',{'var_smoothing':1e-9}),('smooth1e-7',{'var_smoothing':1e-7}),('smooth1e-6',{'var_smoothing':1e-6})],
 'lr':[('base',{'C':1.0}),('C_0p3',{'C':0.3}),('C_3',{'C':3.0})],
 'xgb':[('base',{'n_estimators':100,'max_depth':6,'learning_rate':0.3}),
        ('depth4_eta0p15',{'n_estimators':100,'max_depth':4,'learning_rate':0.15}),
        ('depth3_eta0p2',{'n_estimators':80,'max_depth':3,'learning_rate':0.2})],
 'mlp':[('base',{'hidden_layer_sizes':(64,32),'alpha':0.0001}),
        ('alpha0p01',{'hidden_layer_sizes':(64,32),'alpha':0.01}),
        ('smaller',{'hidden_layer_sizes':(32,16),'alpha':0.001})],
 'knn':[('base',{'n_neighbors':5,'weights':'uniform'}),
        ('neighbors9_dist',{'n_neighbors':9,'weights':'distance'}),
        ('neighbors15_dist',{'n_neighbors':15,'weights':'distance'})],
 'gb':[('base',{'n_estimators':100,'max_depth':3,'learning_rate':0.1}),
       ('smaller_depth2',{'n_estimators':60,'max_depth':2,'learning_rate':0.1}),
       ('depth2_eta0p07',{'n_estimators':80,'max_depth':2,'learning_rate':0.07})],
}

def model_for(code, task, params, seed):
    if code=='rf':return RandomForestClassifier(random_state=seed,n_jobs=2,**params)
    if code=='dt':return DecisionTreeClassifier(random_state=seed,**params)
    if code=='nb':return GaussianNB(**params)
    if code=='lr':
        m=LogisticRegression(random_state=seed,solver='liblinear',max_iter=1000,**params)
        return m if task=='binary' else OneVsRestClassifier(m,n_jobs=1)
    if code=='knn':return KNeighborsClassifier(algorithm='brute',n_jobs=1,**params)
    if code=='mlp':return MLPClassifier(max_iter=300,early_stopping=True,n_iter_no_change=10,random_state=seed,**params)
    if code=='xgb':return XGBClassifier(random_state=seed,n_jobs=2,tree_method='hist',objective='binary:logistic' if task=='binary' else 'multi:softprob',eval_metric='logloss' if task=='binary' else 'mlogloss',**params)
    if code=='gb':return GradientBoostingClassifier(random_state=seed,**params)
    raise ValueError(code)

def write_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    t=path.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False),encoding='utf8');t.replace(path)

def read_all(kind):
    filename = 'ML-EdgeIIoT-dataset.csv' if kind == 'edge' else 'train_test_network (2).csv'
    path = BASE / filename
    if not path.is_file():
        raise FileNotFoundError(f'Missing input file: {path}. Keep both CSV files beside run_tuning.py.')
    df=pd.read_csv(path,low_memory=False)
    if kind=='edge':
        assert (df['Attack_type'].ne('Normal').astype(int)==df['Attack_label']).all()
        label=df.Attack_label.to_numpy(dtype=np.int32)
        multi=LabelEncoder(); y_multi=multi.fit_transform(df.Attack_type)
        strat=df.Attack_type.to_numpy()
        cols=[c for c in df.select_dtypes(include='number').columns if c not in ('Attack_label','Attack_type')]
        if 'tcp.srcport' not in cols:cols.append('tcp.srcport')
        raw=df[cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).to_numpy(dtype=np.float32)
        # Hash the raw safe predictors for exact-duplicate-group isolation.
        hash_input=pd.DataFrame(raw)
        groups=pd.util.hash_pandas_object(hash_input,index=False).to_numpy()
        names=cols
    else:
        label=df.label.to_numpy(dtype=np.int32)
        multi=LabelEncoder(); y_multi=multi.fit_transform(df.type)
        strat=df.type.to_numpy()
        raw=df
        cols=[c for c in df.columns if c not in DROP]
        groups=pd.util.hash_pandas_object(df[cols],index=False).to_numpy()
        names=None
    return dict(kind=kind,data=raw,names=names, label=label, multi=y_multi, strat=strat,groups=groups,
                class_names=multi.classes_.tolist(),path=str(path),n=int(len(df)))

def split_outer(d):
    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    itr,ite=next(splitter.split(np.zeros(d['n']),d['strat'],d['groups']))
    # Verify zero raw-feature-identical groups overlap.
    assert len(set(d['groups'][itr]).intersection(set(d['groups'][ite])))==0
    return itr,ite

def get_inner_subsample(d,itr):
    if len(itr)<=N_TUNE: return np.array(itr)
    tr,_=train_test_split(itr,train_size=N_TUNE,stratify=d['strat'][itr],random_state=SEED)
    return np.asarray(tr)

def inner_splits(d,itr,nfold=3):
    sample=get_inner_subsample(d,itr)
    sg=StratifiedGroupKFold(n_splits=nfold,shuffle=True,random_state=SEED+11)
    for j,(a,b) in enumerate(sg.split(np.zeros(len(sample)),d['strat'][sample],d['groups'][sample])):
        i1=sample[a];i2=sample[b]
        assert not set(d['groups'][i1]).intersection(d['groups'][i2])
        yield j+1,i1,i2

def prepare_fold(d,i1,i2,seed):
    t=time.monotonic()
    if d['kind']=='edge':
        x=d['data']; name=np.array(d['names'])
        imp=SimpleImputer(strategy='median',keep_empty_features=True)
        a=imp.fit_transform(x[i1]);b=imp.transform(x[i2])
        const=VarianceThreshold(0.).fit(a);a=const.transform(a);b=const.transform(b);name=name[const.get_support()]
        corr=np.nan_to_num(np.corrcoef(a,rowvar=False),nan=0.0)
        ex=set()
        for i in range(len(name)):
            if i in ex:continue
            for j in range(i+1,len(name)):
                if j not in ex and abs(corr[i,j])>0.95:ex.add(j)
        kept=[i for i in range(len(name)) if i not in ex]
        a=a[:,kept].astype(np.float32);b=b[:,kept].astype(np.float32);name=name[kept]
        ranker=RandomForestClassifier(n_estimators=60,max_depth=16,min_samples_leaf=2,random_state=seed,n_jobs=2)
        rng=np.random.default_rng(seed);s=rng.choice(len(i1),size=min(len(i1),30000),replace=False)
        ranker.fit(a[s],d['label'][i1][s]);selected=np.argsort(-ranker.feature_importances_,kind='stable')[:K]
        a=a[:,selected];b=b[:,selected];name=name[selected]
    else:
        a,b,names,_,_=frame_split(d['data'],i1,i2)
        kept,_=pearson_train_only(a)
        selected,_=rf_select(a,d['label'][i1],kept,seed=seed,sample_limit=30000,trees=60,k=K)
        name=np.array(names)[selected]
        a=a[:,selected].toarray() if sparse.issparse(a) else a[:,selected]
        b=b[:,selected].toarray() if sparse.issparse(b) else b[:,selected]
    if a.shape[1]<K: raise ValueError('not enough candidate features')
    scaler=StandardScaler()
    a=scaler.fit_transform(a).astype(np.float32); b=scaler.transform(b).astype(np.float32)
    # Ensure the exact same selection/scaling is shared by both tasks/classifiers.
    print(f'PREP {d["kind"]} train={len(i1)} val={len(i2)} k={a.shape[1]} sec={time.monotonic()-t:.1f}',flush=True)
    return a,b,[str(s) for s in name]

def balance(a,y,seed):
    n_min=int(pd.Series(y).value_counts().min())
    if n_min<3:raise RuntimeError('Too few samples in smallest training class for SMOTE')
    sampler=SMOTE(random_state=seed,k_neighbors=NearestNeighbors(n_neighbors=3,algorithm='ball_tree',n_jobs=2))
    return sampler.fit_resample(a,y)

def baseline_sanity(d,i1,i2):
    return {'train':int(len(i1)),'test':int(len(i2)),
            'train_classes':{str(k):int(v) for k,v in Counter(d['strat'][i1]).items()},
            'test_classes':{str(k):int(v) for k,v in Counter(d['strat'][i2]).items()}}

def search(d,folds=3,models=None,out=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    itr,ite=split_outer(d)
    write_json(out/'split_audit.json', {'dataset':d['kind'], 'n':d['n'],'outer':baseline_sanity(d,itr,ite),
              'duplicates_isolated_by':'exact feature-hash groups','outer_group_overlap':0,
              'inner_tune_sample_size':int(min(N_TUNE,len(itr))), 'inner_folds':folds,
              'seed':SEED,'primary_score':'mean validation macro-F1 across folds',
              'feature_selection':'RF importance top20 from BINARY labels (both tasks), refitted in each fold',
              'feature_screen':'train-only variance+Pearson abs(r)>0.95',
              'outer_test_note':'Previously inspected dataset in earlier explorations; this is a new holdout split but not a never-seen dataset.'})
    allrows=[];t0=time.monotonic()
    for fid,i1,i2 in inner_splits(d,itr,folds):
        foldfile=out/f'fold_{fid}_search.csv'
        prior=[]
        if foldfile.exists():
            prior=pd.read_csv(foldfile).to_dict('records')
        req={(task,code,cand) for task in ('binary','multiclass') for code in models for cand,_ in GRIDS[code]}
        seen={(q['task'],q['classifier'],q['candidate']) for q in prior if q['status']=='ok'}
        if req.issubset(seen):
            print('CACHED fold',fid,flush=True)
            allrows.extend([q for q in prior if (q['task'],q['classifier'],q['candidate']) in req]);continue
        a,b,features=prepare_fold(d,i1,i2,SEED+fid)
        foldrows=list(prior)
        for task in ('binary','multiclass'):
            yt=d['label'] if task=='binary' else d['multi']
            ya,yb=yt[i1],yt[i2]
            st=time.monotonic();ab,bal_y=balance(a,ya,SEED+fid)
            print(f'BALANCED {d["kind"]} fold={fid} {task} rows={len(ab)} smote={time.monotonic()-st:.1f}s',flush=True)
            for code in models:
                for name,params in GRIDS[code]:
                    if (task,code,name) in seen:
                        print('  [cached]',d['kind'],fid,task,code,name,flush=True)
                        continue
                    st=time.monotonic();row={'dataset':d['kind'],'fold':fid,'task':task,'classifier':code,'candidate':name,
                      'train_rows':int(len(i1)),'val_rows':int(len(i2)),'balanced_rows':int(len(ab)),
                      'params_json':json.dumps(params), 'feature_names':'; '.join(features)}
                    try:
                        m=model_for(code,task,params,SEED+fid)
                        with warnings.catch_warnings(record=True) as ws:
                            warnings.simplefilter('always');m.fit(ab,bal_y)
                        row.update(status='ok',macro_f1=float(f1_score(yb,m.predict(b),average='macro',zero_division=0)),
                                   fit_seconds=float(time.monotonic()-st),warnings=' | '.join(str(w.message)[:100] for w in ws[:2]))
                    except Exception as e:
                        row.update(status='error',macro_f1=float('nan'),fit_seconds=float(time.monotonic()-st),warnings=str(e))
                    foldrows.append(row)
                    print(f'CV {d["kind"]} {fid}/{folds} {task:10s} {code:3s} {name:18s} f1={row["macro_f1"]:.5f} t={row["fit_seconds"]:.1f}s',flush=True)
                    pd.DataFrame(foldrows).to_csv(foldfile,index=False)
                    if row['status']!='ok': print('ERROR',row['warnings'],flush=True)
                    del m
            del ab,bal_y
        allrows.extend([q for q in foldrows if (q['task'],q['classifier'],q['candidate']) in req])
        del a,b;gc.collect()
    df=pd.DataFrame(allrows)
    df.to_csv(out/'inner_cv_all_candidates.csv',index=False)
    summary=(df[df.status=='ok'].groupby(['dataset','task','classifier','candidate'],as_index=False)
             .agg(mean_macro_f1=('macro_f1','mean'),sd_macro_f1=('macro_f1','std'),folds=('fold','nunique'),
                  mean_fit_seconds=('fit_seconds','mean')))
    # Selection by maximum mean CV F1. Tie within 1e-8: prefer baseline, then lower mean fit time.
    selected=[]
    for (task,code),g in summary.groupby(['task','classifier']):
        good=g[g.folds==folds].copy()
        if len(good)==0:continue
        good=good.sort_values(['mean_macro_f1','mean_fit_seconds'],ascending=[False,True])
        best=good.iloc[0]
        base=good[good.candidate=='base']
        if len(base) and best['mean_macro_f1']-float(base.iloc[0]['mean_macro_f1'])<=1e-8:best=base.iloc[0]
        selected.append(dict(dataset=d['kind'],task=task,classifier=code,candidate=str(best.candidate),
               params_json=json.dumps(dict(GRIDS[code])[str(best.candidate)]),inner_mean_macro_f1=float(best.mean_macro_f1),
               inner_sd_macro_f1=float(best.sd_macro_f1),inner_folds=int(folds),
               base_inner_macro_f1=(float(base.iloc[0].mean_macro_f1) if len(base) else None),
               delta_cv_vs_base=(float(best.mean_macro_f1-base.iloc[0].mean_macro_f1) if len(base) else None)))
    summary.to_csv(out/'inner_cv_summary.csv',index=False)
    pd.DataFrame(selected).to_csv(out/'selected_hyperparameters.csv',index=False)
    print('SEARCH COMPLETE',d['kind'],'total',round(time.monotonic()-t0,1),'seconds',flush=True)
    print(pd.DataFrame(selected)[['task','classifier','candidate','inner_mean_macro_f1','delta_cv_vs_base']].to_string(index=False),flush=True)
    return selected

def evaluate(d,models,out):
    out=Path(out);sel=pd.read_csv(out/'selected_hyperparameters.csv');itr,ite=split_outer(d)
    a,b,features=prepare_fold(d,itr,ite,SEED+500)
    allrows=[]; details=[]
    for task in ('binary','multiclass'):
        y=d['label'] if task=='binary' else d['multi']
        ya,yb=y[itr],y[ite];ab,by=balance(a,ya,SEED+500)
        for code in models:
            q=sel[(sel.classifier==code)&(sel.task==task)]
            if len(q)!=1:continue
            tuned=dict(GRIDS[code])[q.iloc[0].candidate]
            for version,params in [('baseline',dict(GRIDS[code])['base']),('tuned',tuned)]:
                st=time.monotonic()
                m=model_for(code,task,params,SEED+500)
                with warnings.catch_warnings(record=True) as ww:
                    warnings.simplefilter('always');m.fit(ab,by)
                fitsec=time.monotonic()-st
                st=time.monotonic();pred=m.predict(b);predsec=time.monotonic()-st
                row={'dataset':d['kind'],'task':task,'classifier':code,'model_version':version,
                    'selected_candidate':(q.iloc[0].candidate if version=='tuned' else 'base'),
                    'macro_f1':float(f1_score(yb,pred,average='macro',zero_division=0)),
                    'accuracy':float(accuracy_score(yb,pred)), 'balanced_accuracy':float(balanced_accuracy_score(yb,pred)),
                    'train_rows':len(itr),'test_rows':len(ite),'balanced_rows':len(ab),'k':K,
                    'train_seconds':round(fitsec,4),'predict_seconds':round(predsec,4),
                    'params_json':json.dumps(params), 'note':'heldout scores exploratory due previous test inspection'}
                allrows.append(row)
                pd.DataFrame(allrows).to_csv(out/'outer_test_results.csv',index=False)
                details.append({'dataset':d['kind'],'task':task,'classifier':code,'version':version,
                    'feature_names':features,'class_order':['Normal','Attack'] if task=='binary' else d['class_names'],
                    'per_class':classification_report(yb,pred,output_dict=True,zero_division=0),
                    'model_params':params,'warnings':[str(w.message) for w in ww[:3]]})
                write_json(out/'outer_test_class_details.json',details)
                print(f'OUTER {d["kind"]} {task:10s} {code:3s} {version:8s} F1={row["macro_f1"]:.6f} acc={row["accuracy"]:.6f} fit={fitsec:.1f}s',flush=True)
                del m
        del ab,by
    return allrows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['edge','ton'],required=True)
    ap.add_argument('--models',nargs='+',choices=MODEL_NAMES,default=['rf','dt','nb','lr','xgb','mlp','knn','gb'])
    ap.add_argument('--folds',type=int,default=3);ap.add_argument('--skip-eval',action='store_true')
    args=ap.parse_args();out=BASE/args.dataset
    write_json(BASE/'PROTOCOL.json',{'scope':'Budgeted tuning of existing classifiers on both independently retrained datasets',
       'methodology':'Nested 80/20 grouped outer holdout + inner 3-fold stratified group CV on 48k stratified outer-training-only samples; no outer-test information used in fitting/tuning',
       'seed':SEED,'inner_limit':N_TUNE,'features':'RF-importance top 20 from binary labels for both tasks, re-estimated on every training split; train-only impute/encode/Pearson/scale/SMOTE','classification_score':'macro F1','hyperparameter_grids':GRIDS,
       'note':'The preset RF-top20 configuration and dataset choices were informed by older exploratory experiments; outer test cannot be considered untouched from all previous research. Search grids deliberately small, not exhaustive.',
       'libraries':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__,'imbalanced_learn':imblearn.__version__}})
    d=read_all(args.dataset)
    print('LOADED',args.dataset,d['n'],'models',args.models,flush=True)
    sel=search(d,args.folds,args.models,out)
    if not args.skip_eval and sel:evaluate(d,args.models,out)

if __name__=='__main__':main()
