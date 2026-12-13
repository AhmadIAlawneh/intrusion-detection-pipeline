"""PeerJ revision focused reproducible holdout audit. Uses original ToN-IoT data.
Both splits are done on RAW rows; feature processing/ranking uses training data only.
Usage: python peerj_revision_run.py --data '/mnt/data/train_test_network (2).csv' --output /mnt/data/peerj_revision_results
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k] = '2'
import argparse, gc, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, classification_report, confusion_matrix,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from imblearn.over_sampling import SMOTE

SEED=42
DROP={'src_ip','src_port','dst_ip','dst_port','label','type','attack_label'}
BOOL_MAP={'true':1,'false':0,'t':1,'f':0,'yes':1,'no':0,'1':1,'0':0,'-':0}

def frame_split(df, train_idx, test_idx):
    a=df.iloc[train_idx].drop(columns=list(DROP),errors='ignore').copy()
    b=df.iloc[test_idx].drop(columns=list(DROP),errors='ignore').copy()
    for col in a.select_dtypes(include=['object','category']).columns:
        values=set(a[col].dropna().astype(str).str.lower().unique())
        if values and values.issubset(BOOL_MAP):
            a[col]=a[col].astype('string').str.lower().map(BOOL_MAP).astype('float32')
            b[col]=b[col].astype('string').str.lower().map(BOOL_MAP).astype('float32')
    numeric=a.select_dtypes(include='number').columns.tolist()
    categ=[c for c in a.columns if c not in numeric]
    transformer=ColumnTransformer([
        ('num',SimpleImputer(strategy='constant',fill_value=0),numeric),
        ('cat',Pipeline([('imputer',SimpleImputer(strategy='constant',fill_value='missing')),
                        ('onehot',OneHotEncoder(handle_unknown='ignore',dtype=np.float32))]),categ)
    ], sparse_threshold=1.0, verbose_feature_names_out=False)
    tr=transformer.fit_transform(a)
    te=transformer.transform(b)
    if not sparse.issparse(tr): tr=sparse.csr_matrix(tr)
    if not sparse.issparse(te): te=sparse.csr_matrix(te)
    return tr.astype('float32'),te.astype('float32'),transformer.get_feature_names_out().tolist(), len(numeric),len(categ)

def pearson_train_only(X, threshold=.95):
    # Equivalent to pairwise Pearson correlation of training features, including constant features.
    n=X.shape[0]
    means=np.asarray(X.mean(axis=0)).ravel().astype('float64')
    second=np.asarray(X.power(2).mean(axis=0)).ravel().astype('float64')
    var=np.maximum(second-means**2,0)
    std=np.sqrt(var)
    xx=(X.T @ X).toarray().astype('float64')/n
    cov=xx-means[:,None]*means[None,:]
    denom=std[:,None]*std[None,:]
    np.divide(cov,denom,out=cov,where=(denom>1e-16))
    # For each pair, drop later feature if high correlation: mimic original algorithm.
    pairs=np.tril(np.abs(cov)>threshold,k=-1)
    drop=np.any(pairs,axis=1)
    return np.where(~drop)[0], int(drop.sum())

def rf_select(X,y,keep,seed=SEED, sample_limit=30000, trees=60, k=20):
    # Reduced selector size for feasibility, disclosed in report (original used 75k x 100 trees).
    r=np.random.default_rng(seed)
    sample=r.choice(X.shape[0],size=min(sample_limit,X.shape[0]),replace=False)
    rf=RandomForestClassifier(n_estimators=trees, random_state=seed,n_jobs=2)
    rf.fit(X[sample,:][:,keep], y[sample])
    order=np.argsort(-rf.feature_importances_,kind='stable')[:min(k,len(keep))]
    return keep[order],rf.feature_importances_[order].tolist()

def fit_evaluate(Xtr,Xte,ytr,yte,classes,seed=SEED, model_trees=100):
    st=time.perf_counter()
    sc=StandardScaler(with_mean=False)
    Xt=sc.fit_transform(Xtr)
    Xv=sc.transform(Xte)
    scaler_seconds=time.perf_counter()-st
    counts=np.bincount(ytr,minlength=len(classes))
    # All categories must have at least 3 observations for 2-neighbor SMOTE.
    assert np.min(counts)>2,counts
    st=time.perf_counter()
    sm=SMOTE(random_state=seed,k_neighbors=2)
    Xb,yb=sm.fit_resample(Xt,ytr)
    smote_seconds=time.perf_counter()-st
    st=time.perf_counter()
    rf=RandomForestClassifier(n_estimators=model_trees,random_state=seed,n_jobs=2)
    rf.fit(Xb,yb)
    train_seconds=time.perf_counter()-st
    st=time.perf_counter()
    yp=rf.predict(Xv)
    pred_seconds=time.perf_counter()-st
    scores=rf.predict_proba(Xv)
    metrics={'accuracy':accuracy_score(yte,yp),'f1_macro':f1_score(yte,yp,average='macro',zero_division=0),
             'f1_weighted':f1_score(yte,yp,average='weighted',zero_division=0),
             'precision_macro':precision_score(yte,yp,average='macro',zero_division=0),
             'recall_macro':recall_score(yte,yp,average='macro',zero_division=0),
             'train_seconds':train_seconds,'predict_seconds':pred_seconds,
             'scaler_seconds':scaler_seconds,'smote_seconds':smote_seconds}
    if len(classes)==2:
        metrics['f1_attack']=f1_score(yte,yp,pos_label=1)
        metrics['auc_roc']=roc_auc_score(yte,scores[:,1])
    else:
        metrics['auc_roc']=roc_auc_score(yte,scores,average='macro',multi_class='ovr',labels=np.arange(len(classes)))
    report=classification_report(yte,yp,target_names=classes,output_dict=True,zero_division=0)
    return metrics,report,confusion_matrix(yte,yp,labels=np.arange(len(classes))).tolist(),len(yb)

def run(df,train_idx,test_idx,split_name,outdir):
    tr_names=df['type'].iloc[train_idx].value_counts().to_dict()
    te_names=df['type'].iloc[test_idx].value_counts().to_dict()
    Xtr,Xte,names,n_numeric,n_categ=frame_split(df,train_idx,test_idx)
    print(split_name,'Encoded shape',Xtr.shape,'nnz',Xtr.nnz,'numeric',n_numeric,'categorical',n_categ,flush=True)
    keep,dropped=pearson_train_only(Xtr)
    print(split_name,'Pearson removed',dropped,flush=True)
    audit={'split':split_name,'train_count':len(train_idx),'test_count':len(test_idx),
           'train_labels':tr_names,'test_labels':te_names,'encoded_features':Xtr.shape[1],
           'pearson_kept':len(keep),'pearson_removed':dropped,
           'rf_selector_max_training_rows':30000,'rf_selector_estimators':60,
           'smote_k_neighbors':2,'classifier_estimators':100,
           'test_not_used_in_fitting':True,
           'warning':'Raw data contain duplicates. Group split separates feature-identical records. SMOTE on one-hot features can create fractional values.'}
    (outdir/f'{split_name}_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    rows=[]
    for task in ('binary','multiclass'):
        if task=='binary':
            ytr=df.label.iloc[train_idx].to_numpy(dtype='int32')
            yte=df.label.iloc[test_idx].to_numpy(dtype='int32')
            classes=['normal','attack']
        else:
            classes=sorted(df.type.unique().tolist())
            mapper={cls:i for i,cls in enumerate(classes)}
            ytr=df.type.iloc[train_idx].map(mapper).to_numpy(dtype='int32')
            yte=df.type.iloc[test_idx].map(mapper).to_numpy(dtype='int32')
        print('Selecting RF features',split_name,task,flush=True)
        selected,importance=rf_select(Xtr,ytr,keep)
        cols=[names[i] for i in selected]
        print('features:',cols,flush=True)
        met,report,cm,balanced=fit_evaluate(Xtr[:,selected],Xte[:,selected],ytr,yte,classes)
        row={'split':split_name,'task':task,'model':'RandomForest100','selection':'RF_train_only_top20',
             'train_rows':len(train_idx),'test_rows':len(test_idx),'balanced_train_rows':balanced,
             'selected_features':len(cols),**met}
        rows.append(row)
        (outdir/f'{split_name}_{task}_detail.json').write_text(json.dumps({'metrics':row,'feature_names':cols,
                'feature_selection_importances':importance,'classification_report':report,
                'confusion_matrix':cm,'class_order':classes},indent=2),encoding='utf-8')
        print('RESULT',row,flush=True)
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='/mnt/data/train_test_network (2).csv')
    p.add_argument('--output',default='/mnt/data/peerj_revision_results')
    p.add_argument('--split',choices=['random','group','both'],default='both')
    args=p.parse_args()
    out=Path(args.output);out.mkdir(exist_ok=True,parents=True)
    df=pd.read_csv(args.data)
    print('Dataset',df.shape,flush=True)
    all_rows=[]
    if args.split=='group' and (out/'metrics.csv').exists():
        all_rows=pd.read_csv(out/'metrics.csv').to_dict('records')
    if args.split in ('random','both'):
        tr,te=train_test_split(np.arange(len(df)),test_size=.2,stratify=df.type,random_state=SEED)
        all_rows.extend(run(df,tr,te,'random_80_20',out))
        pd.DataFrame(all_rows).to_csv(out/'metrics.csv',index=False)
    if args.split in ('group','both'):
        feat=[c for c in df if c not in DROP]
        hashv=pd.util.hash_pandas_object(df[feat],index=False).to_numpy()
        fold=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
        tr,te=list(fold.split(np.zeros(len(df)),df.type,groups=hashv))[2]  # predefined fold 3/5: class balance nearer original; report transparently
        assert not (set(hashv[tr]) & set(hashv[te]))
        all_rows.extend(run(df,tr,te,'group_holdout',out))
        pd.DataFrame(all_rows).to_csv(out/'metrics.csv',index=False)
    print('Saved',out/'metrics.csv',flush=True)
if __name__=='__main__': main()
