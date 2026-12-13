#!/usr/bin/env python3
"""PeerJ 4-arm comparison, reproducible/resumable.

  A: all valid features, default hyperparameters
  B: all valid features, hyperparameters tuned on inner CV
  C: RF-importance top 20, default hyperparameters
  D: RF-importance top 20, hyperparameters tuned on inner CV

Uses the *same* outer split/inner folds across A/B/C/D and each dataset/task/model.
This is an additional exploratory study (datasets and prior tests were already inspected).
No result from the outer test is used for tuning. Encoding/scaling and feature
selection/SMOTE are fitted on each training fold only. Models/datasets original.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
import argparse, json, time, gc, warnings, sys, math, hashlib, traceback, io
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score, classification_report
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split, StratifiedKFold
from imblearn.over_sampling import SMOTE
from run_tuning import (GRIDS, MODEL_NAMES, SEED, N_TUNE, K, read_all, split_outer,
                        inner_splits, model_for, pearson_train_only, rf_select, frame_split)

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
# Feature list documented in the uploaded Edge-IIoTset 24-experiment protocol:
# the 30 post-Pearson features plus five columns removed by Pearson.
# CSV projection prevents memory blowups from large raw-text payload fields.
EDGE_NUMERIC = [
 'arp.opcode','arp.hw.size','icmp.checksum','icmp.seq_le','icmp.transmit_timestamp',
 'http.content_length','http.response','tcp.ack','tcp.ack_raw','tcp.checksum',
 'tcp.connection.fin','tcp.connection.rst','tcp.connection.syn','tcp.connection.synack',
 'tcp.dstport','tcp.flags','tcp.flags.ack','tcp.len','tcp.seq','udp.port','udp.stream',
 'udp.time_delta','dns.qry.name','dns.qry.qu','dns.retransmission',
 'dns.retransmit_request','mqtt.conflag.cleansess','mqtt.hdrflags','mqtt.len',
 'tcp.srcport','mqtt.conflags','mqtt.msgtype','mqtt.proto_len',
 'mqtt.topic_len','mqtt.ver']

def load_dataset(kind):
    if kind == 'ton': return read_all(kind)
    path=ROOT/'ML-EdgeIIoT-dataset.csv'
    if not path.is_file(): raise FileNotFoundError(str(path))
    columns=EDGE_NUMERIC+['Attack_label','Attack_type']
    df=pd.read_csv(path,usecols=columns,low_memory=False)
    assert set(columns).issubset(df.columns)
    assert (df.Attack_type.ne('Normal').astype(int)==df.Attack_label).all()
    from sklearn.preprocessing import LabelEncoder
    multi=LabelEncoder()
    y_multi=multi.fit_transform(df.Attack_type)
    raw=df[EDGE_NUMERIC].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).to_numpy(dtype='float32')
    hashes=pd.util.hash_pandas_object(pd.DataFrame(raw),index=False).to_numpy()
    return dict(kind='edge',data=raw,names=list(EDGE_NUMERIC),
      label=df.Attack_label.to_numpy(dtype=np.int32),multi=y_multi,
      strat=df.Attack_type.to_numpy(),groups=hashes,class_names=multi.classes_.tolist(),
      path=str(path),n=len(df))

TASKS=('binary','multiclass')
MODES=('all','rf20')
VERSIONS=('default','tuned')


def atomic_csv(df, path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    df.to_csv(tmp,index=False)
    os.replace(tmp,path)


def atomic_npz(data, path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    mem=io.BytesIO(); np.savez_compressed(mem,**data)
    temp=path.with_suffix('.tmp');temp.write_bytes(mem.getvalue());os.replace(temp,path)


def atomic_json(obj, path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)


def load_rows(path):
    if not Path(path).exists(): return []
    return pd.read_csv(path).to_dict('records')


def group_info(d, indices):
    """One attack type per group for fast, strictly group-disjoint stratification."""
    ids=np.asarray(indices)
    frame=pd.DataFrame({'group':d['groups'][ids], 'label':d['strat'][ids]})
    groups=frame.drop_duplicates('group')
    # label conflicts do not cause group overlap, but must be documented.
    conflicts=int((frame.groupby('group',sort=False)['label'].nunique()>1).sum())
    return groups['group'].to_numpy(),groups['label'].to_numpy(),conflicts


def split_outer_fast(d):
    groups, labels, _ = group_info(d,np.arange(d['n']))
    train_groups,test_groups=train_test_split(groups,test_size=.20,stratify=labels,random_state=SEED)
    mask=np.isin(d['groups'],train_groups)
    itr=np.flatnonzero(mask);ite=np.flatnonzero(~mask)
    assert not set(d['groups'][itr]).intersection(d['groups'][ite])
    return itr,ite


def inner_splits_fast(d, outer_train):
    if len(outer_train)>N_TUNE:
        selected,_=train_test_split(outer_train,train_size=N_TUNE,
                          stratify=d['strat'][outer_train],random_state=SEED)
    else: selected=outer_train
    groups,labels,_=group_info(d,selected)
    kfold=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED+11)
    for fold,(trgr,vagr) in enumerate(kfold.split(groups,labels),1):
        mask=np.isin(d['groups'][selected],groups[trgr])
        i1=selected[mask];i2=selected[~mask]
        assert not set(d['groups'][i1]).intersection(d['groups'][i2])
        yield fold,i1,i2


def prepare(d, idx_train, idx_val, feature_mode, seed):
    t=time.perf_counter()
    if d['kind']=='edge':
        # Curated conservative numeric set from prior leakage audit.
        names=np.asarray(d['names'],dtype=str)
        imputer=SimpleImputer(strategy='median',keep_empty_features=True)
        train=imputer.fit_transform(d['data'][idx_train]).astype('float32')
        val=imputer.transform(d['data'][idx_val]).astype('float32')
    else:
        train,val,feature_names,_,_=frame_split(d['data'],idx_train,idx_val)
        names=np.asarray(feature_names,dtype=str)
    # Common train-only mandatory cleaning, in both full and FS arms.
    variance=VarianceThreshold(threshold=0.0)
    train=variance.fit_transform(train)
    val=variance.transform(val)
    names=names[variance.get_support()]
    before=int(len(names))
    if feature_mode=='rf20':
        if sparse.issparse(train):
            keep,_=pearson_train_only(train.tocsr())
            selected,_=rf_select(train.tocsr(),d['label'][idx_train],keep,seed=seed,
                                 sample_limit=30000,trees=60,k=K)
        else:
            corr=np.nan_to_num(np.corrcoef(train,rowvar=False),nan=0.0)
            excluded=set()
            for i in range(train.shape[1]):
                if i in excluded: continue
                for j in range(i+1,train.shape[1]):
                    if j not in excluded and abs(corr[i,j])>0.95: excluded.add(j)
            keep=np.array([i for i in range(train.shape[1]) if i not in excluded])
            rf=RandomForestClassifier(n_estimators=60,max_depth=16,min_samples_leaf=2,
                                      random_state=seed,n_jobs=2)
            rng=np.random.default_rng(seed)
            chosen=rng.choice(train.shape[0],size=min(30000,train.shape[0]),replace=False)
            rf.fit(train[chosen][:,keep],d['label'][idx_train][chosen])
            order=np.argsort(-rf.feature_importances_,kind='stable')[:K]
            selected=keep[order]
        if len(selected)!=K: raise RuntimeError(f'only {len(selected)} selected features')
        train=train[:,selected];val=val[:,selected];names=names[selected]
    elif feature_mode!='all': raise ValueError(feature_mode)
    scaler=StandardScaler(with_mean=False)
    train=scaler.fit_transform(train)
    val=scaler.transform(val)
    train=train.astype('float32');val=val.astype('float32')
    return train,val,names.tolist(),{'candidate_features_post_cleaning':before,
          'selected_feature_count':int(train.shape[1]),
          'prepare_seconds':round(time.perf_counter()-t,3)}


def oversample(train, y, seed):
    counts=pd.Series(y).value_counts()
    if len(counts)<2 or counts.min()<3: raise ValueError('SMOTE class has fewer than three samples')
    # Matches prior tuning neighbor setting. Sparse input stays sparse.
    sampler=SMOTE(random_state=seed,k_neighbors=NearestNeighbors(
        n_neighbors=3,algorithm='ball_tree',n_jobs=2))
    return sampler.fit_resample(train,y)


def compatible(model, x):
    # GaussianNB cannot accept sparse matrices; densify only if needed.
    if model.__class__.__name__ == 'GaussianNB' and sparse.issparse(x):
        return x.toarray()
    return x


def fit_predict(code, task, params, train, y_train, val, y_val, seed):
    start=time.perf_counter()
    model=model_for(code,task,params,seed)
    tr=compatible(model,train)
    va=compatible(model,val)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        model.fit(tr,y_train)
    fit_sec=time.perf_counter()-start
    start=time.perf_counter()
    pred=model.predict(va)
    pred_sec=time.perf_counter()-start
    scores={'macro_f1':float(f1_score(y_val,pred,average='macro',zero_division=0)),
            'accuracy':float(accuracy_score(y_val,pred)),
            'balanced_accuracy':float(balanced_accuracy_score(y_val,pred)),
            'fit_seconds':float(fit_sec),
            'predict_seconds':float(pred_sec),
            'warnings':' | '.join(str(q.message)[:180] for q in w[:4])}
    return scores, pred


def cv_path(dset, code): return OUT/dset/'cv'/f'{code}.csv'
def outer_path(dset, code): return OUT/dset/'outer'/f'{code}.csv'


def build_manifest(d):
    itr,ite=split_outer_fast(d)
    obj={'dataset':d['kind'],'rows':int(d['n']),
      'outer_train_rows':len(itr),'outer_test_rows':len(ite),
      'outer_train_test_group_overlap':len(set(d['groups'][itr]).intersection(d['groups'][ite])),
      'outer_stratification_label':'group-level first attack type (strictly group-disjoint; approximate row balance)','grouping':'hash of original cleaned candidate input columns',
      'seed':SEED,'inner_folds':3,'split_strategy':'80/20 stratified group-level split, 3 stratified group-level inner folds', 'inner_subsample_rows':min(N_TUNE,len(itr)),
      'arms':{'A':'all/default','B':'all/tuned','C':'rf20/default','D':'rf20/tuned'},
      'primary_criterion':'mean inner-fold macro F1','feature_selection':'training-only RF ranking of binary label, after train-only Pearson filter; top 20',
      'all_definition':'all nonconstant, eligible features after train-fitted imputation/encoding; without Pearson filter or ranking',
      'common_preprocessing':'train-only impute, encode if needed, variance removal, scaling (with_mean=False), SMOTE after selection',
      'per_class':'class labels from each dataset; ToN and Edge results are not directly comparable',
      'known_limitation':'Prior exploratory use of both datasets influenced feature choices; outer holdout is exploratory, not never-seen independent confirmation.',
      'SMOTE_limitation':'SMOTE interpolation across one-hot variables may produce fractional dummy values on ToN-IoT.',
      'hardware_timing_limitation':'Use only timings measured in the same execution environment; CV search and preprocessing time should be reported separately.',
      'data_path':d['path'], 'candidate_grids':GRIDS,
      'group_label_conflicts':group_info(d,np.arange(d['n']))[2],
      'data_sha256':hashlib.sha256(Path(d['path']).read_bytes()).hexdigest()}
    protocol_path=OUT/d['kind']/'PROTOCOL.json'
    if protocol_path.exists():
        old=json.loads(protocol_path.read_text(encoding='utf-8'))
        if old.get('data_sha256') not in (None,obj['data_sha256']):
            raise RuntimeError('Dataset file differs from previously saved runs. Do not merge them!')
        if old.get('seed') != obj['seed']:
            raise RuntimeError('Split seed differs from previous runs. Do not merge results!')
    atomic_json(obj,protocol_path)
    return itr,ite


def do_cv(d,code,tasks=TASKS):
    itr,ite=split_outer_fast(d)
    target=cv_path(d['kind'],code);rows=load_rows(target)
    done={(str(q['mode']),str(q['task']),int(q['fold']),str(q['candidate']))
          for q in rows if str(q.get('status'))=='ok'}
    print('CV',d['kind'],code,'already finished',len(done),flush=True)
    for fold,idx_train,idx_val in inner_splits_fast(d,itr):
      for mode in MODES:
        req={(mode,task,fold,candidate) for task in tasks for candidate,_ in GRIDS[code]}
        if req.issubset(done):continue
        x_train,x_val,features,prep=prepare(d,idx_train,idx_val,mode,SEED+fold)
        for task in tasks:
            y=(d['label'] if task=='binary' else d['multi'])
            y_train,y_val=y[idx_train],y[idx_val]
            xb,yb=oversample(x_train,y_train,SEED+fold)
            for candidate,params in GRIDS[code]:
                key=(mode,task,fold,candidate)
                if key in done:continue
                row={'dataset':d['kind'],'classifier':code,'mode':mode,'task':task,
                    'fold':fold,'candidate':candidate,'params_json':json.dumps(params,sort_keys=True),
                    'status':'ok','candidate_features_post_cleaning':prep['candidate_features_post_cleaning'],
                    'selected_feature_count':len(features),'train_rows':len(idx_train),
                    'val_rows':len(idx_val),'balanced_rows':int(xb.shape[0]),
                    'preprocess_seconds':prep['prepare_seconds']}
                try:
                    metrics,_=fit_predict(code,task,params,xb,yb,x_val,y_val,SEED+fold)
                    row.update(metrics)
                except Exception as e:
                    row.update(status='error',macro_f1=np.nan,accuracy=np.nan,
                               balanced_accuracy=np.nan,fit_seconds=np.nan,predict_seconds=np.nan,
                               warnings=repr(e)[:1000])
                rows=[r for r in rows if (str(r['mode']),str(r['task']),int(r['fold']),str(r['candidate']))!=key]
                rows.append(row)
                atomic_csv(pd.DataFrame(rows),target)
                if row['status']=='ok':done.add(key)
                print('CV',d['kind'],code,mode,task,f'{fold}/3',candidate,
                      row['status'],round(row['macro_f1'],6) if row['status']=='ok' else row['warnings'],flush=True)
            del xb,yb;gc.collect()
        del x_train,x_val;gc.collect()
    return len(done)


def selected(dset,code,mode,task):
    rows=pd.DataFrame(load_rows(cv_path(dset,code)))
    if rows.empty:return None
    subset=rows[(rows['status']=='ok')&(rows['mode']==mode)&(rows['task']==task)]
    summary=subset.groupby('candidate',as_index=False).agg(mean_f1=('macro_f1','mean'),n=('fold','nunique'))
    summary=summary[summary.n==3]
    if len(summary)!=len(GRIDS[code]):return None
    summary['base_tie']=summary.candidate.map(lambda c: 0 if c=='base' else 1)
    summary=summary.sort_values(['mean_f1','base_tie'],ascending=[False,True])
    best=summary.iloc[0]
    return dict(candidate=str(best.candidate),inner_mean_macro_f1=float(best.mean_f1),
                inner_score_base=float(summary[summary.candidate=='base'].iloc[0].mean_f1))


def do_outer(d,code,tasks=TASKS):
    itr,ite=split_outer_fast(d)
    target=outer_path(d['kind'],code);rows=load_rows(target)
    done={(str(r['mode']),str(r['task']),str(r['version'])) for r in rows if str(r.get('status'))=='ok'}
    for mode in MODES:
        pending={ (mode,task,version) for task in tasks for version in VERSIONS}
        if pending.issubset(done):continue
        x_train,x_test,features,prep=prepare(d,itr,ite,mode,SEED+500)
        for task in tasks:
            y=(d['label'] if task=='binary' else d['multi'])
            y_train,y_test=y[itr],y[ite]
            xb,yb=oversample(x_train,y_train,SEED+500)
            for version in VERSIONS:
                key=(mode,task,version)
                if key in done:continue
                if version=='default':
                    choice={'candidate':'base','inner_mean_macro_f1':None,'inner_score_base':None}
                else:
                    choice=selected(d['kind'],code,mode,task)
                    if choice is None:
                        print('Outer deferred; incomplete CV:',d['kind'],code,mode,task,flush=True)
                        continue
                params=dict(GRIDS[code])[choice['candidate']]
                row={'dataset':d['kind'],'classifier':code,'mode':mode,'task':task,
                    'version':version,'arm':{'all':{'default':'A','tuned':'B'},
                     'rf20':{'default':'C','tuned':'D'}}[mode][version],
                    'candidate':choice['candidate'],'params_json':json.dumps(params,sort_keys=True),
                    'inner_mean_macro_f1':choice['inner_mean_macro_f1'],
                    'train_rows':len(itr),'test_rows':len(ite),'balanced_rows':int(xb.shape[0]),
                    'candidate_features_post_cleaning':prep['candidate_features_post_cleaning'],
                    'selected_feature_count':len(features),'preprocess_seconds':prep['prepare_seconds'],
                    'status':'ok'}
                try:
                    metrics,pred=fit_predict(code,task,params,xb,yb,x_test,y_test,SEED+500)
                    row.update(metrics)
                    classnames=(['Normal','Attack'] if task=='binary' else d['class_names'])
                    report=classification_report(y_test,pred,labels=np.arange(len(classnames)),
                                target_names=classnames,output_dict=True,zero_division=0)
                    atomic_npz({'row_index':ite,'y_true':y_test,'y_pred':pred},
                       OUT/d['kind']/'predictions'/f'{code}_{task}_{row["arm"]}.npz')
                    atomic_json({'row':row,'selected_features':features,
                       'per_class':report,'class_order':classnames},
                       OUT/d['kind']/'per_class'/f'{code}_{task}_{row["arm"]}.json')
                except Exception as e:
                    row.update(status='error',macro_f1=np.nan,accuracy=np.nan,
                           balanced_accuracy=np.nan,fit_seconds=np.nan,predict_seconds=np.nan,
                           warnings=repr(e)[:1000])
                rows=[r for r in rows if (str(r['mode']),str(r['task']),str(r['version']))!=key]
                rows.append(row);atomic_csv(pd.DataFrame(rows),target)
                if row['status']=='ok':done.add(key)
                print('OUTER',d['kind'],code,mode,task,version,row['status'],
                      round(row['macro_f1'],6) if row['status']=='ok' else row['warnings'],flush=True)
            del xb,yb;gc.collect()
        del x_train,x_test;gc.collect()
    return len(done)


def make_summary():
    rows=[];cv=[]
    for dataset in ('ton','edge'):
        for code in MODEL_NAMES:
            rows+=load_rows(outer_path(dataset,code))
            cv+=load_rows(cv_path(dataset,code))
    if rows:
        df=pd.DataFrame(rows)
        df=df.sort_values(['dataset','task','classifier','arm'])
        atomic_csv(df,OUT/'FOUR_ARM_ALL_RESULTS.csv')
        wide=df[df.status=='ok'].pivot_table(index=['dataset','task','classifier'],
                       columns='arm',values='macro_f1',aggfunc='first').reset_index()
        for a,b,col in [('B','A','tuning_gain_full'),('C','A','FS_gain_default'),
                        ('D','C','tuning_gain_FS'),('D','B','FS_gain_tuned')]:
            if a in wide and b in wide:wide[col]=wide[a]-wide[b]
        if all(k in wide for k in ('A','B','C','D')):
            wide['interaction']=wide['D']-wide['C']-wide['B']+wide['A']
        atomic_csv(wide,OUT/'FOUR_ARM_PAIRED_COMPARISONS.csv')
    if cv: atomic_csv(pd.DataFrame(cv),OUT/'INNER_CV_ALL_CANDIDATES.csv')


def status():
    for dataset in ('ton','edge'):
        print('\n',dataset.upper())
        total_cv=total_outer=0
        for code in MODEL_NAMES:
            a=load_rows(cv_path(dataset,code));b=load_rows(outer_path(dataset,code))
            nc=len({(r['mode'],r['task'],int(r['fold']),r['candidate']) for r in a if r['status']=='ok'})
            no=len({(r['mode'],r['task'],r['version']) for r in b if r['status']=='ok'})
            exp=2*2*3*len(GRIDS[code]);total_cv+=nc;total_outer+=no
            print(f'{code:3s} CV {nc:3d}/{exp:3d}; outer {no}/8')
        print(f'TOTAL CV {total_cv}/300; outer {total_outer}/64')
    make_summary()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',choices=['ton','edge'])
    p.add_argument('--models',nargs='+',choices=MODEL_NAMES,default=list(MODEL_NAMES))
    p.add_argument('--phase',choices=['cv','outer','all','status'],default='all')
    args=p.parse_args()
    if args.phase=='status':return status()
    if not args.dataset:p.error('--dataset required')
    d=load_dataset(args.dataset);build_manifest(d)
    print('Dataset',args.dataset,'rows',d['n'],'models',args.models,flush=True)
    for code in args.models:
        if args.phase in ('cv','all'):do_cv(d,code)
        if args.phase in ('outer','all'):do_outer(d,code)
        make_summary()
    status()

if __name__=='__main__':main()
