"""Run from heart_twin_project using python nhanes_models.py."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits
from train_model import load_data

def forest(x,y,v):
    rng = np.random.default_rng(42)
    groups = [np.flatnonzero(y == c) for c in (0,1)]
    pred = np.zeros(len(v))
    for seed in range(500):
        sample = np.concatenate([rng.choice(g,len(groups[1])) for g in groups])
        tree = DecisionTreeClassifier(max_features='sqrt',min_samples_leaf=5,random_state=seed)
        pred += tree.fit(x[sample],y[sample]).predict_proba(v)[:,1]
    return pred / 500

def candidates(weight):
    models = {
        'Weighted logistic':make_pipeline(StandardScaler(),LogisticRegression(C=.01,class_weight='balanced')),
        'Spline logistic':make_pipeline(SplineTransformer(n_knots=4,degree=2),LogisticRegression(C=.3)),
        'Weighted histogram boosting':HistGradientBoostingClassifier(class_weight='balanced',max_iter=60,max_leaf_nodes=5,learning_rate=.05,random_state=42)}
    try:
        from xgboost import XGBClassifier
        models['XGBoost']=XGBClassifier(max_depth=2,n_estimators=80,learning_rate=.05,scale_pos_weight=weight,n_jobs=2,random_state=42)
    except ImportError as error:
        print(error)
    try:
        from lightgbm import LGBMClassifier
        models['LightGBM']=LGBMClassifier(num_leaves=5,n_estimators=80,learning_rate=.05,scale_pos_weight=weight,n_jobs=2,verbosity=-1,random_state=42)
    except ImportError as error:
        print(error)
    try:
        from catboost import CatBoostClassifier
        models['CatBoost']=CatBoostClassifier(depth=3,iterations=80,learning_rate=.05,scale_pos_weight=weight,thread_count=2,verbose=False,allow_writing_files=False,random_seed=42)
    except ImportError as error:
        print(error)
    return models

def run():
    root = Path(__file__).resolve().parent / 'data'
    saved = root.parent / 'models_nhanes'
    X,Y=load_data(root/'nhanes.csv')
    dev=pd.read_csv(saved/'development_predictions.csv')
    idx=dev.csv_row_index
    y=dev.actual.to_numpy()
    if not idx.is_unique or not np.array_equal(Y.iloc[idx],y) or set(dev.fold)!=set(range(5)):
        raise ValueError('Check original row order and fold assignments')
    X=X.iloc[idx].to_numpy()
    scores=dev[['logistic_regression','hist_gradient_boosting']].copy()
    for fold in range(5):
        valid=dev.fold.to_numpy()==fold
        imputer=SimpleImputer(strategy='median')
        x=imputer.fit_transform(X[~valid])
        v=imputer.transform(X[valid])
        train=y[~valid]
        scores.loc[valid,'Balanced forest']=forest(x,train,v)
        for name,model in candidates((train==0).sum()/train.sum()).items():
            scores.loc[valid,name]=model.fit(x,train).predict_proba(v)[:,1]
    rows=[]
    for name,p in scores.items():
        for fraction in [.05,.10,.20]:
            # Compare under the same flagging budget within each validation fold.
            rank=p.groupby(dev.fold).rank(method='first',ascending=False,pct=True)
            flag=rank<=fraction
            rows.append(dict(model=name,AP=average_precision_score(y,p),AUROC=roc_auc_score(y,p),
                fraction=fraction,flagged=flag.sum(),events_found=y[flag].sum(),
                accuracy=(y==flag).mean(),precision=y[flag].mean(),recall=y[flag].sum()/y.sum()))
    table=pd.DataFrame(rows).sort_values(['fraction','AP'],ascending=[True,False])
    print(table.round(4).to_string(index=False))
    table.to_csv('nhanes_results.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
