"""Train on past data, select on validation, test once on held-out months."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from pipeline import ROOT, TARGET, FEATURES, load_data, features

def metrics(y,p):
    return {'MAE':mean_absolute_error(y,p),'RMSE':np.sqrt(mean_squared_error(y,p)), 'R2':r2_score(y,p),'WAPE_pct':100*np.abs(y-p).sum()/np.abs(y).sum() if np.abs(y).sum() else np.nan}

def main():
    df=load_data(ROOT/'data/Steel_industry_data.csv')
    x=features(df); valid=x.notna().all(axis=1)
    train=valid & (df.date<'2018-09-01'); val=valid & (df.date>='2018-09-01') & (df.date<'2018-11-01'); test=valid & (df.date>='2018-11-01')
    y=df[TARGET]
    candidates={'Persistence':None,'Random forest':RandomForestRegressor(n_estimators=120,max_depth=12,min_samples_leaf=5,n_jobs=2,random_state=37),'Histogram gradient boosting':HistGradientBoostingRegressor(max_iter=180,learning_rate=.07,max_leaf_nodes=23,random_state=37)}
    records=[]
    for name,model in candidates.items():
        if model is not None: model.fit(x.loc[train],y.loc[train])
        p=x.loc[val,'lag_1'].to_numpy() if model is None else np.maximum(0,model.predict(x.loc[val]))
        records.append({'model':name,**metrics(y.loc[val].to_numpy(),p)})
    table=pd.DataFrame(records).sort_values('MAE'); table.to_csv(ROOT/'outputs/validation_metrics.csv',index=False)
    winner=table.iloc[0]['model']; model=candidates[winner]
    if model is not None: model.fit(x.loc[train|val],y.loc[train|val])
    yt=y.loc[test].to_numpy(); base=x.loc[test,'lag_1'].to_numpy(); pred=base if model is None else np.maximum(0,model.predict(x.loc[test]))
    pd.DataFrame([{'model':'Persistence',**metrics(yt,base)},{'model':winner,**metrics(yt,pred)}]).drop_duplicates('model').to_csv(ROOT/'outputs/test_metrics.csv',index=False)
    threshold=float(y.loc[train|val].quantile(.9)); peak=yt>=threshold
    pd.DataFrame({'date':df.loc[test,'date'],'actual':yt,'predicted':pred,'baseline':base}).to_csv(ROOT/'outputs/test_predictions.csv',index=False)
    joblib.dump({'model':model,'name':winner,'features':FEATURES,'threshold':threshold},ROOT/'models/energy.joblib')
    info={'winner':winner,'train_rows':int(train.sum()),'validation_rows':int(val.sum()),'test_rows':int(test.sum()),'peak_threshold':threshold,'peak_MAE':float(np.abs(yt[peak]-pred[peak]).mean()),'peak_baseline_MAE':float(np.abs(yt[peak]-base[peak]).mean())}
    (ROOT/'outputs/run_summary.json').write_text(json.dumps(info,indent=2)); print(table.to_string(index=False)); print(info)
if __name__=='__main__': main()
