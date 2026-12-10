"""Quarter-hour energy forecasting; all features refer to the target timestamp."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parent
TARGET = 'Usage_kWh'
LAGS = (1, 4, 96, 672)
FEATURES = ['hour_sin','hour_cos','weekday','month','weekend'] + [f'lag_{n}' for n in LAGS] + ['mean_4','mean_96','std_96']

def load_data(source):
    df = pd.read_csv(source)
    if not {'date', TARGET}.issubset(df.columns):
        raise ValueError('Missing date or Usage_kWh')
    df['date'] = pd.to_datetime(df['date'], format='%d/%m/%Y %H:%M', errors='raise')
    df[TARGET] = pd.to_numeric(df[TARGET], errors='raise')
    df = df.sort_values('date').reset_index(drop=True)
    if df.date.isna().any() or df.date.duplicated().any() or not df.date.diff().iloc[1:].eq(pd.Timedelta(minutes=15)).all():
        raise ValueError('Timestamps must be unique and 15 minutes apart')
    if not np.isfinite(df[TARGET]).all() or (df[TARGET] < 0).any():
        raise ValueError('Invalid electricity readings')
    return df

def features(df):
    t = df.date.dt
    slot = t.hour * 4 + t.minute / 15
    f = pd.DataFrame({'hour_sin':np.sin(2*np.pi*slot/96),'hour_cos':np.cos(2*np.pi*slot/96), 'weekday':t.dayofweek,'month':t.month,'weekend':(t.dayofweek>=5).astype(int)}, index=df.index)
    for n in LAGS:
        f[f'lag_{n}'] = df[TARGET].shift(n)
    past = df[TARGET].shift(1)
    f['mean_4'] = past.rolling(4).mean()
    f['mean_96'] = past.rolling(96).mean()
    f['std_96'] = past.rolling(96).std()
    return f[FEATURES]

def next_features(df):
    if len(df) < max(LAGS):
        raise ValueError('At least 672 consecutive observations required')
    new = pd.DataFrame({'date':[df.date.iloc[-1]+pd.Timedelta(minutes=15)],TARGET:[np.nan]})
    f = features(pd.concat([df[['date',TARGET]],new],ignore_index=True)).tail(1)
    return new.date.iloc[0], f
