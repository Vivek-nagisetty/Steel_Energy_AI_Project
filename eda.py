import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pipeline import ROOT,load_data,TARGET

def main():
    d=load_data(ROOT/'data/Steel_industry_data.csv').set_index('date'); y=d[TARGET]; out=ROOT/'outputs'; out.mkdir(exist_ok=True)
    def save(name,title,ylabel):
        plt.title(title); plt.ylabel(ylabel); plt.tight_layout(); plt.savefig(out/f'{name}.png',dpi=150); plt.close()
    plt.figure(figsize=(11,4)); y.resample('D').sum().plot(color='#35685d'); save('01_daily','Daily electricity consumption','kWh/day')
    plt.figure(figsize=(10,4)); m=y.resample('MS').sum(); plt.bar(m.index.strftime('%b'),m,color='#bb805b'); save('02_monthly','Monthly electricity consumption','kWh/month')
    h=d.assign(hour=d.index.hour,weekday=d.index.dayofweek).pivot_table(index='weekday',columns='hour',values=TARGET,aggfunc='mean'); plt.figure(figsize=(11,4)); plt.imshow(h,aspect='auto',cmap='YlGnBu'); plt.yticks(range(7),['Mon','Tue','Wed','Thu','Fri','Sat','Sun']); plt.xticks(range(24)); plt.xlabel('Hour'); plt.colorbar(label='Mean kWh'); save('03_hourly','Demand by weekday and hour','Weekday')
    plt.figure(figsize=(8,4)); y.hist(bins=40,color='#756798'); save('04_distribution','Distribution of quarter-hour readings','Frequency');
    plt.figure(figsize=(8,4)); groups=list(d.groupby('Load_Type')); plt.violinplot([g[TARGET] for _,g in groups],showmedians=True); plt.xticks(range(1,len(groups)+1),[n for n,_ in groups]); save('05_load','Consumption by recorded load type','kWh')
    plt.figure(figsize=(8,4)); plt.scatter(y,d['CO2(tCO2)'],s=5,alpha=.25,color='#35685d'); plt.xlabel('Usage (kWh)'); save('06_carbon','Energy and reported carbon indicator','Reported CO2 (source units)')
    plt.figure(figsize=(9,7)); c=d.select_dtypes('number').corr(); plt.imshow(c,cmap='RdBu_r',vmin=-1,vmax=1); plt.xticks(range(len(c)),c.columns,rotation=65,ha='right',fontsize=7); plt.yticks(range(len(c)),c.columns,fontsize=7); plt.colorbar(label='Pearson r'); save('07_correlation','Electrical variable correlations','')
    plt.figure(figsize=(8,4)); groups=list(d.groupby('WeekStatus')); plt.boxplot([g[TARGET] for _,g in groups]); plt.xticks(range(1,len(groups)+1),[n for n,_ in groups]); save('08_week','Weekday and weekend demand','kWh')
    daily=y.resample('D').sum(); cal=daily.to_frame('energy'); cal['week']=((cal.index-dayly_start(daily)).days//7); cal['day']=cal.index.dayofweek; pivot=cal.pivot(index='day',columns='week',values='energy'); plt.figure(figsize=(12,3)); plt.imshow(pivot,aspect='auto',cmap='YlOrBr'); plt.yticks(range(7),['Mon','Tue','Wed','Thu','Fri','Sat','Sun']); plt.xlabel('Week index'); plt.colorbar(label='Daily kWh'); save('09_calendar','Daily consumption calendar','Weekday')
    plt.figure(figsize=(11,4)); daily.plot(alpha=.4,color='#7b9b9a'); daily.rolling(7).mean().plot(color='#a45d46',label='7-day average'); plt.legend(); save('10_rolling','Daily energy and weekly rolling mean','kWh/day')
    p=pd.read_csv(out/'test_predictions.csv',parse_dates=['date']); plt.figure(figsize=(11,4)); q=p.iloc[:192]; plt.plot(q.date,q.actual,label='Actual'); plt.plot(q.date,q.predicted,label='Forecast'); plt.legend(); save('11_forecasts','First 48 hours of held-out forecasts','kWh')
    plt.figure(figsize=(8,4)); plt.hist(p.actual-p.predicted,bins=50,color='#756798'); plt.xlabel('Actual minus forecast (kWh)'); save('12_residuals','Held-out forecast residuals','Frequency')
    print('Total kWh:',y.sum(),'Monthly maximum:',m.idxmax(),m.max(),'Weekday mean:',d.groupby('WeekStatus')[TARGET].mean().to_dict())
def dayly_start(daily): return daily.index[0]-pd.Timedelta(days=daily.index[0].dayofweek)
if __name__=='__main__': main()
