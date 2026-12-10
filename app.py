import streamlit as st
import pandas as pd
import joblib
from pipeline import ROOT, TARGET, load_data, next_features
st.set_page_config(page_title='Steel Energy Intelligence',layout='wide')
st.title('Steel Energy Intelligence')
st.caption('Historical demonstration; not a live industrial feed')
source=st.file_uploader('Upload consecutive historical readings (optional)',type='csv')
try:
    d=load_data(source if source is not None else ROOT/'data/Steel_industry_data.csv')
    pack=joblib.load(ROOT/'models/energy.joblib')
except Exception as e:
    st.error(str(e)); st.stop()
page=st.sidebar.radio('View',['Overview','Forecast','Sustainability','Model performance'])
if page=='Overview':
    a,b,c=st.columns(3); a.metric('Total kWh',f'{d[TARGET].sum():,.1f}'); b.metric('Mean interval kWh',f'{d[TARGET].mean():.2f}'); c.metric('Peak interval kWh',f'{d[TARGET].max():.2f}')
    st.line_chart(d.set_index('date')[TARGET].resample('D').sum())
elif page=='Forecast':
    try:
        timestamp,x=next_features(d); model=pack['model']; p=float(x.lag_1.iloc[0] if model is None else max(0,model.predict(x)[0])); st.metric(f'Forecast for {timestamp}',f'{p:.2f} kWh'); st.caption(pack['name']); st.line_chart(d.set_index('date')[TARGET].tail(96));
        if p>=pack['threshold']: st.warning('High-demand alert: review flexible loads and operating schedule.')
        else: st.info('Below historical high-demand threshold.')
    except ValueError as e: st.error(str(e))
elif page=='Sustainability':
    pct=st.slider('Hypothetical consumption reduction (%)',0,25,5); st.metric('Scenario energy savings (kWh)',f'{d[TARGET].sum()*pct/100:,.1f}'); st.caption('Scenario only; no measured savings or verified carbon conversion.');
    if 'CO2(tCO2)' in d: st.line_chart(d.set_index('date')['CO2(tCO2)'].resample('D').mean()); st.caption('Mean reported carbon indicator; unit requires source clarification.')
else:
    st.write('Validation'); st.dataframe(pd.read_csv(ROOT/'outputs/validation_metrics.csv')); st.write('Held-out test'); st.dataframe(pd.read_csv(ROOT/'outputs/test_metrics.csv')); st.image(str(ROOT/'outputs/11_forecasts.png')); st.image(str(ROOT/'outputs/12_residuals.png'))
