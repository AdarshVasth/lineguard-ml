import numpy as np
import pandas as pd
import streamlit as st
from model import generate,fit,parse_csv,evaluate

st.set_page_config(page_title='LineGuard ML',page_icon='📏',layout='wide')
st.title('LineGuard ML')
st.caption('Robust regression · synthetic calibration · local CPU')
st.info('RANSAC searches for a linear consensus; ordinary least squares fits all supplied points. A consensus flag is a model decision, not proof that a measurement is wrong. This is an educational calibration lab, not a validated measuring instrument.')

@st.cache_resource
def train_csv(text):return fit(parse_csv(text))

original,_=generate()
mode=st.selectbox('Measurement data',['Original synthetic sample','Paste CSV'])
if mode=='Paste CSV':
    text=st.text_area('Measurement CSV',original.to_csv(index=False),height=220)
    try:calibration=train_csv(text)
    except (ValueError,TypeError) as error:
        st.error(str(error));st.stop()
    st.caption('Custom fits have no independent validation set here. No accuracy estimate is claimed for this CSV.')
else:
    calibration=train_csv(original.to_csv(index=False))

pixel=st.slider('Pixel reading to estimate',0.,1000.,500.,1.)
prediction=calibration.predict([pixel]).iloc[0]
a,b=st.columns(2)
a.metric('RANSAC estimate',f'{prediction.ransac_mm:.3f} mm')
b.metric('OLS estimate',f'{prediction.ols_mm:.3f} mm')
if not calibration.train.pixels.min()<=pixel<=calibration.train.pixels.max():
    st.warning('This pixel reading is outside the supplied training range: the estimate extrapolates.')
st.caption('No uncertainty interval or real-world accuracy guarantee is available. Negative estimates are not clipped.')
audit=calibration.audit()
st.subheader('Measurements and consensus')
view=audit.assign(status=np.where(audit.consensus_inlier,'Consensus inlier','Outside consensus'))
st.scatter_chart(view,x='pixels',y='mm',color='status')
grid=calibration.predict(np.linspace(calibration.train.pixels.min(),calibration.train.pixels.max(),100)).set_index('pixels')
st.line_chart(grid)
st.dataframe(audit)
st.caption('The saved consensus mask comes from RANSAC model selection. After the final refit, a row’s residual can disagree with that mask; both are shown separately. No points are deleted.')
st.download_button('Download fit audit',audit.to_csv(index=False),'lineguard-fit.csv','text/csv')
with st.expander('Fitted equations'):
    st.write(f'RANSAC: mm = {calibration.robust.estimator_.intercept_:.6f} + {calibration.robust.estimator_.coef_[0]:.6f} × pixels')
    st.write(f'OLS: mm = {calibration.ordinary.intercept_:.6f} + {calibration.ordinary.coef_[0]:.6f} × pixels')
if mode=='Original synthetic sample':
    test,_=generate(60,10017,0)
    report,heldout=evaluate(calibration,test)
    with st.expander('Independent clean synthetic benchmark'):
        st.json(report)
        st.download_button('Download held-out predictions',heldout.to_csv(index_label='synthetic_row'),'lineguard-test.csv','text/csv')
        st.write('100 training rows with 20 injected positive offsets; 60 separate clean test rows. Offset flags and clean training targets are never supplied to either fit. The test assesses the clean process, not performance on corrupted future measurements.')
with st.expander('Protocol and limitations'):
    st.write('Both models use the same supplied pixels and mm values. RANSAC settings are fixed: min_samples=2, threshold=1.5 mm, max_trials=100, stop_probability=0.99, seed=17. The threshold was not selected from test results. Changing settings after viewing this benchmark requires fresh final test data.')
    st.write('Assumes one straight-line relationship and a sufficiently strong consensus. Multiple valid lines, high contamination, leverage points, nonlinear calibration or changing noise can mislead the fit. The stopping probability is an algorithm setting, not predictive confidence. Custom CSVs remain in process cache until restart; use anonymous non-sensitive examples.')
