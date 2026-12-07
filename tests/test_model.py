import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression,RANSACRegressor
from model import generate,fit,evaluate,parse_csv,validate

@pytest.fixture(scope='module')
def calibration():
    train,_=generate();return fit(train)


def test_fit_sees_only_supplied_measurements(monkeypatch):
    calls=[];original=RANSACRegressor.fit
    def spy(self,x,y,*args,**kwargs):
        calls.append((x.copy(),y.copy()));return original(self,x,y,*args,**kwargs)
    monkeypatch.setattr(RANSACRegressor,'fit',spy)
    train,metadata=generate();test,_=generate(60,10017,0)
    m=fit(train)
    np.testing.assert_array_equal(calls[0][0],train[['pixels']])
    np.testing.assert_array_equal(calls[0][1],train.mm)
    assert calls[0][0].shape==(100,1) and set(train.index).isdisjoint(test.index)
    report,_=evaluate(m,test);assert len(calls)==1 and report['test_rows']==60
    # Truth/offset metadata is a separate frame and cannot enter the fit schema.
    with pytest.raises(ValueError):fit(train.join(metadata))


def test_known_line_and_model_responds_to_targets():
    frame=pd.DataFrame({'pixels':np.linspace(0,100,10),'mm':2+.08*np.linspace(0,100,10)})
    m=fit(frame)
    assert m.robust.estimator_.coef_[0]==pytest.approx(.08)
    assert m.predict([50]).ransac_mm.iloc[0]==pytest.approx(6)
    shifted=fit(frame.assign(mm=frame.mm+10))
    np.testing.assert_allclose(shifted.predict([20,80]).ransac_mm,m.predict([20,80]).ransac_mm+10)


def test_consensus_final_refit_and_audit(calibration):
    m=calibration;mask=m.robust.inlier_mask_;train=m.train
    refit=LinearRegression().fit(train[['pixels']].to_numpy()[mask],train.mm.to_numpy()[mask])
    np.testing.assert_allclose(m.robust.estimator_.coef_,refit.coef_)
    assert m.robust.estimator_.intercept_==pytest.approx(refit.intercept_)
    audit=m.audit()
    assert len(audit)==100 and audit.index.equals(train.index)
    np.testing.assert_array_equal(audit.consensus_inlier,mask)
    np.testing.assert_allclose(audit.final_absolute_residual,np.abs(audit.mm-audit.ransac_mm))
    assert 1<=m.robust.n_trials_<=100


def test_independent_clean_evaluation_and_determinism(calibration):
    train,metadata=generate();test,_=generate(60,10017,0)
    report,audit=evaluate(calibration,test)
    assert report['ransac_test_mae']==pytest.approx(np.mean(abs(audit.mm-audit.ransac_mm)))
    assert report['ols_test_mae']==pytest.approx(np.mean(abs(audit.mm-audit.ols_mm)))
    # Broad regression guard for this specific large-offset simulation only.
    assert report['ransac_test_mae']<1 and report['ransac_test_mae']<report['ols_test_mae']
    repeated=fit(train)
    np.testing.assert_array_equal(repeated.robust.inlier_mask_,calibration.robust.inlier_mask_)
    np.testing.assert_allclose(repeated.predict([0,500,1000]),calibration.predict([0,500,1000]))
    assert metadata.injected_offset.sum()==20
    pd.testing.assert_frame_equal(train,generate()[0])


@pytest.mark.parametrize('frame',[
 pd.DataFrame({'pixels':[0,1,2,3,4,5],'mm':[1]*6}),
 pd.DataFrame({'pixels':[0,20,40,60,80,np.nan],'mm':[1]*6}),
 pd.DataFrame({'pixels':[0,20,40,60,80,1001],'mm':[1]*6}),
 pd.DataFrame({'pixels':[0,20,40,60,80,100],'mm':[1,1,1,1,1,501]}),
 pd.DataFrame({'mm':[1]*6,'pixels':range(6)})])
def test_bad_training_data(frame):
    with pytest.raises(ValueError):validate(frame)


def test_csv_validation_and_prediction_bounds(calibration):
    frame,_=generate()
    parsed=parse_csv(frame.to_csv(index=False));pd.testing.assert_frame_equal(parsed,frame.reset_index(drop=True))
    for text in ['', 'x\n1','pixels,mm\n0,NaN','x'*15001]:
        with pytest.raises(ValueError):parse_csv(text)
    for value in [[-1],[1001],[np.nan],[],[[1]]]:
        with pytest.raises(ValueError):calibration.predict(value)


def test_input_copy_and_no_clipping():
    frame=pd.DataFrame({'pixels':[0,20,40,60,80,100],'mm':[-10,-8,-6,-4,-2,0]})
    m=fit(frame);frame.loc[0,'mm']=100
    assert m.train.mm.iloc[0]==-10
    assert m.predict([0]).ransac_mm.iloc[0]==pytest.approx(-10)
