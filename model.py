"""Outlier-resistant linear calibration on original synthetic measurements."""
from dataclasses import dataclass
from io import StringIO
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression,RANSACRegressor

COLUMNS=['pixels','mm']


def validate(frame):
    if not isinstance(frame,pd.DataFrame) or list(frame.columns)!=COLUMNS or not 6<=len(frame)<=200:
        raise ValueError('Use exactly pixels,mm columns and 6–200 rows')
    x=frame.to_numpy(dtype=float)
    if not np.isfinite(x).all() or ((x[:,0]<0)|(x[:,0]>1000)|(x[:,1]<-200)|(x[:,1]>500)).any():
        raise ValueError('Use finite pixels in [0,1000] and mm in [-200,500]')
    if np.ptp(x[:,0])<10:raise ValueError('Pixel readings must span at least 10 pixels')
    return x[:,0:1],x[:,1]


def parse_csv(text):
    if not isinstance(text,str) or not 1<=len(text)<=15000:raise ValueError('Paste at most 15000 characters of CSV')
    try:frame=pd.read_csv(StringIO(text))
    except (pd.errors.ParserError,pd.errors.EmptyDataError) as error:raise ValueError('Invalid CSV') from error
    validate(frame)
    return frame


def generate(n=100,seed=17,corrupted=20):
    if not isinstance(n,int) or not 6<=n<=200 or not isinstance(corrupted,int) or not 0<=corrupted<n:
        raise ValueError('Use 6–200 rows and fewer corrupted points than rows')
    rng=np.random.default_rng(seed)
    pixels=rng.uniform(20,980,n)
    target=2+.08*pixels+rng.normal(0,.4,n)
    flag=np.zeros(n,dtype=bool)
    indices=rng.choice(n,corrupted,replace=False);flag[indices]=True
    observed=target.copy();observed[indices]+=rng.uniform(15,35,corrupted)
    frame=pd.DataFrame({'pixels':pixels,'mm':observed},index=[f's{seed}_{i}' for i in range(n)])
    return frame,pd.DataFrame({'clean_mm':target,'injected_offset':flag},index=frame.index)


@dataclass
class Calibration:
    robust: RANSACRegressor
    ordinary: LinearRegression
    train: pd.DataFrame

    def predict(self,pixels):
        x=np.asarray(pixels,dtype=float)
        if x.ndim!=1 or not 1<=len(x)<=1000 or not np.isfinite(x).all() or ((x<0)|(x>1000)).any():
            raise ValueError('Use 1–1000 finite pixel readings between 0 and 1000')
        return pd.DataFrame({'pixels':x,'ransac_mm':self.robust.predict(x[:,None]),'ols_mm':self.ordinary.predict(x[:,None])})

    def audit(self):
        predictions=self.predict(self.train.pixels.to_numpy())
        return self.train.assign(ransac_mm=predictions.ransac_mm.to_numpy(),ols_mm=predictions.ols_mm.to_numpy(),
            consensus_inlier=self.robust.inlier_mask_,
            final_absolute_residual=np.abs(predictions.ransac_mm.to_numpy()-self.train.mm.to_numpy()))


def fit(frame):
    x,y=validate(frame)
    robust=RANSACRegressor(estimator=LinearRegression(),min_samples=2,residual_threshold=1.5,
        max_trials=100,stop_probability=.99,random_state=17).fit(x,y)
    ordinary=LinearRegression().fit(x,y)
    return Calibration(robust,ordinary,frame.copy())


def evaluate(calibration,test):
    x,y=validate(test)
    predictions=calibration.predict(x[:,0]);predictions.index=test.index
    audit=test.join(predictions.drop(columns='pixels'))
    report={'train_rows':len(calibration.train),'test_rows':len(test),
        'consensus_inliers':int(calibration.robust.inlier_mask_.sum()),
        'ransac_test_mae':float(np.mean(np.abs(audit.mm-audit.ransac_mm))),
        'ols_test_mae':float(np.mean(np.abs(audit.mm-audit.ols_mm))),
        'ransac_slope':float(calibration.robust.estimator_.coef_[0]),
        'ransac_intercept':float(calibration.robust.estimator_.intercept_),
        'ols_slope':float(calibration.ordinary.coef_[0]),
        'ols_intercept':float(calibration.ordinary.intercept_)}
    return report,audit
