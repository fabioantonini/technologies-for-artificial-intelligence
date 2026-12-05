import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
def sample(n):
 rng=np.random.default_rng(42)
 x=rng.uniform(-5,35,n); z=rng.normal(0,1,n)
 tr,te=train_test_split(np.arange(n),test_size=.3,random_state=42)
 return dict(x=x.tolist(),z=z.tolist(),tr=tr.tolist(),te=te.tolist())
original=sample(30)
x,z,tr,te=(np.array(original[k]) for k in ('x','z','tr','te'))
y=240+1.15*(x-18)**2+22*z
cases=[]
for d in range(1,13):
 for a in [0,.01,1,100]:
  model=make_pipeline(PolynomialFeatures(d,include_bias=False),StandardScaler(),Ridge(alpha=a) if a else LinearRegression()).fit(x[tr,None],y[tr]); p=model.predict(x[:,None]);cases.append(dict(d=d,a=a,train=float(np.sqrt(np.mean((p[tr]-y[tr])**2))),test=float(np.sqrt(np.mean((p[te]-y[te])**2)))))
Path(__file__).with_name('reference.json').write_text(json.dumps(dict(**original,cases=cases,notebook_sizes={str(n):sample(n) for n in range(40,301,10)})))
