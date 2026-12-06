import hashlib
import json
from pathlib import Path
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
# Run in the pinned course container. The source generator is authoritative.
import os, sys
ROOT = Path(os.environ.get('TAI_COURSE_ROOT', Path(__file__).resolve().parents[3]))
sys.path.insert(0,str(ROOT/'Lessons/03_regression/Notebooks'))
from housing_data import load_housing
frame=load_housing(); x=frame.area_sqm.to_numpy(dtype=float); y=frame.price.to_numpy(dtype=float)
a,t,b,u=train_test_split(x,y,test_size=.25,random_state=42)
refs=[]
for scaled in [False,True]:
 z=(a-a.mean())/a.std() if scaled else a
 model=LinearRegression().fit(z[:,None],b)
 for alpha in ([.1,1,1.8] if scaled else [1e-5,8e-5,2e-4]):
  w=c=0.; states=[]
  for i in range(1,4001):
   e=w*z+c-b; w-=alpha*np.mean(e*z); c-=alpha*np.mean(e)
   if i in [1,10,50,4000]: states.append([i,w,c,float(np.mean((w*z+c-b)**2)/2)])
   if not np.isfinite(w+c) or abs(w)+abs(c)>1e100:break
  refs.append(dict(scaled=scaled,alpha=alpha,states=states,exact=[float(model.coef_[0]),float(model.intercept_)]))
source = 'Lessons/03_regression/Notebooks/housing_data.py'
source_bytes = (ROOT / source).read_bytes()
git_blob = hashlib.sha1(b'blob ' + str(len(source_bytes)).encode() + b'\0' + source_bytes).hexdigest()
provenance = dict(source=source, git_blob=git_blob, numpy=np.__version__, sklearn=sklearn.__version__)
reference = dict(train=list(zip(a.tolist(), b.tolist())), test=list(zip(t.tolist(), u.tolist())),
                 checks=refs, provenance=provenance)
Path(__file__).with_name('reference.json').write_text(json.dumps(reference, allow_nan=False), encoding='utf-8')
