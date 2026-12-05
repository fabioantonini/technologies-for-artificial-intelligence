"""Generate the housing experiment fixture using the actual course generator.
Run in tai_course (NumPy 1.26.4 / scikit-learn 1.3.1).
TAI_COURSE_ROOT may point at a separate course checkout.
"""
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, Lasso, LinearRegression

ROOT = Path(os.environ.get('TAI_COURSE_ROOT', Path(__file__).resolve().parents[3]))
SOURCE = ROOT / 'Lessons/03_regression/Notebooks/housing_data.py'
sys.path.insert(0, str(SOURCE.parent))
from housing_data import load_housing, load_with_collinearity

# Work and display in euros, as in the notebook.
features = ['area_sqm', 'bedrooms', 'bathrooms', 'age_years', 'distance_km', 'garage']
frame = load_housing()
X = frame[features].to_numpy(dtype=float)
y = frame.price.to_numpy(dtype=float)
# Round log grid values to avoid losing exact decimal presets to floating point.
alpha = {
    'Ridge': sorted(set([0., .01, 1., 10., 100.] + [float(f'{v:.12g}') for v in np.logspace(-3, 5, 81)])),
    'Lasso': sorted(set([0., 1000., 10000., 20000., 40000.] + [float(f'{v:.12g}') for v in np.logspace(0, 5, 81)])),
}

def fits(X, seed, method, raw=False):
    a, b = train_test_split(np.arange(len(y)), test_size=.25, random_state=seed)
    scaler = StandardScaler().fit(X[a])
    tr, te = scaler.transform(X[a]), scaler.transform(X[b])
    rows = []
    for strength in alpha[method]:
        model = (LinearRegression() if strength == 0 else
                 Ridge(alpha=strength) if method == 'Ridge' else
                 Lasso(alpha=strength, max_iter=100000, tol=1e-10))
        model.fit(tr, y[a])
        w = model.coef_
        row = dict(w=w.tolist(), train=float(np.sqrt(np.mean((model.predict(tr)-y[a])**2))),
                   test=float(np.sqrt(np.mean((model.predict(te)-y[b])**2))))
        if raw:
            row['w'] = row['w'][:2]
            row['raw'] = (w/scaler.scale_)[:2].tolist()
        rows.append(row)
    return rows

col_frame = load_with_collinearity()
Xc = col_frame[['area_sqm','area_sqft',*features[1:]]].to_numpy(dtype=float)
assert np.array_equal(col_frame.price.to_numpy(), y)
source_bytes = SOURCE.read_bytes()
ref = dict(alphas=alpha, names=features, paths={m:fits(X,42,m) for m in alpha},
           col=[fits(Xc,seed,'Ridge',True) for seed in range(4)],
           col_notebook=fits(Xc,42,'Ridge',True)[0],
           correlation=float(np.corrcoef(Xc[:,0],Xc[:,1])[0,1]),
           provenance=dict(source='Lessons/03_regression/Notebooks/housing_data.py',
                           git_blob=hashlib.sha1(b'blob '+str(len(source_bytes)).encode()+b'\0'+source_bytes).hexdigest(),
                           numpy=np.__version__, sklearn=sklearn.__version__, target_units='EUR', display_units='EUR', m=450))
Path(__file__).with_name('reference.json').write_text(json.dumps(ref,separators=(',',':'),allow_nan=False),encoding='utf-8')
