#!/usr/bin/env python3
"""Independent checks against the course generator and committed notebook outputs.

Run from the course checkout in tai_course (NumPy 1.26.4 / sklearn 1.3.1).
A standalone ZIP has no course checkout: set TAI_COURSE_ROOT to the real checkout.
Use --require-notebooks in CI. The tests never generate or rewrite fixtures.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

LAB = Path(__file__).resolve().parents[1]
COURSE = Path(os.environ.get('TAI_COURSE_ROOT', LAB.parent))
NB = COURSE / 'Lessons/03_regression/Notebooks'
source = NB / 'housing_data.py'
if not source.is_file():
    sys.exit('Course generator not found. Run in the course clone or set TAI_COURSE_ROOT.')
sys.path.insert(0, str(NB))
from housing_data import load_housing, load_with_collinearity

parser = argparse.ArgumentParser()
parser.add_argument('--require-notebooks', action='store_true')
args = parser.parse_args()


def reference(name):
    return json.loads((LAB/'03_regression'/name/'reference.json').read_text(encoding='utf-8'))


def near(actual, expected, *, atol=1e-7, rtol=1e-8):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)


def rmse(a, b):
    return np.sqrt(np.mean((a-b)**2))


def split(X, y, seed):
    a,b = train_test_split(np.arange(len(y)), test_size=.25, random_state=seed)
    scaler = StandardScaler().fit(X[a])
    return scaler.transform(X[a]), scaler.transform(X[b]), y[a], y[b], scaler, X[a], X[b]

frame = load_housing()
feature_names = [c for c in frame.columns if c != 'price']
X = frame[feature_names].to_numpy(float)
y = frame.price.to_numpy(float)
gradient = reference('gradient')
a,b = train_test_split(np.arange(len(y)), test_size=.25, random_state=42)
near(gradient['train'], np.column_stack([X[a,0],y[a]]), atol=0,rtol=0)
near(gradient['test'], np.column_stack([X[b,0],y[b]]), atol=0,rtol=0)
print('PASS: gradient fixture, 450 + 150 rows exactly match housing_data.py')
# Direct replay of notebook 01, using residuals rather than the JS sufficient statistics.
w = intercept = 0.
for _ in range(4000):
    e = w*X[a,0]+intercept-y[a]
    w -= 8e-5 * np.mean(e*X[a,0]); intercept -= 8e-5 * e.mean()
near([w,intercept],[2368.6125,-1350.9083],atol=.0001,rtol=0)
near(np.mean((w*X[a,0]+intercept-y[a])**2)/2,768409572,atol=.5,rtol=0)
print('PASS: notebook 01, 4,000 updates and cost')
# Notebook 02 and 03 committed output checkpoints. The original fixture is not
# re-fitted here at the ill-conditioned unpenalised degree-12 case: the Node
# QR test compares all 96 RMSEs, including this row, against the saved reference.
poly = reference('polynomial')
for n in range(30,301,10):
    sample = poly if n==30 else poly['notebook_sizes'][str(n)]
    rng = np.random.default_rng(42)
    near(sample['x'],rng.uniform(-5,35,n),atol=0,rtol=0)
    near(sample['z'],rng.normal(0,1,n),atol=0,rtol=0)
    tr,te = train_test_split(np.arange(n),test_size=.3,random_state=42)
    np.testing.assert_array_equal(sample['tr'],tr); np.testing.assert_array_equal(sample['te'],te)
for d,a,train,test in [(1,0,113.3,212.1),(2,0,17.6,17.4),(3,0,17.5,16.9),(6,0,17.0,23.3),(9,0,16.2,590.1),(12,0,13.6,24655.7),(12,.01,18.0,22.8),(12,1,44.5,105.2),(12,100,96.0,227.6)]:
    row = next(c for c in poly['cases'] if c['d']==d and c['a']==a)
    near([row['train'],row['test']],[train,test],atol=.0501,rtol=0)
print('PASS: notebook 02 seed-42 samples and nine notebook 02/03 rounded RMSE pairs')
reg=reference('regularisation')
sb=source.read_bytes(); blob=hashlib.sha1(b'blob '+str(len(sb)).encode()+b'\0'+sb).hexdigest()
assert reg['provenance']['git_blob']==blob, 'Course generator changed; review and regenerate fixtures.'
assert reg['provenance']['target_units']=='EUR'
assert reg['names']==feature_names
tr,te,yt,yv,scaler,_,_=split(X,y,42)
m=len(yt); yc=yt-yt.mean();
max_kkt=0.; max_ridge=0.
for method in ('Ridge','Lasso'):
    rows=reg['paths'][method]; grid=reg['alphas'][method]
    assert len(rows)==len(grid) and grid[0]==0
    assert np.all(np.diff(grid)>0)
    for i,(a,row) in enumerate(zip(grid,rows)):
        w=np.array(row['w']); intercept=yt.mean()-tr.mean(axis=0)@w
        e=tr@w+intercept-yt
        near([row['train'],row['test']],[rmse(tr@w+intercept,yt),rmse(te@w+intercept,yv)])
        grad=tr.T@e/m
        if method=='Ridge' or a==0:
            lam=a/(2*m) if method=='Ridge' else 0.
            # Centre explicitly. This independent route uses the closed form, not Ridge.fit.
            xc=tr-tr.mean(axis=0)
            exact=np.linalg.solve(xc.T@xc+2*m*lam*np.eye(tr.shape[1]),xc.T@yc)
            max_ridge=max(max_ridge,float(np.max(np.abs(w-exact))))
            near(w,exact,atol=1e-5)
            near(grad+2*lam*w,0,atol=1e-5)
        else:
            active=np.abs(w)>1e-8
            err=np.where(active,np.abs(grad+a*np.sign(w)),np.maximum(0,np.abs(grad)-a))
            max_kkt=max(max_kkt,float(np.max(err)))
            near(err,0,atol=5e-5)
        if i:
            assert row['train']>=rows[i-1]['train']-1e-5
            if method=='Ridge':
                assert np.linalg.norm(w)<=np.linalg.norm(rows[i-1]['w'])+1e-6
    near(rows[0]['w'],reg['paths']['Ridge'][0]['w'])
print(f'PASS: all housing path fits: Ridge closed form max abs coefficient error {max_ridge:.3e} EUR; Lasso KKT max residual {max_kkt:.3e}')
for a,expected in [(1000,feature_names),(10000,feature_names[:5]),(20000,feature_names[:3]),(40000,feature_names[:1])]:
    row=reg['paths']['Lasso'][reg['alphas']['Lasso'].index(a)]
    assert [f for f,w in zip(feature_names,row['w']) if abs(w)>1e-8]==expected
print('PASS: notebook 03 exact Lasso feature sets, all four alpha values in EUR')
col=load_with_collinearity(); Xc=col[[c for c in col.columns if c!='price']].to_numpy(float)
near(reg['correlation'],np.corrcoef(Xc[:,0],Xc[:,1])[0,1],atol=1e-12,rtol=0)
for seed in range(4):
    tr,te,yt,yv,scaler,Xraw,_=split(Xc,y,seed)
    xc=tr-tr.mean(axis=0); yc=yt-yt.mean()
    for a,row in zip(reg['alphas']['Ridge'],reg['col'][seed]):
        # Avoid ill-conditioned normal equations at alpha=0: QR/SVD least squares.
        w=np.linalg.lstsq(xc,yc,rcond=None)[0] if a==0 else np.linalg.solve(xc.T@xc+a*np.eye(xc.shape[1]),xc.T@yc)
        b0=yt.mean()-tr.mean(axis=0)@w
        near(row['w'],w[:2],atol=.02,rtol=1e-7)
        near(row['raw'],(w/scaler.scale_)[:2],atol=.002,rtol=1e-7)
        near([row['train'],row['test']],[rmse(tr@w+b0,yt),rmse(te@w+b0,yv)],atol=.002)
    # Notebook OLS fits in raw units. This is a separate fit, not the scaled one.
    raw=np.linalg.lstsq(Xraw-Xraw.mean(axis=0),yc,rcond=None)[0]
    near(reg['col'][seed][0]['raw'],raw[:2],atol=.002)
    expected_ols=[(9261,-640),(14535,-1127),(45307,-3989),(39061,-3402)][seed]
    expected_ridge=[(39279,39270),(40573,40554),(37958,37883),(40697,40634)][seed]
    near(reg['col'][seed][0]['raw'],expected_ols,atol=.501,rtol=0)
    near(reg['col'][seed][reg['alphas']['Ridge'].index(10)]['w'],expected_ridge,atol=.501,rtol=0)
near(reg['col_notebook']['raw'],[24891,-2087],atol=.501,rtol=0)
near(reg['col_notebook']['raw'][0]+10.7639*reg['col_notebook']['raw'][1],2424,atol=.501,rtol=0)
print('PASS: four multicollinearity paths, independent raw OLS and Ridge(alpha=10) notebook values, seed 42 combined effect')
# When the actual notebook files are present, verify their current committed text
# outputs still contain the checkpoints (not merely the hard-coded expectations).
notebooks = {
    '01_linear_regression_from_scratch.ipynb':['2,368','1,350','768,409,572'],
    '02_polynomial_and_overfitting.ipynb':['113.3','212.1','17.4','590.1','24655.7'],
    '03_ridge_and_lasso.ipynb':['3.647000e+02','3.097038e+09','24,891','-2,087','9,261','45,307','39,279','40,697','6 kept','5 kept','3 kept','1 kept'],
}
for name, tokens in notebooks.items():
    p=NB/name
    if not p.exists():
        if args.require_notebooks: raise FileNotFoundError(p)
        print(f'SKIP committed-output text audit: {name} not mounted'); continue
    nb=json.loads(p.read_text(encoding='utf-8'))
    outs=[]
    for cell in nb['cells']:
        for o in cell.get('outputs',[]):
            txt=o.get('text',o.get('data',{}).get('text/plain',''))
            outs.append(''.join(txt))
    text='\n'.join(outs)
    for token in tokens:
        assert token in text, f'{name}: committed output changed or missing {token}'
    print(f'PASS committed-output text audit: {name}')
print(f'Environment: NumPy {np.__version__}; scikit-learn {sklearn.__version__}; course generator blob {blob}')
print('PASS course-equivalence checks (see explicit skips above, if any)')
