const {fit,rmse,dataset}=require('./model.js'),ref=require('./reference.json');let [tr,te]=dataset(ref,30,22,42),max=0;for(let c of ref.cases){let f=fit(tr,c.d,c.a).predict;for(let [rows,key] of [[tr,'train'],[te,'test']]){let actual=rmse(rows,f),err=Math.abs(actual-c[key])/Math.max(1,c[key]);max=Math.max(max,err);if(err>1e-5)throw Error(JSON.stringify({c,key,actual,err}))}}console.log('PASS: 96 RMSE comparisons; maximum relative discrepancy '+max.toExponential(3));

const assert=require('node:assert/strict');const maxCoeff=a=>Math.max(...fit(tr,12,a).w.slice(1).map(Math.abs));assert.ok(Math.abs(maxCoeff(.01)-364.7)<.05);assert.ok(Math.abs(maxCoeff(0)-3097038010)/3097038010<1e-4);console.log('PASS: notebook headline, unpenalised intercept excluded');

for(const n of [30,40,120,300]){const [a,b]=dataset(ref,n,22,42);assert.equal(a.length,Math.floor(.7*n));assert.equal(b.length,n-Math.floor(.7*n));}
const [a120,b120]=dataset(ref,120,22,42);assert.ok(Math.abs(rmse(b120,fit(a120,2,0).predict)-21.3)<.051);assert.ok(Math.abs(rmse(b120,fit(a120,12,0).predict)-22.1)<.051);console.log('PASS: notebook n=120 experiment and split sizes');
