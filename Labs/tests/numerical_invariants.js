/* Independent invariants that complement the original Python-reference checks. */
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const dir = name => path.join(__dirname, '..', '03_regression', name);
const near = (a,b,tol=1e-8) => assert.ok(Number.isFinite(a) && Math.abs(a-b) <= tol*Math.max(1,Math.abs(b)), `${a} not close to ${b}`);
let assertions=0;
{
  const {fit,rmse,dataset,truth}=require(path.join(dir('polynomial'),'model.js'));
  const ref=JSON.parse(fs.readFileSync(path.join(dir('polynomial'),'reference.json')));
  const [train,test]=dataset(ref,30,22,42);
  assert.equal(train.length,21); assert.equal(test.length,9); assertions+=2;
  let clean=Array.from({length:20},(_,i)=>({x:-5+i*2,y:truth(-5+i*2)}));
  near(rmse(clean,fit(clean,2,0).predict),0,1e-7);assertions++;
  assert.ok(rmse(clean,fit(clean,1,0).predict)>1);assertions++;
  for(const a of [0,.001,1,100]){
    const constant=Array.from({length:20},(_,i)=>({x:-5+2*i,y:7}));
    near(rmse(constant,fit(constant,2,a).predict),0,1e-7);assertions++;
  }
}
{
  const model=require(path.join(dir('gradient'),'model.js'));
  const ref=JSON.parse(fs.readFileSync(path.join(dir('gradient'),'reference.json')));
  const raw=model(ref.train,false), scaled=model(ref.train,true);
  near(raw.cost(...raw.exact),scaled.cost(...scaled.exact),1e-8);assertions++;
  const [rSlope,rIntercept]=scaled.raw(...scaled.exact);
  near(rSlope,raw.exact[0]);near(rIntercept,raw.exact[1]); assertions+=2;
  for(const m of [raw,scaled]){
    const w=0.1,b=1.3,delta=0.01;
    const g=m.gradient(w,b);
    near(g[0],(m.cost(w+delta,b)-m.cost(w-delta,b))/(2*delta),2e-6);
    near(g[1],(m.cost(w,b+delta)-m.cost(w,b-delta))/(2*delta),2e-6);
    assertions+=2;
  }
  let w=0,b=0,cost=scaled.cost(w,b);
  for(let i=0;i<20;i++){
    [w,b]=scaled.step(w,b,.1);
    const next=scaled.cost(w,b);assert.ok(next<=cost+1e-8);cost=next;assertions++;
  }
}
{
  const {geometry}=require(path.join(dir('regularisation'),'model.js'));
  const ref=JSON.parse(fs.readFileSync(path.join(dir('regularisation'),'reference.json')));
  for(const r of [-.9,-.4,0,.4,.9]){
    for(const [u,v] of [[0,0],[1,2],[-2,1.3]]){
      for(const method of ['Ridge','Lasso']){
        const [x,y]=geometry(u,v,r,0,method);near(x,u);near(y,v);assertions+=2;
      }
    }
  }
  const shrink=(x,l)=>Math.sign(x)*Math.max(0,Math.abs(x)-l);
  for(const l of [0,.05,.5,2,5]){
    const [x,y]=geometry(1.5,-.4,0,l,'Lasso');near(x,shrink(1.5,l));near(y,shrink(-.4,l));assertions+=2;
    const [rx,ry]=geometry(1.5,-.4,0,l,'Ridge');near(rx,1.5/(1+2*l));near(ry,-.4/(1+2*l));assertions+=2;
  }
  for(const method of ['Ridge','Lasso']){
    const grid=ref.alphas[method], p=ref.paths[method];
    assert.equal(grid[0],0);assert.equal(p.length,grid.length);assert.ok(grid.slice(1).every((a,i)=>a>grid[i]));assertions+=3;
    for(const a of (method==='Ridge'?[.01,1,10,100]:[1000,10000,20000,40000])){assert.ok(grid.includes(a));assertions++}
    for(let i=1;i<p.length;i++){assert.ok(p[i].train>=p[i-1].train-1e-6);assertions++}
  }
  for(const [a,n] of [[1000,6],[10000,5],[20000,3],[40000,1]]){const row=ref.paths.Lasso[ref.alphas.Lasso.indexOf(a)];assert.deepEqual(ref.names.filter((_,j)=>Math.abs(row.w[j])>1e-8),ref.names.slice(0,n));assertions++}
  assert.ok(Math.abs(ref.correlation-.99999940203851)<1e-12);assertions++;

}
console.log(`PASS: ${assertions} numerical assertions (repeated parameter cases included)`);
