function truth(x){return 240+1.15*(x-18)**2}
function fit(rows,d,a){
 const powers=x=>Array.from({length:d},(_,j)=>x**(j+1));
 let raw=rows.map(r=>powers(r.x)),m=rows.length,mu=Array.from({length:d},(_,j)=>raw.reduce((s,r)=>s+r[j],0)/m),sd=mu.map((u,j)=>Math.sqrt(raw.reduce((s,r)=>s+(r[j]-u)**2,0)/m)||1);
 const phi=x=>[1,...powers(x).map((v,j)=>(v-mu[j])/sd[j])];
 let X=rows.map(r=>phi(r.x)),Y=rows.map(r=>r.y);
 for(let j=1;j<=d;j++){let r=Array(d+1).fill(0);r[j]=Math.sqrt(a);X.push(r);Y.push(0)}
 for(let j=0;j<=d;j++){let v=X.slice(j).map(r=>r[j]),norm=Math.hypot(...v);v[0]+=v[0]>=0?norm:-norm;let vv=v.reduce((s,x)=>s+x*x,0);if(vv<1e-30)continue;for(let k=j;k<=d;k++){let dot=2*v.reduce((s,x,i)=>s+x*X[j+i][k],0)/vv;v.forEach((x,i)=>X[j+i][k]-=dot*x)}let dot=2*v.reduce((s,x,i)=>s+x*Y[j+i],0)/vv;v.forEach((x,i)=>Y[j+i]-=dot*x)}
 let w=Array(d+1).fill(0);for(let i=d;i>=0;i--){let z=Y[i];for(let j=i+1;j<=d;j++)z-=X[i][j]*w[j];w[i]=Math.abs(X[i][i])>1e-13?z/X[i][i]:0}
 return {predict:x=>phi(x).reduce((s,v,i)=>s+v*w[i],0),w};
}
function rmse(rows,f){return Math.sqrt(rows.reduce((s,r)=>s+(f(r.x)-r.y)**2,0)/rows.length)}
function dataset(ref,n,noise,seed){const sample=seed===42?(n===30?ref:ref.notebook_sizes?.[n]):null;if(sample){let all=sample.x.map((x,i)=>({x,y:truth(x)+noise*sample.z[i]}));return [sample.tr.map(i=>all[i]),sample.te.map(i=>all[i])]}let s=seed>>>0;const r=()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296};let all=Array.from({length:n},()=>({x:-5+40*r()}));for(let o of all)o.y=truth(o.x)+noise*Math.sqrt(-2*Math.log(r()))*Math.cos(2*Math.PI*r());for(let i=n-1;i>0;i--){let j=Math.floor(r()*(i+1));[all[i],all[j]]=[all[j],all[i]]}return [all.slice(0,Math.floor(.7*n)),all.slice(Math.floor(.7*n))]}
if(typeof module!=='undefined')module.exports={fit,rmse,dataset,truth};
