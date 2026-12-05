function geometry(u,v,r,l,method){
 const a=u+r*v,b=v+r*u;
 if(method==='Ridge'){let t=1+2*l;return [(t*a-r*b)/(t*t-r*r),(t*b-r*a)/(t*t-r*r)]}
 // Enumerate all active sets; the strictly convex objective has one minimiser.
 const cand=[[0,0],[Math.sign(a)*Math.max(0,Math.abs(a)-l),0],[0,Math.sign(b)*Math.max(0,Math.abs(b)-l)]];
 for(const s of [-1,1])for(const t of [-1,1]){const x=(a-l*s-r*(b-l*t))/(1-r*r),y=(b-l*t-r*(a-l*s))/(1-r*r);if(x*s>=0&&y*t>=0)cand.push([x,y])}
 const f=([x,y])=>.5*((x-u)**2+(y-v)**2+2*r*(x-u)*(y-v))+l*(Math.abs(x)+Math.abs(y));return cand.reduce((a,b)=>f(a)<=f(b)?a:b);
}
if(typeof module!=='undefined')module.exports={geometry};
