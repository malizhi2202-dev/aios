// Replay shape decisions. Count logical passes, not DRAM reads.
const fs=require('fs'),assert=require('assert/strict');
const root=process.argv[2]||'output/cpu-pipe';
function width(n,down,dynamic){
 if(n<=8)return n;
 if(!dynamic)return n<=32?8:0;
 if(down){
  if(n>32&&n!==64)return 0;
  if([9,10,17,18,32].includes(n))return 6;
 }else if(n>=22&&(n%6===0||n>32))return 6;
 return 8;
}
function passes(n,w){
 if(!w)return 1;
 let left=n,i=0;
 while(left>0){left-=w===6&&[7,8].includes(left)?left:Math.min(w,left);i++;}
 return i;
}
module.exports=width;
if(require.main===module){
const src=fs.readFileSync(root+'/fresh/flow.log','utf8');
const groups=new Map();
for(const b of src.split(/^END\r?$/m).filter(b=>b.includes('CASE\tset '))){
 const c=+b.match(/CASE\tset (\d+)/)[1];
 const steps=b.split('\n').filter(x=>x.startsWith('STEP')).map(x=>JSON.parse(x.slice(5))[1]);
 if(groups.has(c)){assert.deepEqual(steps,groups.get(c));continue}
 groups.set(c,steps);
 const sum=f=>steps.reduce((s,x)=>s+f(x),0);
 const changed=(x,d)=>width(x,d,true)!==width(x,d,false);
 const q4=d=>sum(x=>72*passes(x,width(x,false,d))+18*passes(x,width(x,true,d)));
 console.log(c,'steps',steps.length,'positions',sum(x=>x),'Gate+Up',sum(x=>+changed(x,false)),'Down',sum(x=>+changed(x,true)),'any',sum(x=>+(changed(x,true)||changed(x,false))),'Q4 passes',q4(false),q4(true),'post-SwiGLU GiB',(sum(x=>x)*36*9728*4/2**30).toFixed(3));
}
}
