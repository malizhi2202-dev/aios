const fs=require('node:fs'),assert=require('node:assert/strict');
const dir=process.argv[2]||'output/cpu-route';
const read=p=>fs.readFileSync(dir+'/'+p,'utf8').trim();
assert(read('calibration.err').includes('layer=35 cumulative_exact=4889305088'));
const by=new Map();
for(const line of read('calibration.tsv').split(/\r?\n/)){
 const [id,n,v,k,ns]=line.split(' ').map(Number);
 assert(ns>0&&id>=0&&id<252);
 const key=id*65+n;
 if(!by.has(key))by.set(key,{});
 const a=by.get(key)[v]??=[];assert.equal(a.length+1,k);a.push(ns);
}
assert.equal(by.size,252*10+36*8);
const buf=Buffer.alloc(252*65),matrix=['Q','K','V','O','Gate','Up','Down'];
const grid=[10,12,16,20,24,32,40,48,56,64];
const median=a=>{const b=[...a].sort((x,y)=>x-y);return (b[b.length/2-1]+b[b.length/2])/2};
const stats=matrix.map(()=>({}));
for(let id=0;id<252;id++)for(let n=1;n<=64;n++){
 if(n<=8&&id%7!==4)continue;
 // Never cross the 32/33 boundary in the original dispatch.
 const bucket=n<=8?n:grid.filter(x=>(x<=32)===(n<=32)).reduce((p,x)=>Math.abs(x-n)<Math.abs(p-n)?x:p);
 const row=by.get(id*65+bucket);assert(row&&row[0].length===(n<=8?6:4));
 let best=0,score=1;
 for(const [k,v] of Object.entries(row)){
   assert.equal(v.length,row[0].length);
   if(k==='0')continue;
   const ratios=v.map((t,i)=>t/row[0][i]);
   const ratio=median(ratios);
   if(ratio<0.95&&ratio<score&&ratios.filter(t=>t<1).length>=v.length-1){
      best=+k;score=ratio;
   }
 }
 buf[id*65+n]=best;
 const hist=stats[id%7];hist[best]=(hist[best]||0)+1;
}
const file=dir+'/route.dat';
if(fs.existsSync(file))assert.deepEqual(buf,fs.readFileSync(file));
else fs.writeFileSync(file,buf,{flag:'wx'});
for(const [i,k] of matrix.entries())console.log(k,stats[i]);
console.log('nondefault',buf.filter(x=>x!==0).length,'layers',new Set([...buf.keys()].filter(i=>buf[i]).map(i=>Math.floor(i/455))).size);
