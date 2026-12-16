const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const dir=path.resolve('output',process.argv[2]||'ffn-route');
const n=9728,hot=n/2;
const readRows=file=>fs.readFileSync(file,'utf8').split(/\r?\n/).filter(x=>x.startsWith('ROW\t')).map(x=>{const r=x.split('\t');return [r[3],r[4],r[6],JSON.parse(r[12])]});
const baseline=readRows('output/ffn-study/base.log');
assert.equal(baseline.length,33);
assert.deepEqual(readRows(dir+'/cal.txt'),baseline);
const raw=fs.readFileSync(dir+'/cal.bin'),cluster=fs.readFileSync('output/ffn-cluster/cluster.bin');
const order=Array.from({length:n},(_,i)=>cluster.readUInt16LE(4*n+2*i));
const up=new Float64Array(n),gate=new Float64Array(n);
let seen=0,forwards=0;
for(let p=0;p<raw.length;){
 const batch=raw.readUInt32LE(p);p+=4;assert(batch>=1&&batch<=64);forwards++;
 if(batch>8){p+=batch*4*(2560+2*n);continue}
 for(let t=0;t<batch;t++){
  const v=new Float32Array(raw.buffer,raw.byteOffset+p,2560+2*n);p+=v.byteLength;
  for(let i=0;i<n;i++){
   const g=v[2560+i];gate[i]+=Math.log(1e-20+Math.abs(g/(1+Math.exp(-g))));
   up[i]+=Math.abs(v[2560+n+i]);
  }
  seen++;
 }
}
const priority=i=>gate[i]/seen+Math.log(up[i]/seen);
const sorted=order.slice(0,hot).concat(order.slice(hot).sort((i,j)=>priority(j)-priority(i)||i-j));
assert.equal(new Set(sorted).size,n);
const buf=Buffer.alloc(6*n);
sorted.forEach((i,j)=>{buf.writeUInt16LE(i,2*j);buf.writeFloatLE(up[i]/seen,2*n+4*j)});
fs.writeFileSync(dir+'/plan.bin',buf,{flag:'wx'});
console.log({forwards,seen});
