// Offline draft fc.weight projection. FP32 activations; no target logits.
const fs = require('node:fs'), assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const {createHash}=require('node:crypto');
const [model,capture]=process.argv.slice(2);
assert(model&&capture,'expected verified checkpoint and raw five-tap capture');
const check=JSON.parse(execFileSync(process.execPath,['aios-inference-lab/dflash2-check.cjs','--weights',model],{encoding:'utf8'}));
const rows=2048, cols=10240;
assert.deepEqual(check.projection,[rows,cols]);
const data=fs.readFileSync(capture),n=data.length/(4*cols);
assert(Number.isInteger(n)&&n>0&&n<=16);
const x=new Float32Array(data.buffer,data.byteOffset,data.length/4);
assert(x.every(Number.isFinite));
const file=fs.openSync(model,'r');
const header=Buffer.alloc(8784);
assert.equal(fs.readSync(file,header,0,header.length,0),header.length);
const t=JSON.parse(header.subarray(8).toString())['fc.weight'];
const packed=Buffer.alloc(rows*cols*2);
assert.equal(fs.readSync(file,packed,0,packed.length,8784+t.data_offsets[0]),packed.length);
fs.closeSync(file);
assert.equal(require('node:os').endianness(),'LE');
const w=new Uint16Array(packed.buffer,packed.byteOffset,rows*cols);
const table=new Float32Array(65536),words=new Uint32Array(table.buffer);
for(let i=0;i<65536;i++)words[i]=i<<16;
const output=new Float32Array(n*rows),acc=new Float32Array(n);
// Each BF16 weight decoded once across the block. F32 inputs and BF16
// coefficients multiply exactly in JS double, round the sum per input.
for(let r=0;r<rows;r++){
 acc.fill(0);
 for(let c=0;c<cols;c++){
  const weight=table[w[r*cols+c]];
  for(let p=0;p<n;p++)acc[p]+=x[p*cols+c]*weight;
 }
 for(let p=0;p<n;p++)output[p*rows+r]=acc[p];
}
assert(output.every(Number.isFinite));
let err=0,power=0,maxAbs=0;
const f=Buffer.alloc(4);
const unpack=Array.from({length:65536},(_,i)=>{f.writeUInt16LE(i,2);return f.readFloatLE(0);});
// Separate scalar traversal, reference accumulation in double precision.
for(let p=0;p<n;p++)for(let r=0;r<rows;r++){
 let y=0;
 for(let c=0;c<cols;c++)y+=x[p*cols+c]*unpack[packed.readUInt16LE((r*cols+c)*2)];
 const d=output[p*rows+r]-y;
 maxAbs=Math.max(maxAbs,Math.abs(d));err+=d*d;power+=y*y;
}
const digest=v=>createHash('sha256').update(v).digest('hex');
const relativeL2=Math.sqrt(err/power);
console.log(JSON.stringify({checkpoint:check.sha256,input:digest(data),positions:n,inputWidth:cols,
  projectedValues:n*rows,output:digest(Buffer.from(output.buffer)),relativeL2,maxAbs},null,2));
assert(power>0&&relativeL2<1e-4);
