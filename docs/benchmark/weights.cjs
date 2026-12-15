// Inspect this benchmark's pinned GGUF v3 without loading model weights into RAM.
const fs=require('node:fs'),assert=require('node:assert/strict')
const file=process.argv[2]||__dirname+'/../../models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
const fd=fs.openSync(file,'r'),bytes=Buffer.alloc(16*1024*1024)
const size=fs.readSync(fd,bytes,0,bytes.length,0)
fs.closeSync(fd)
let pos=0
function take(n){assert(Number.isSafeInteger(n)&&n>=0&&pos+n<=size,'Invalid or oversized GGUF header');pos+=n;return pos-n}
const u32=()=>bytes.readUInt32LE(take(4)),u64=()=>Number(bytes.readBigUInt64LE(take(8)))
const str=()=>{const n=u64();return bytes.toString('utf8',take(n),pos)}
function skip(kind){
 if(kind===8)return take(u64())
 if(kind===9){
  const type=u32(),n=u64()
  assert(type!==9&&n<=size)
  for(let i=0;i<n;i++)skip(type)
  return
 }
 take([1,1,2,2,4,4,4,1,0,0,8,8,8][kind])
}
assert.equal(bytes.toString('ascii',take(4),pos),'GGUF')
assert.equal(u32(),3)
const n=u64(),meta=u64(),counts={}
for(let i=0;i<meta;i++){str();skip(u32())}
for(let i=0;i<n;i++){
 str();take(u32()*8)
 const type=u32(),name=({0:'F32',12:'Q4_K',14:'Q6_K'})[type]??('type'+type)
 u64()
 counts[name]=(counts[name]||0)+1
}
console.log({tensors:n,counts})
