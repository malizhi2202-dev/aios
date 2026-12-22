// Independent scalar check against unquantized local tensors. Run at repo root.
const fs=require('node:fs'),assert=require('node:assert/strict');
const {bytes,offsets,digest}=require('../../../../aios-inference-lab/iq3.cjs');
const index=require('../../../../models/qwen4-parts/model.safetensors.index.json').weight_map;
const codebook=[];
const rust=fs.readFileSync('aios-inference-lab/src/host/qwen4/iq3.rs','utf8');
const bits=rust.match(/0x[0-9a-f]{16}/g).map(BigInt);
assert.equal(bits.length,64);
for(let i=0;i<4096;i++)if((bits[i>>6]>>BigInt(i%64))&1n){
 codebook.push([0,3,6,9].map(s=>[4,12,20,28,36,44,52,62][(i>>s)&7]));
}
assert.equal(codebook.length,256);
const read=(fd,pos,len)=>{const b=Buffer.alloc(len);assert.equal(fs.readSync(fd,b,0,len,pos),len);return b};
const sha={};
for(const name of Object.keys(offsets)){
 const file='models/gsq-37-'+name+'.bin',n=fs.statSync(file).size;
 if(n<bytes&&!process.argv.includes('--partial'))throw Error('incomplete '+name);
 const packed=fs.readFileSync(file);
 if(n===bytes)sha[name]=digest(packed);
 const down=name==='down';
 const key='model.language_model.layers.37.mlp.experts.'+(down?'down':'gate_up')+'_proj';
 const fd=fs.openSync('models/qwen4-parts/'+index[key],'r');
 const h=Number(read(fd,0,8).readBigUInt64LE()),entry=JSON.parse(read(fd,8,h))[key];
 assert.equal(entry.dtype,'BF16');
 const start=8+h+entry.data_offsets[0],per=2*512*2048,capacity=Math.floor(n/(bytes/256));
 const ids=process.argv.includes('--all')?Array.from({length:capacity},(_,i)=>i):Array.from(new Set([0,Math.floor(capacity/2),capacity-1]));
 for(const id of ids){
  const raw=read(fd,start+per*(id*(down?1:2)+(name==='up'?1:0)),per);
  const v=Buffer.alloc(4);
  let aa=0,ab=0,bb=0,k=0;
  for(let block=0;block<4096;block++){
   const p=(id*4096+block)*98;
   const f=packed.readUInt16LE(p),e=(f>>10)&31;
   assert(e<31);
   const d=(f&32768?-1:1)*(e?1024+(f&1023):f&1023)*2**(Math.max(e,1)-25);
   for(let group=0;group<8;group++){
    const tag=packed.readUInt32LE(p+66+group*4);
    for(let j=0;j<4;j++){
     let signs=(tag>>>(7*j))&127,parity=1;
     for(let i=0;i<8;i++,k++){
      const s=i===7?parity:signs&(1<<i)?-1:1;
      parity*=s;
      const a=s*d*(0.5+(tag>>>28))*0.5*codebook[packed[p+2+8*group+2*j+(i>>2)]][i%4];
      v.writeUInt16LE(raw.readUInt16LE(k*2),2);
      const b=v.readFloatLE();
      aa+=a*a;ab+=a*b;bb+=b*b;
     }
    }
   }
  }
  const cos=ab/Math.sqrt(aa*bb),ratio=Math.sqrt(aa/bb);
  console.log({name,id,k,cos,ratio});
  assert(cos>0.9&&ratio>0.8&&ratio<1.2);
 }
 fs.closeSync(fd);
}
console.log(JSON.stringify(sha,null,2));

