// Separate scalar decoding and comparison to the original BF16 tensor data.
const fs=require('node:fs'),assert=require('node:assert/strict');
const {digest}=require('../../../../aios-inference-lab/iq3.cjs');
const layout=require('../../../../aios-inference-lab/gsq-layout.json');
const index=require('../../../../models/qwen4-parts/model.safetensors.index.json').weight_map;
function grid(small){
 const file='aios-inference-lab/src/host/qwen4/iq3'+(small?'.rs':'/s.rs');
 const bits=fs.readFileSync(file,'utf8').match(/0x[0-9a-f]{16}/g).map(BigInt);
 assert.equal(bits.length,64);
 const out=[];
 for(let i=0;i<4096;i++)if((bits[i>>6]>>BigInt(i%64))&1n)
  out.push([0,3,6,9].map(s=>small?[4,12,20,28,36,44,52,62][(i>>s)&7]:1+2*((i>>s)&7)));
 assert.equal(out.length,small?256:512);return out;
}
const read=(fd,pos,len)=>{const b=Buffer.alloc(len);assert.equal(fs.readSync(fd,b,0,len,pos),len);return b};
const summary=[];
for(const layer of process.argv[2].split(',')){
 for(const [name,[type,offset,bytes]] of Object.entries(layout[layer])){
  const file='models/gsq-'+layer+'-'+name+'.bin',small=type===18,len=small?98:110;
  assert(type===18||type===21);
  const partial=process.argv.includes('--sample');
  const packed=fs.readFileSync(partial?file+'.0.part':file);
  if(!partial){
   assert.equal(packed.length,bytes);
   assert.equal(digest(packed),fs.readFileSync(file.replace('.bin','.sha256'),'utf8').trim());
  }
  const table=grid(small),down=name==='down';
  const key='model.language_model.layers.'+layer+'.mlp.experts.'+(down?'down':'gate_up')+'_proj';
  const fd=fs.openSync('models/qwen4-parts/'+index[key],'r');
  const h=Number(read(fd,0,8).readBigUInt64LE()),entry=JSON.parse(read(fd,8,h))[key];
  assert.equal(entry.dtype,'BF16');
  const start=8+h+entry.data_offsets[0],per=2*512*2048;
  const results=[];
  for(let id=0;id<(partial?1:256);id++){
   const raw=read(fd,start+per*(id*(down?1:2)+(name==='up'?1:0)),per);
   const v=Buffer.alloc(4);
   let aa=0,ab=0,bb=0,k=0;
   for(let block=0;block<4096;block++){
    const p=(id*4096+block)*len;
    const f=packed.readUInt16LE(p),e=(f>>10)&31;
    assert(e<31);
    const d=(f&32768?-1:1)*(e?1024+(f&1023):f&1023)*2**(Math.max(e,1)-25);
    for(let group=0;group<8;group++){
     const tag=packed.readUInt32LE(p+66+group*4);
     const scl=small?(0.5+(tag>>>28))*0.5:1+2*((packed[p+106+(group>>1)]>>(group%2*4))&15);
     for(let j=0;j<4;j++){
      const signs=small?(tag>>>(7*j))&127:packed[p+74+group*4+j];
      let parity=1;
      for(let i=0;i<8;i++,k++){
       const s=small&&i===7?parity:signs&(1<<i)?-1:1;
       parity*=s;
       const q=j*2+(i>>2);
       const code=packed[p+2+8*group+q]+(small?0:256*((packed[p+66+group]>>q)&1));
       const a=s*d*scl*table[code][i%4];
       v.writeUInt16LE(raw.readUInt16LE(k*2),2);
       const b=v.readFloatLE();
       aa+=a*a;ab+=a*b;bb+=b*b;
      }
     }
    }
   }
   const cos=ab/Math.sqrt(aa*bb),ratio=Math.sqrt(aa/bb);
   console.log([layer,name,id,k,cos,ratio].join('\t'));
   assert(cos>0.9&&ratio>0.8&&ratio<1.2);
   results.push(cos);
  }
  fs.closeSync(fd);
  summary.push({layer,name,type,offset,bytes,sha:digest(packed),min:Math.min(...results),avg:results.reduce((a,b)=>a+b,0)/results.length});
 }
}
console.log(JSON.stringify(summary));

