// Read only the pinned BF16 data. No code from the model repo is executed.
const fs = require('node:fs');
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const expected = '50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d';
const read = f => JSON.parse(fs.readFileSync(f,'utf8'));
const target = read('models/qwen4-parts/config.json').text_config;
const tokenizer = read('models/qwen4-parts/tokenizer_config.json');
const mib = 1024**2, taps = [19,23,27,31,35], mask = 248077;
const bytes = 790326352;
function inspect(header) {
  const {hidden_size:h,vocab_size:v,layer_types:types} = target;
  assert.deepEqual([h,v,types.length],[2048,248320,40]);
  assert(taps.every(i=>types[i]==='full_attention'));
  assert(mask<v);
  const shapes = {
    'fc.weight':[h,taps.length*h], 'hidden_norm.weight':[h], 'norm.weight':[h],
    'candidate_selector.hidden_projection.weight':[256,h],
    'candidate_selector.predecessor_codebook':[v,256],
    'candidate_selector.successor_codebook':[v,256]
  };
  for (let i=0;i<5;i++) {
    const prefix = 'layers.'+i+'.';
    for (const stage of ['attention_conv','mlp_conv']) {
      shapes[prefix+stage+'.base_kernel'] = [2,2,h];
      shapes[prefix+stage+'.kernel_projection.weight'] = [512,h];
    }
    for (const name of ['input_layernorm','post_attention_layernorm']) shapes[prefix+name+'.weight']=[h];
    for (const name of ['gate','up','down']) shapes[prefix+'mlp.'+name+'_proj.weight']=name==='down'?[h,6144]:[6144,h];
    for (const name of ['q','k','v','o']) shapes[prefix+'self_attn.'+name+'_proj.weight']=['k','v'].includes(name)?[256,h]:[h,h];
    for (const name of ['q','k']) shapes[prefix+'self_attn.'+name+'_norm.weight']=[128];
  }
  const names=Object.keys(header).filter(k=>k!=='__metadata__');
  assert.deepEqual(names.sort(),Object.keys(shapes).sort());
  let offset=0,selector=0;
  for(const k of names.sort((a,b)=>header[a].data_offsets[0]-header[b].data_offsets[0])) {
    const t=header[k];
    assert.equal(t.dtype,'BF16',k);
    assert.deepEqual(t.shape,shapes[k],k);
    const length=t.shape.reduce((n,x)=>n*x,2);
    assert.deepEqual(t.data_offsets,[offset,offset+length],k);
    offset+=length;
    if(k.startsWith('candidate_selector.'))selector+=length;
  }
  assert.equal(offset+8784,bytes);
  const kv=5*2*2048*2*128*2/mib;
  const room=[5517,5416].map(availableMiB=>({
    availableMiB,afterK39AndReserveMiB:availableMiB-39*135-128,
    maxKWithDraftBeforeScratch:Math.floor((availableMiB-128-offset/mib-kv)/135)
  }));
  return {tensors:names.length,parameters:offset/2,weightMiB:offset/mib,selectorMiB:selector/mib,
    draftKVPerLaneMiB:kv,taps,projection:shapes['fc.weight'],targetResidualWidth:h*target.hc_count,
    mask,localAddedTokenName:tokenizer.added_tokens_decoder?.[mask]?.content??null,room};
}
async function main(){
  const [option,path]=process.argv.slice(2);
  assert(path && ['--layout','--weights'].includes(option),'--layout directory.json or --weights model.safetensors');
  if(option==='--layout')return {mode:'header-only',...inspect(read(path))};
  const handle=await fs.promises.open(path,'r');
  try{
    assert.equal((await handle.stat()).size,bytes,'unexpected checkpoint length');
    const hash=createHash('sha256');
    for await(const chunk of handle.createReadStream({autoClose:false}))hash.update(chunk);
    const sha256=hash.digest('hex');
    assert.equal(sha256,expected,'checkpoint checksum');
    const b=Buffer.alloc(8784);
    assert.equal((await handle.read(b,0,b.length,0)).bytesRead,b.length);
    assert.equal(b.readBigUInt64LE(),8776n);
    return {mode:'verified-checkpoint',sha256,...inspect(JSON.parse(b.subarray(8).toString()))};
  }finally{await handle.close();}
}
main().then(result=>console.log(JSON.stringify(result,null,2))).catch(e=>{console.error(e);process.exitCode=1});
