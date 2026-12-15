// Convert the terminal-bench serial RLE stream directly to lossless RGB PNG.
const fs=require('node:fs'),z=require('node:zlib'),assert=require('node:assert/strict')
function u32(v){const t=Buffer.alloc(4); t.writeUInt32BE(v); return t}
function chunk(name,bytes){
  const data=Buffer.concat([Buffer.from(name),bytes])
  let crc=-1
  for(const b of data){crc^=b; for(let n=0;n<8;n++)crc=(crc>>>1)^((crc&1)?0xedb88320:0)}
  return Buffer.concat([u32(bytes.length),data,u32((~crc)>>>0)])
}
const log=fs.readFileSync(process.argv[2],'utf8').replaceAll('\r','')
assert(log.includes('format=Bgrx8888')&&log.includes('BENCH DONE'))
const frames=[...log.matchAll(/FRAME 1024 768\n([\s\S]*?)ENDFRAME/g)]
assert.equal(frames.length,2)
for(const [i,match] of frames.entries()){
  const rows=match[1].trim().split('\n')
  assert.equal(rows.length,768)
  const pixels=Buffer.alloc(768*(1024*3+1))
  let k=0
  for(const row of rows){
    k++
    let width=0
    for(const pair of row.split(',').filter(Boolean)){
      const [len,v]=pair.split('.').map(v=>parseInt(v,16))
      assert(len>0 && len<=1024 && Number.isInteger(v))
      width+=len
      for(let n=0;n<len;n++){pixels[k++]=v>>>16; pixels[k++]=v>>>8; pixels[k++]=v}
    }
    assert.equal(width,1024)
  }
  const png=Buffer.concat([Buffer.from('89504e470d0a1a0a','hex'),
    chunk('IHDR',Buffer.concat([u32(1024),u32(768),Buffer.from([8,2,0,0,0])])),
    chunk('IDAT',z.deflateSync(pixels)),chunk('IEND',Buffer.alloc(0))])
  fs.writeFileSync(process.argv[3]+'-'+(i===0?'sky':'paper')+'.png',png)
}
