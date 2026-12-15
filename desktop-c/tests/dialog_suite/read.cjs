const fs=require('node:fs'),path=require('node:path')
const dir=path.resolve(__dirname,'../../dist',process.env.AIOS_QA_LAB||'qa1500')
function read(batch){
 const rows=JSON.parse(fs.readFileSync(path.join(dir,batch+'.json'),'utf8').replace(/^\uFEFF/,'')), log=fs.readFileSync(path.join(dir,batch,'guest.log'),'utf8')
 let row,field,bytes,length,results=[]
 if(!log.includes('AIOS QWEN SHA256 PASS')||/SELFTEST FAIL|stage=99 /.test(log))console.error('check log',batch,log.slice(-240))
 for(let [,t,a,b] of log.matchAll(/QWEN stage=(\d+) count=(\d+) value=(\d+)/g)){
   if(t==80){
     if(+a!==results.length+1||Buffer.byteLength(rows[a-1].q)!==+b)throw Error('sequence '+a)
     row={...rows[a-1],bytes:+b,trace:[]}
   }
   if(t==89) {
     if(+a!==results.length+1)throw Error('bad window sequence')
     Object.assign(row,{openMask:b&65535,maximized:!!(b&65536),split:(b>>17)&31,terminalVisible:!!(b&4194304),terminalMax:!!(b&8388608)})
   }
   if(t==87)row.recycled=+a
   if(t==86 && row)row.trace.push(+a)
   if(t==1)row.sent=+a
   if(t==4){row.tokens=+a;row.cancelled=+b}
   if(t==90 && row) {row.initialPanel=(a&256)?'Terminal':['Desktop','Chat','Computer','Files','Tasks','Recycle','Apps','Settings'][a&255];row.initialMask=+b}
   if(t==81||t==82||t==91){field=t==81?'answer':t==91?'draft':'status';bytes=[];length=+a;row[field]=''}
   if(t==84){
     let v=Buffer.alloc(16);v.writeBigUInt64LE(BigInt(a));v.writeBigUInt64LE(BigInt(b),8);bytes.push(v)
     if(bytes.length*16>=length)row[field]=Buffer.concat(bytes).subarray(0,length).toString()
   }
   if(t==85){
     if(+a!==results.length+1||!row||row.status===undefined||row.answer===undefined)throw Error('data loss '+a)
     Object.assign(row,{panel:(b&256)?'Terminal':['Desktop','Chat','Computer','Files','Tasks','Recycle','Apps','Settings'][b&255],ime:!!(b&512),submitted:!!(b&1024)})
     Object.assign(row,{review:!!(b&2048),help:!!(b&4096)})
     results.push(row);row=undefined
   }
 }
 if(log.includes('stage=88 ')&&results.length!==rows.length)throw Error('missing rows')
 return results
}
module.exports=read
if(require.main===module){let rows=read(process.argv[2]);console.log(rows.length);for(let r of rows.slice(+(process.argv[3]||-6)))console.log(r.id,r.q,r.tokens,r.panel,(r.answer||r.status).slice(0,+(process.argv[4]||90)).replace(/\s+/g,' '))}
