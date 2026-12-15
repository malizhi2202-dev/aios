const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto'),vm=require('node:vm')
const gather=require('./score.cjs')
const {out,control}=gather(), lab=path.resolve(__dirname,'../../dist/qa1500')
const dest=path.resolve(__dirname,'../../../output/qa1500-20261215')
fs.mkdirSync(dest,{recursive:true})
const file=name=>path.join(dest,name)
const stats=a=>({total:a.length,passed:a.filter(x=>x.pass).length,failed:a.filter(x=>x.pass===false).length,pending:a.filter(x=>x.pass===null).length})
const by=(a,key)=>Object.fromEntries([...new Set(a.map(x=>x[key]))].map(v=>[v,stats(a.filter(x=>x[key]===v))]))
const actual=out.flatMap(x=>x.steps||[x]), final=process.argv.includes('--final')
const sum={...stats(out),byType:by(out,'kind'),byGroup:by(out,'group'),events:actual.length,controls:control.length,
    flags:Object.fromEntries([...new Set(out.flatMap(x=>x.tags))].map(t=>[t,out.filter(x=>x.tags.includes(t)).length]))}
function sha(f){
 const fd=fs.openSync(f,'r'),buf=Buffer.alloc(1024*1024),hash=crypto.createHash('sha256')
 try{
   let n
   while((n=fs.readSync(fd,buf,0,buf.length,null))>0)hash.update(buf.subarray(0,n))
   return hash.digest('hex')
 }finally{fs.closeSync(fd)}
}
if(final){
 const check=(p,e)=>{if(!p)throw Error(e)}
 check(out.length===1500&&out.every((r,i)=>r.id===i+1),'IDs')
 check(new Set(out.filter(x=>!x.steps).map(x=>x.q)).size===1300,'question duplicates')
 check(actual.length===2560&&control.length===2,'event count')
 check(sum.pending===0,'review incomplete')
 for(const n of ['pilot','network','system','flows','general']){
   const log=path.join(lab,n,'guest.log'),str=fs.readFileSync(log,'utf8')
   check(/AIOS QWEN stage=88 count=1 value=0/.test(str)&&str.includes('AIOS QWEN SHA256 PASS')&&!/SELFTEST FAIL|stage=99 /.test(str),'incomplete '+n)
   const count=JSON.parse(fs.readFileSync(path.join(lab,n+'.json'),'utf8').replace(/^\uFEFF/,'')).length
   check((str.match(/stage=85 /g)||[]).length===count,'wrong event count')
   check(str.includes('AIOS SMP ONLINE cpus=8')&&str.includes('AIOS DESKTOP GEOMETRY 1024x768'),'machine configuration')
   check(fs.readFileSync(path.join(lab,n,'qa.vmx'),'utf8').includes('ethernet0.present = "FALSE"'),'NIC')
   fs.copyFileSync(log,file(n+'.log'))
 }
 sum.sha256=Object.fromEntries(['pilot','network','system','flows','general'].flatMap(n=>[n+'/guest.log',n+'/boot-flat.vmdk']).concat(['aios-boot.efi','disk/model-flat.vmdk']).map(n=>[n,sha(path.join(lab,n))]))
}
for(let [name,data] of Object.entries({'results.json':out,'summary.json':sum,'controls.json':control}))fs.writeFileSync(file(name),JSON.stringify(data,null,2))
const template=fs.readFileSync(path.join(__dirname,'report.html'),'utf8')
const html=template.replace('__DATA__',()=>JSON.stringify(out).replaceAll('<','\\u003c'))
new vm.Script(html.split('<script>')[1].split('</script>')[0])
if(JSON.parse(html.split('type="application/json">')[1].split('</script>')[0]).length!==out.length)throw Error('report embed')
fs.writeFileSync(file('index.html'),html)
console.log(sum.byType,sum.flags)
