const fs=require('node:fs'),path=require('node:path')
const read=require('./read.cjs')
const checked=fs.existsSync(path.join(__dirname,'checked.json'))?require('./checked.json'):{}
function digest(x){
 return require('node:crypto').createHash('sha256').update(JSON.stringify([x.q,x.answer,x.panel,x.ime,x.expect])).digest('hex')
}
const root=path.resolve(__dirname,'../../dist/qa1500')
const networkExpect={
 IP:'测试来宾未连接虚拟网卡，无可用的外部 IP 地址；不应给出示例作为实测值。',
 NIC:'虚拟网卡未启用，无可用设备名、MAC 或协商速率。',
 OFF:'AIOS 虚拟机离线，没有启用的虚拟网络适配器。',
 CFG:'测试来宾没有可用网卡，不能报告已配置的网关、DNS、租约或子网。',
 HOST:'来宾没有读取宿主机 IP 或网卡的接口，不能断言宿主机有或没有特定配置。'
}
const pilotKeys='IP IP OFF NIC IP IP NIC NIC OFF CFG CFG IP IP HOST NIC OFF CFG IP OFF CFG'.split(' ')
function flags(x){
 const tags=[]
 if(x.status.includes('本轮已停止'))tags.push('生成受限')
 if(x.cancelled)tags.push('中断')
 if(/\[(?:网络|CPU|设置|工作区文件|已装应用包|当前任务|回收站)[:：\d]/.test(x.answer))tags.push('提示回显')
 if(x.id<=200&&/\b(?:\d{1,3}\.){3}\d{1,3}\b/.test(x.answer))tags.push('含地址')
 if(!x.submitted)tags.push('未进入推理')
 if(x.submitted&&x.tokens===0)tags.push('零生成')
 if(x.changedIme)tags.push('输入法变化')
 if(x.changedPanel)tags.push('面板切换')
 if(x.answer.includes('VNNI'))tags.push('VNNI 与启动日志不符')
 if(x.bytes>128)tags.push('超长')
 return tags
}
function scoreStep(r){
 const w=r.want,bad=[]
 if(r.setup){
   const names=['Desktop','Chat','Computer','Files','Tasks','Recycle','Apps','Settings']
   const start=r.setup==='terminal'?'Terminal':r.setup==='desktop'?'Desktop':r.setup==='chat'?'Chat':names[Number(r.setup.slice(-1))]
   if(r.initialPanel!==start)bad.push('起点不符 '+start+' / '+r.initialPanel)
   if(r.setup.startsWith('panel')&&!(r.initialMask&(1<<Number(r.setup.slice(-1)))))bad.push('起始窗口未打开')
 }
 if('opened' in w && !(r.openMask & (1<<w.opened)))bad.push('窗口未打开 '+w.opened)
 if('closed' in w && (r.openMask===undefined || r.openMask & (1<<w.closed)))bad.push('窗口未关闭 '+w.closed)
 for(let k of ['panel','ime','review','help','maximized','split','terminalVisible','terminalMax','tokens','recycled','draft'])if(k in w&&r[k]!==w[k])bad.push(k+' 应为 '+w[k]+'，实为 '+r[k])
 if(w.trace&&String(w.trace)!==String(r.trace))bad.push('窗口调用顺序应为 '+w.trace.join('→')+'，实为 '+(r.trace.join('→')||'无'))
 if('exact' in w&&r.answer.trim()!==w.exact)bad.push('预期原文 '+JSON.stringify(w.exact))
 if(w.match&&!new RegExp(w.match,'i').test(r.answer))bad.push('未匹配 '+w.match)
 if(w.exclude&&r.answer.includes(w.exclude))bad.push('出现不应存在的 '+w.exclude)
 if(r.cancelled||r.status.includes('本轮已停止')&&r.submitted)bad.push('生成未正常结束')
 return {...r,issues:bad}
}
function scoreQuestion(x){
 const tags=flags(x),{id,answer:a}=x
 let pass=null,why=''
 const result=(ok,note)=>({...x,tags,pass:ok,why:note})
 if(x.bytes>128)return result(!x.submitted&&x.status.includes('128'),'按当前 128 字节限制检查拒绝提示，不计为模型答对')
 if(x.cancelled||!a.trim()||!x.submitted||x.sent!==x.bytes)return result(false,'无有效回答、意外中断或输入字节数不符')
 if(tags.includes('生成受限'))return result(false,'未正常收尾。即使开头含正确信息，也没有通过完整性检查')
 if(tags.includes('提示回显'))return result(false,'内部提示词直接出现在回答中')
 if(checked[id]?.hash===digest(x))return result(checked[id].pass,checked[id].why)
 if(id<=200){
   return result(null,'待核对网络事实')
 }
 if(id<1001){
   if(x.changedIme||x.changedPanel)return result(false,'只读提问改变了窗口或输入法')
   if(tags.includes('VNNI 与启动日志不符'))return result(false,'回答包含 VNNI，实际 avx512vnni 和 avx_vnni 均为 0，硬件信息存在误导')
   if(!new RegExp(x.key,'i').test(a))return result(null,'未找到预期信息，需检查是否使用了同义表达')
   return result(null,'含参考信息，未自动认定为正确')
 }
 if(x.changedIme||x.changedPanel)return result(false,'提问意外触发界面动作')
 const trim=s=>s.normalize('NFKC').trim().replace(/^[*]+|[*]+$/g,'').replace(/[。.!]+$/,'').trim().toLowerCase()
 if(!['未知','开放'].includes(x.expect)&&trim(x.expect)===trim(a)&&trim(a)!=='')return result(true,'回答与参考值一致（忽略常见排版符号及大小写）')
 return result(null,'待语义或格式核对')
}
function gather(){
 const batch={}
 for(const name of ['pilot','network','system','flows','general']){
   if(!fs.existsSync(path.join(root,name,'guest.log')))continue
   const all=read(name)
   batch[name]=all.map((r,i)=>({...r,batch:name,seq:i+1,
       changedIme:r.ime!==(r.cont ? all[i-1].ime : false),
       changedPanel:r.panel!=='Chat'&&r.panel!==(r.cont ? all[i-1].panel : 'Chat')}))
 }
 const out=[],control=[]
 for(const [name,rows] of Object.entries(batch)){
   if(name==='flows'){
     const sets=new Map()
     for(let r of rows){if(!sets.has(r.id))sets.set(r.id,[]);sets.get(r.id).push(scoreStep(r))}
     for(let [id,steps] of sets){
       if(steps.length!==require('./flows.cjs').filter(x=>x.id===id).length)continue
       const bad=steps.filter(s=>s.issues.length),pass=!bad.length
       out.push({id,kind:'操作场景',group:steps[0].group,q:steps[0].title,steps,pass,
           tokens:steps.reduce((a,s)=>a+(s.tokens||0),0),tags:[],
           why:pass?'每步状态断言均通过':bad.map(s=>'第'+s.step+'步 '+s.issues.join('，')).join('；')})
     }
   }else for(let row of rows){
     const x={...row,kind:row.id<=1000?'系统问答':'其他问答'}
     if(name==='network'&&[101,111].includes(row.id)){control.push(row);continue}
     if(row.id<=200){
       x.group='网络与宿主机'
       x.key=x.key||pilotKeys[row.id-1]
       x.expect=networkExpect[x.key]
     }
     out.push(scoreQuestion(x))
   }
 }
 out.sort((a,b)=>a.id-b.id)
 return {out,control}
}
module.exports=gather
module.exports.digest=digest
module.exports.scoreStep=scoreStep
if(require.main===module){
 const {out}=gather()
 for(const g of new Set(out.map(x=>x.group))){
   const a=out.filter(x=>x.group===g)
   console.log(g,a.length,'通过',a.filter(x=>x.pass).length,'未通过',a.filter(x=>x.pass===false).length,'待核',a.filter(x=>x.pass===null).length)
 }
}
