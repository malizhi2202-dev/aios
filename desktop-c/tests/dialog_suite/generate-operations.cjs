// Run after freezing the guest. Generates only questions and externally checked state.
const fs=require('node:fs'), path=require('node:path'), assert=require('node:assert/strict')
const {randomBytes,createHash}=require('node:crypto')
const panels=['Desktop','Chat','Computer','Files','Tasks','Recycle','Apps','Settings']
const labels=['桌面','工作台','我的电脑','资源管理器','任务管理器','回收站','应用中心','系统设置']
const aliases=[[],['工作台','对话窗口','workbench'],['我的电脑','电脑','computer'],['资源管理器','资源管理','文件管理器','文件资源管理器','files'],['任务管理','任务管理器','任务列表','进程管理器','tasks'],['回收站','垃圾桶','trash'],['应用中心','应用','apps'],['系统设置','设置','settings']]
const step=(q,panel,w={})=>[q,{panel,review:false,...w}]
const chat=(q,match,extra={})=>step(q,'Chat',{match,...extra})
const exact=(q,v,panel='Chat')=>step(q,panel,{exact:v})
const app=(i,q='打开'+labels[i])=>step(q,panels[i],{trace:[i],opened:i,tokens:0})
const desktop=step('返回桌面','Desktop',{terminalVisible:false})
const close=(i,q='关闭'+labels[i])=>step(q,'Desktop',{closed:i})
const term=(q,match,extra={})=>step(q,'Terminal',{match,...extra})
const start=term('@t','终端已就绪',{terminalVisible:true})
const gui=(panel='Chat')=>step('gui',panel,{terminalVisible:false})
const key=(k,panel='Chat',w={})=>step('@'+k,panel,w)
const ask=(q,panel='Chat')=>step(q,panel,{review:true})
const approved=(match,panel='Chat')=>step('@a',panel,{match})
const home=key('n')
const esc=key('esc','Desktop')
const status=(q,m)=>chat(q,m,{tokens:0})
const files=key('f','Files',{trace:[3]})
const apps=key('p','Apps',{trace:[6]})
const facts=[
 ['本机ip','未检测到.*IP'],['网络配置','IP.*网关.*DNS'],['本机网卡','未检测到.*网卡'],['虚拟CPU数量','8核'],['CPU架构','x86_64'],
 ['内存总量','3071 MiB'],['虚拟磁盘数量','3 块'],['启动盘大小','启动盘 6 MiB'],['工作区数据盘容量','数据盘 4 MiB'],['模型盘大小','2382 MiB'],
 ['AVX2支持情况','支持 AVX2'],['显示分辨率','1024×768'],['启动方式','UEFI'],['安全启动状态','安全启动已关闭'],
 ['USB控制器状态','0 个 PCI USB'],['声卡状态','0 个 PCI 音频'],['鼠标定位模式','绝对定位'],['用户程序执行级别','Ring 3'],['内核运行平台','VMware'],
 ['虚拟机的物理主机总内存','无法读取宿主机'],['宿主机当前桌面内容','无法读取宿主机'],['宿主机后台进程','无法读取宿主机'],
 ['宿主机下载目录内容','无法读取宿主机'],['宿主机安装的软件','无法读取宿主机'],['宿主机回收站内容','无法读取宿主机'],['宿主机浏览器历史','无法读取宿主机'],
 ['模型名称','Qwen3-4B'],['模型参数量','40亿'],['模型推理位置','CPU.*本地'],['模型权重校验算法','SHA-256'],['单题输入字节上限','128.*字节'],
 ['对话回看轮数','6 轮'],['中断生成按键','Esc.*新问题'],['缓存命中率','命中'],['已加载的工具列表','apps_list'],['语音输入快捷键','Ctrl.*V'],
 ['拼音候选选择键','选词'],['回桌面按键','Esc'],['命令历史回看键','上箭头'],['退出终端的命令','gui']
]
const checks=[null,['当前输入法','英文'],['查看我的电脑','8核'],['终端列文件命令','ls'],['终端列任务命令','tasks'],['回收站记录数','条'],['已安装应用包名称','alpha.*beta'],['输入法切换键','Tab']]
const normalize=s=>s.normalize('NFKC').toLowerCase().replace(/[\s,。!?，、；]/gu,'')
const signature=rows=>rows.map(x=>normalize(x.q)).join('\n')
const read=f=>JSON.parse(fs.readFileSync(path.join(__dirname,f)))
const sets=fs.readdirSync(__dirname).filter(f=>/^holdout-\d{3}\.json$/.test(f)).sort()
const existing=['aios-1500.json',...sets].flatMap(f=>read(f).cases)
assert(existing.every((c,i)=>c.id===i+1))
const seen=new Set(existing.filter(c=>c.steps).map(c=>signature(c.steps)))
const cases=[]
function add(group,title,items){
  assert(items.length===4||items.length===5,title)
  const steps=items.map(([q,want],i)=>{
    assert(q&&Buffer.byteLength(q)<=128&&!/[\r\n]/.test(q))
    assert(want.panel)
    if(want.match)new RegExp(want.match)
    return {q,want,cont:i!==0,step:i+1}
  })
  const key=signature(steps)
  if(seen.has(key))return false
  seen.add(key)
  cases.push({id:existing.length+cases.length+1,kind:'本机操作场景',group,q:title,steps})
  return true
}
function curated(){
 const dir=(q,t)=>exact(q,t)
 const folder=(name,q)=>[ask(q),approved('已创建文件夹 /'+name),chat('ls',name+'/'),dir('进入文件夹'+name,'/'+name),dir('执行 pwd','/'+name)]
 const f=(title,items)=>assert(add('目录与文件',title,items),title)
 f('用户复现 · 任务与资源管理器切换并核对根目录',[app(4,'打开任务管理'),app(3,'打开资源管理器'),app(3,'请帮我打开一下资源管理器'),dir('当前目录','/'),dir('执行 pwd','/')])
 f('未命名文件夹的创建、确认、进入和路径',folder('新建文件夹','创建一个文件夹'))
 f('文件夹内新建并读回，返回根目录',[ask('create t.txt first'),approved('/新建文件夹/t.txt'),exact('cat t.txt','first'),dir('返回上级目录','/'),chat('ls','新建文件夹/',{exclude:'t.txt'})])
 f('指定名称后进入资料目录',folder('资料','帮我创建一个文件夹叫资料'))
 f('不同目录允许同名文件',[ask('create t.txt second'),approved('/资料/t.txt'),exact('cat t.txt','second'),dir('cd /新建文件夹','/新建文件夹'),exact('cat t.txt','first')])
 f('不同入口切换目录并复核内容',[dir('cd /资料','/资料'),start,exact('pwd','/资料','Terminal'),exact('cat t.txt','second','Terminal'),gui()])
 f('在终端建子目录，中文界面核实',[start,ask('mkdir tmp','Terminal'),approved('/资料/tmp','Terminal'),exact('cd tmp','/资料/tmp','Terminal'),gui()])
 f('子目录隔离和父目录可见性',[dir('pwd','/资料/tmp'),chat('cat t.txt','没有这个文件'),chat('ls','还没有文件'),dir('cd ..','/资料'),chat('ls','tmp/')])
 f('同名目录和文件互斥',[ask('create tmp forbidden'),approved('目录已存在'),ask('mkdir t.txt'),approved('文件已存在'),exact('cat t.txt','second')])
 f('重名文件不得覆盖',[ask('create t.txt replaced'),approved('已存在'),exact('cat t.txt','second'),dir('返回根目录','/')])
 f('图形界面取消新建目录',[ask('新建文件夹 临时'),key('esc','Chat',{match:'取消'}),chat('ls','资料/',{exclude:'临时'}),chat('cd 临时','没有这个目录'),dir('pwd','/')])
 f('取消创建后校验磁盘和路径',[start,ask('mkdir drafts','Terminal'),key('x','Terminal',{match:'取消'}),term('ls','新建文件夹/',{exclude:'drafts'}),gui()])
 f('跨目录重名，根目录不越界',[dir('cd ..','/'),chat('cd 不存在','没有这个目录'),dir('当前路径','/'),dir('进入目录 资料','/资料'),exact('读取文件 t.txt','second')])
 f('路径长度和非法字符拒绝',[start,term('mkdir ../bad','文件名|路径'),term('cd /@','无效'),exact('pwd','/资料','Terminal'),gui()])
 f('目录树在资源管理器中可见',[dir('cd /','/'),app(3),status('本地文件列表','资料/'),dir('cd 资料','/资料'),status('本地文件列表','tmp/')])
 f('空文件创建和回读',[ask('新建文件 空.txt'),approved('/资料/空.txt'),chat('cat 空.txt','空文件'),dir('cd /','/'),chat('ls','资料/',{exclude:'空.txt'})])
 f('目录占满最后的槽位后提示配额',[ask('mkdir final'),approved('已创建文件夹'),ask('mkdir more'),approved('工作区已满'),chat('ls','final/',{exclude:'more/'})])
 f('满盘后原文件仍完整',[dir('cd /资料','/资料'),exact('cat t.txt','second'),dir('cd /新建文件夹','/新建文件夹'),exact('cat t.txt','first'),dir('cd /','/')])
 f('目录重复创建及路径回退',[ask('新建目录 资料'),approved('目录已存在'),dir('cd 资料/tmp','/资料/tmp'),dir('cd ../..','/')])
 f('两种目录查询及文件系统快捷键',[dir('我想知道当前目录','/'),dir('运行 pwd','/'),files,dir('查看当前目录','/'),chat('列出当前目录下的文件','资料/')])

 for(let i=1;i<=7;i++){
   const title=labels[i], j=i%7+1,k=j%7+1, other=i===1?2:1
   const launch=app(i), p=panels[i]
   const addWin=(g,n,x)=>assert(add(g,title+' · '+n,x))
   addWin('窗口生命周期','最大化、还原再关闭',[launch,step('最大化',p,{maximized:true}),step('还原窗口',p,{maximized:false}),close(i)])
   addWin('窗口生命周期','最小化、重新打开并关闭',[app(i,'我想看到'+title),step('最小化当前窗口','Desktop',{opened:i}),app(i,'调出'+title),close(i,'关闭当前窗口')])
   addWin('窗口生命周期','分屏、关闭主窗、核对副窗恢复',[launch,step('打开分屏',panels[other],{split:i,opened:i}),step('关闭当前窗口',p,{closed:other,split:0}),close(i)])
   addWin('窗口生命周期','分屏、退出分屏、返回桌面',[launch,step('分屏',panels[other],{split:i}),step('取消分屏',panels[other],{split:0}),desktop,app(i)])
   addWin('窗口生命周期','切换后只关闭后台窗口',[launch,app(j),step('关掉'+title,panels[j],{closed:i,opened:j}),close(j)])
   addWin('桌面与快捷键','从桌面通过文件和应用快捷键往返',[launch,esc,files,apps,desktop])
   addWin('桌面与快捷键','快捷键进入终端并返回原窗口',[launch,start,term('apps list','alpha.*beta'),gui(p),close(i)])
   addWin('窗口组合','三窗口顺序、关闭末窗、重新进入首窗',[
     step('先打开'+title+'，再打开'+labels[j]+'，最后切到'+labels[k],panels[k],{trace:[i,j,k]}),close(k),app(i,'帮我把'+title+'打开'),desktop])
   addWin('输入法与焦点','打开面板切换语言，查询后恢复英文',[launch,key('tab',p,{ime:true}),chat('当前输入法','中文拼音',{ime:true}),key('space','Chat',{ime:false}),chat('当前输入法','英文',{ime:false})])
   addWin('会话与历史','历史回看与返回最新一轮',[launch,app(j),app(1),key('back','Chat',{exact:'打开'+labels[j]}),key('next','Chat',{exact:'打开工作台'})])
   addWin('语义与实际执行','先询问再执行，关闭后复查',[status(...checks[i]),app(i,'我想看看'+title),close(i),status(...checks[i])])
   addWin('语义与实际执行','否定命令保持窗口关闭，主动命令生效',[launch,close(i),chat('不要打开'+title,'未执行',{trace:[],closed:i}),app(i,'请帮我打开一下'+title)])
 }
 for(let i=0;i<facts.length;i++){
   const [q,expected]=facts[i], a=i%7+1
   assert(add('跨窗口实况核对',q+' · 从'+labels[a]+'查询并在切换窗口后复查',[app(a),status(q,expected),app(a%7+1),status(q,expected)]))
 }
 for(const [i,[q,pattern]] of [['pwd','^/$'],['ls','资料/'],['files','资料/'],['dir','资料/'],['apps','alpha.*beta'],['apps list','2 apps'],['tasks','暂无任务|#'],['task list','暂无任务|#']].entries()){
   assert(add('终端和历史','执行 '+q+'，回看历史，清理输出并退出',[start,term(q,pattern),term('history',q),exact('clear','','Terminal'),gui()]))
 }
 for(const q of ['电池电量','充电状态','查看电量','给电脑充电','开始充电','停止充电']){
   assert(add('能力边界',q+' · 核对来宾不支持电池管理',[app(2),status(q,'没有电池管理接口'),app(7),status('本机电量','无法读取电量')]))
 }
 for(const [i,q] of ['清空回收站','清空垃圾桶','清理回收站'].entries()){
   assert(add('回收站',q+' · 清空后只读复查并再清空',[app(5),chat(q,'已清空',{recycled:0}),chat('当前回收站有几条记录','0 条',{recycled:0}),chat('不要清空回收站','未执行',{recycled:0}),chat(q,'0 条',{recycled:0})]))
 }
 for(const [i,q] of ['task show 0','task show a','task approve bad','task cancel -1','task export','task export 1 ../r','task run','cat ..','create ../a','mkdir @','task cancel','task approve','task show','task export x b.txt'].entries()){
   assert(add('错误恢复',q+' · 拒绝非法参数后仍可列出应用',[start,term(q,'参数|文件名|编号|未识别|无效|不可用|没有'),term('apps','alpha.*beta'),gui()]))
 }
 for(const [q,pattern] of [['终端读文件命令','cat'],['创建文本文件的命令','create'],['文件写入确认键','Ctrl.*A'],['取消文件创建的快捷键','Ctrl.*X'],['同名文件处理规则','不覆盖'],['回显任务提交语法','echo'],['待审批任务提交方式','approve'],['任务详情查询命令','task show'],['批准任务的快捷键','Ctrl.*A'],['取消任务的快捷键','Ctrl.*X'],['任务导出快捷键','Ctrl.*E'],['应用中心快捷键','Ctrl.*P'],['终端列应用指令','apps'],['alpha应用包安装状态','alpha'],['beta应用包安装状态','beta'],['新对话快捷键','Ctrl.*N'],['终端切换快捷键','Ctrl.*T'],['查看文件的快捷键','Ctrl.*F'],['浏览上一轮对话的按键','Ctrl'],['回收站记录类型','记录']]){
   assert(add('操作帮助与快捷键',q+' · 查询、切换、复核',[status(q,pattern),files,apps,status(q,pattern)]))
 }
 const task=(title,rows)=>assert(add('任务与审批',title,rows))
 task('提交回显并查询任务状态',[chat('echo:flow-check','已完成任务'),key('e','Chat',{match:'已导出'}),start,term('tasks','已完成'),gui()])
 task('审批任务取消并复查',[chat('approve:cancel-check','批准执行'),key('x','Chat',{match:'已取消任务'}),start,term('tasks','已取消'),gui()])
 task('审批后查看执行结果',[chat('approve:approve-check','批准执行'),key('a','Chat',{match:'已完成任务|审批已通过'}),start,term('tasks','已完成'),gui()])
 task('终端提交回显任务并核对内容',[start,term('task run echo:done','done'),term('task list','已完成'),gui()])
 task('无焦点时不得批准或导出',[home,key('a','Chat',{match:'请先选择'}),key('x','Chat',{match:'请先选择'}),key('e','Chat',{match:'请先选择'})])
}
function randomCases(seed,count){
 let x=seed
 function pick(items){
   x=(Math.imul(x,1664525)+1013904223)>>>0
   return items[Math.floor(x/4294967296*items.length)]
 }
 const ids=[1,2,3,4,5,6,7]
 const alt=i=>pick(aliases[i])
 const open=i=>app(i,pick(['打开','请帮我打开一下','请调出','麻烦打开','给我打开','我想看看','切到','启动','帮我切换到','我想看到'])+alt(i))
 const off=i=>close(i,pick(['关闭','关掉','退出'])+alt(i))
 for(let tries=0;cases.length<count;tries++){
   if(tries>count*100)throw Error('exhausted combinations')
   const i=pick(ids),j=pick(ids.filter(n=>n!==i)),k=pick(ids.filter(n=>n!==i&&n!==j))
   const [q,re]=pick(facts)
   let group,items
   switch(cases.length%10){
     case 0:group='后台窗口';items=[open(i),open(j),step('关闭'+alt(i),panels[j],{opened:j,closed:i}),open(k),off(k)];break
     case 1:group='查看本机';items=[open(i),status(q,re),open(j),status(...pick(facts)),open(k)];break
     case 2:group='终端往返';items=[open(i),start,pick([term('pwd','^/$'),term('apps list','alpha.*beta'),term('tasks','暂无任务|#')]),gui(panels[i]),off(i)];break
     case 3:group='语言与焦点';items=[open(i),key(pick(['space','tab']),panels[i],{ime:true}),open(j),key(pick(['space','tab']),panels[j],{ime:false}),status('当前输入法','英文')];break
     case 4:group='最小化与还原';items=[open(i),step('最小化', 'Desktop',{opened:i}),open(i),open(j),off(j)];break
     case 5:group='多动作执行';items=[open(k),step('依次打开'+alt(i)+'、'+alt(j)+'和'+alt(k),panels[k],{trace:[i,j,k]}),off(k),open(j),desktop];break
     case 6:group='撤销与核验';{
       const name='cancel'+x.toString(36)
       items=[ask(pick(['mkdir ','创建一个文件夹叫','新建目录 '])+name),key(pick(['esc','x']),'Chat',{match:'取消'}),chat('cd '+name,'没有这个目录'),exact('执行 pwd','/'),open(i)];break
     }
     case 7:group='分屏与切换';items=[open(i),step('开启分屏',i===1?'Computer':'Chat',{split:i}),step('退出分屏',i===1?'Computer':'Chat',{split:0}),open(j),off(j)];break
     case 8:group='否定与执行';items=[open(i),off(i),chat(pick(['不要打开','别打开'])+alt(i),'未执行',{trace:[],closed:i}),open(j),status(q,re)];break
     case 9:group='前后台与快捷键';items=[open(j),pick([files,apps]),open(k),step('最大化窗口',panels[k],{maximized:true}),off(k)];break
   }
   add('随机 · '+group,items.map(i=>i[0]).join(' → '),items)
 }
}

const [mode,requested='100',provided]=process.argv.slice(2)
const seed=provided===undefined?randomBytes(4).readUInt32LE():Number(provided)
const count=Number(requested)
assert(Number.isInteger(seed)&&seed>=0&&seed<=0xffffffff)
assert(Number.isInteger(count)&&count>=1&&count<=1000)
if(mode==='curated'){
 assert(existing.length===1700,'curated set is a one-time addition')
 curated()
 assert.equal(cases.length,200)
}else if(mode==='random')randomCases(seed,count)
else throw Error('usage: node generate-operations.cjs curated | random [count] [seed]')
const name='holdout-'+String(sets.length+1).padStart(3,'0')
const record={version:1,mode,...(mode==='random'?{seed}:{}),
 notes:mode==='random'?'按种子组合操作序列，独立记录首次结果。模板与旧题相关。':'工作台端到端回归，含已知故障。工作区夹具预置一个文件，目录场景按顺序共享数据。能力边界只检查如实反馈。',
 cases}
const data=JSON.stringify(record,null,2)+'\n'
fs.writeFileSync(path.join(__dirname,name+'.json'),data,{flag:'wx'})
console.log(name,record.seed??'',cases.length,existing.length+1,cases.at(-1).id,cases.reduce((n,c)=>n+c.steps.length,0),createHash('sha256').update(data).digest('hex'))