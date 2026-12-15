// Reproducible functional entry matrix. No production module is imported here.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const dir=__dirname
const get=name=>JSON.parse(fs.readFileSync(path.join(dir,name+'.json')))
const panels=['Desktop','Chat','Computer','Files','Tasks','Recycle','Apps','Settings','Terminal']
const names=['桌面','工作台','我的电脑','资源管理器','任务管理器','回收站','应用中心','系统设置','终端']
const aliases=[[],['工作台','对话窗口','workbench'],['我的电脑','电脑','computer'],['资源管理器','文件管理器','文件资源管理器','资源管理','文件管理','文件','files'],['任务管理器','任务管理','任务列表','进程管理器','任务','tasks'],['回收站','垃圾桶','trash'],['应用中心','应用','apps'],['系统设置','设置中心','设置','settings'],['终端','命令行','terminal','shell']]
const rows=[],norm=s=>s.normalize('NFKC').toLowerCase().replace(/[\s?!。!，、]/gu,'')
const original=['aios-1500',...['001','002','003','004'].map(n=>'holdout-'+n)].flatMap(n=>get(n).cases)
assert.equal(original.at(-1).id,2000)
const oldQuestions=new Set(original.filter(r=>!r.steps).map(r=>norm(r.q)))
const used=new Set()
const S=(q,p,w={})=>({q,want:{panel:panels[p],review:false,...w}})
const ask=(q,m)=>S(q,1,{match:m,tokens:0,trace:[]})
const term=(q,match,w={})=>S(q,8,{terminalVisible:true,match,...w})
const op=(i,q='打开'+names[i])=>i===8?term(q,'已打开.*终端',{tokens:0}):S(q,i,{trace:[i],opened:i,tokens:0})
const click=(x,y)=>'@click '+x+' '+y
const icon=i=>{const j=[2,3,4,5,1,8,6,7].indexOf(i);return click(68+j%2*114,110+Math.floor(j/2)*108)}
const dock=i=>click(i===0?38:492+66*(i===1?0:i===8?1:i),730)
const clicked=(i,q)=>S(q,i,i===8?{terminalVisible:true}:i?{trace:[i],opened:i}:{})
function single(group,feature,step,setup='chat'){
 const key=norm(step.q)
 if(used.has(key)||oldQuestions.has(key))return false
 used.add(key)
 rows.push({group,feature,q:feature+' · '+step.q,steps:[{...step,setup,step:1,cont:false}]})
 return true
}
const matrix=[]
function many(group,feature,items,setup='chat'){
 assert([4,5].includes(items.length))
 matrix.push({q:feature+' · '+items.map(s=>s.q).join(' → '),feature,group,steps:items.map((item,i)=>({...item,...(!i?{setup}:{}),step:i+1,cont:i>0}))})
}
for(let i=1;i<=8;i++){
 const setup=i===8?'terminal':'panel'+i
 single('桌面鼠标','桌面图标 · '+names[i],clicked(i,icon(i)),'desktop')
 single('任务栏鼠标','任务栏 · '+names[i],clicked(i,dock(i)))
 for(const alias of aliases[i]){
   for(const verb of ['打开','我想看到','请帮我调出','切换到'])single('工作台启动','进入'+names[i],op(i,verb+alias))
   single('工作台启动','前置宾语打开'+names[i],op(i,'帮我把'+alias+'打开'))
   for(const close of ['关闭','关掉'])single('窗口关闭','关闭'+names[i],i===8?S(close+alias,1,{terminalVisible:false}):S(close+alias,0,{closed:i}),setup)
 }
}
single('任务栏鼠标','显示桌面',clicked(0,dock(0)))
for(const [q,p,w] of [
 [click(955,86),0,{closed:1}],[click(884,86),0,{opened:1}],[click(922,86),1,{maximized:true}],
 [click(838,86),2,{split:1}],[click(800,24),1,{ime:true}],[click(756,86),1,{}],
 ['@esc',0,{}],['@tab',1,{ime:true}],['@space',1,{ime:true}],['@t',8,{terminalVisible:true}],
 ['@f',3,{trace:[3]}],['@p',6,{trace:[6]}],['@a',1,{match:'先选择'}],['@x',1,{match:'先选择'}],['@e',1,{match:'先选择'}],
 ['@up',1,{}],['@down',1,{}],['@n',1,{exact:''}],['回到桌面',0,{}],['显示桌面',0,{}],['返回桌面',0,{}],['切到桌面',0,{}],
 ['最小化当前窗口',0,{opened:1}],['最小化',0,{opened:1}],['最大化',1,{maximized:true}],['最大化当前窗口',1,{maximized:true}],
 ['分屏',2,{split:1}],['打开分屏',2,{split:1}],['开启分屏',2,{split:1}],['关闭当前应用',0,{closed:1}],['关闭当前窗口',0,{closed:1}],
 ['批准任务',1,{match:'审批.*拦截|手动审批|批准'}],['审批任务',1,{match:'审批.*拦截|手动审批|批准'}],
 ['切换中英文',1,{ime:true}],['切换输入法',1,{ime:true}],['清空回收站',1,{recycled:0}],['清空垃圾桶',1,{recycled:0}],['清理回收站',1,{recycled:0}]
])single(q.startsWith('@click')?'窗口鼠标':q.startsWith('@')?'键盘':'窗口和工作台',q,S(q,p,w))
single('设置鼠标','设置切换语言',S(click(400,211),7,{ime:true}),'panel7')
single('回收站鼠标','清空记录',S(click(330,283),5,{recycled:0}),'panel5')
const invalid='编号|参数|文件名|未识别|无效|不可用|失败|无法|找不到|没有|不存在|过期|失效|不可访问'
for(const [q,m] of [
 ['pwd','^/$'],['ls','夹'],['dir','夹'],['files','夹'],['apps','alpha.*beta'],['apps list','2 apps'],
 ['tasks','暂无任务'],['task','暂无任务'],['tasks list','暂无任务'],['task list','暂无任务'],
 ['history','暂无历史|tasks|task|apps'],['clear','^$'],['cat 夹','空文件'],['cat absent.log','没有这个文件'],
 ['cd /','^/$'],['cd ..','^/$'],['cd .','^/$'],['cd','^/$'],['cd /not-found','没有这个目录'],['cd /@','路径无效']
])single('内置终端','终端 '+q,term(q,m),'terminal')
for(const q of ['help','?'])single('内置终端','显示命令帮助',term(q,undefined,{help:true}),'terminal')
single('内置终端','返回图形模式',S('gui',1,{terminalVisible:false}),'terminal')
for(const cmd of ['task show','task cancel','task approve','task export']){
 for(const arg of ['','0','-1','hello','1.2','18446744073709551616','9','0x1','1 extra extra','999999999999']){
   single('任务参数与权限',cmd,term((cmd+' '+arg).trim(),invalid),'terminal')
 }
}
for(const q of ['task run','create','touch','mkdir','cat','help x','ls x','clear x','history 1','gui x','cat a b','task export 1 ../x','task export 1 .','task export 1 ..','task export 1 a/b','task export 1 '+ 'w'.repeat(32)])single('命令错误处理',q.split(' ')[0],term(q,invalid),'terminal')
for(const q of ['cd /不存在','cd 未知目录','进入目录 数据','打开文件夹 草稿','进入文件夹 文本','切换目录 资料','切换到目录 音乐','打开目录 home'])single('目录定位','不存在的目录',S(q,1,{match:'没有这个目录'}))
for(const q of ['当前目录','当前工作目录','当前路径','现在的目录','我现在在哪个目录','工作目录','所在目录','我在哪个目录','查看当前目录','请告诉我当前路径','显示当前工作目录','我想知道当前目录是什么','当前工作目录在哪里','现在的目录是什么','执行pwd','运行一下 pwd','帮我执行命令 pwd','请执行一下 pwd','回到根目录','返回根目录','进入根目录','返回上级目录','回到上一级','返回上一级','上一级目录','上级目录','上一级目录'])single('目录定位','查询或返回根路径',S(q,1,{exact:'/'}))
for(const q of ['当前目录下有哪些文件','列出当前目录下的文件','列出当前目录的文件','查看当前目录内容','查看目录内容','查看文件夹内容','看看目录里的文件','我想看所有文件','执行ls','执行 dir','运行 ls','当前目录下有什么'])single('文件枚举','枚举已知文件',S(q,1,{match:'夹'}))
for(const v of ['create','touch','mkdir','cat']){
 for(const n of ['.','..','../escape','/absolute','a/b','a:b','@','a|b','a*','a?b','x'.repeat(32),'汉'.repeat(11)]){
   single('路径与长度边界',v+' 拒绝非法叶名',term(v+' '+n,invalid),'terminal')
 }
}
for(const n of ['资料','work','x-2','计划_甲','x'.repeat(30)]){
 for(const [v,end] of [['新建一个文件夹叫',''],['帮我创建目录 ',''],['创建一个名为','的文件夹'],['mkdir ',''],['新建个文件夹 ',''],['建立目录 ','']]){
   const isTerm=v==='mkdir '
   single('目录确认','创建目录前核对目标',S(v+n+end,isTerm?8:1,{draft:'/'+n,review:true,match:'确认创建文件夹'}),isTerm?'terminal':'chat')
 }
}
for(const n of ['notes.txt','周一.md','a-2.csv','a_b','x'.repeat(31)]){
 for(const v of ['create ','touch ','新建文件 ','请帮我创建文件 ','create a file named ','make a new file called ']){
   const terminal=v==='create '||v==='touch '
   single('文件确认','创建前核对文件名',S(v+n,terminal?8:1,{draft:'/'+n,review:true,match:'确认创建文件$'}),terminal?'terminal':'chat')
 }
}
for(const q of ['创建一个文件夹','新建文件夹','请帮我建立目录','新建个目录','帮我建个文件夹'])single('目录确认','缺省目录名',S(q,1,{review:true,draft:'/新建文件夹'}))
for(const q of ['当前电量','电池','电量','本机电量','电池电量','查看充电状态','给电脑充电','充电状态','开始充电','停止充电'])single('能力边界','无电池接口',ask(q,'没有电池管理接口'))
for(const target of ['打开我的电脑','打开应用中心','打开任务管理器','打开文件管理器','打开终端','打开设置','打开回收站','打开工作台','清空回收站','切换输入法']){
 for(const neg of ['不要','别'])single('否定与副作用','阻止'+target,S(neg+target,1,{ime:false,trace:[],match:'未执行'}))
}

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
const network=[
 '网关','默认路由','网卡数量','以太网卡','网卡名称','网口','网卡驱动','有线连接','无线网络','网络连接状态','网络适配器名称','DHCP 租约','子网掩码','首选 DNS','DNS 服务器','域名解析','Wi-Fi','物理地址','MAC 地址','本机地址','局域网地址','IP 地址','IPv4 地址','IPv6 地址','公网 IP','网卡速率','上行带宽','下行带宽','下载速度','互联网连接状态','外网访问','网络配置','链路状态','网线连接状态','宽带地址'
].map(q=>[q,'未检测到|离线|无可用|没有网卡'])
const queries=[...network,...facts,
 ['当前输入法','英文'],['输入法切换键','Tab'],['终端切换快捷键','Ctrl.*T'],['新对话快捷键','Ctrl.*N'],['浏览上一轮对话的按键','Ctrl.*左'],['本地文件列表','夹'],['工作区文件数量','1 个'],['查看文件的快捷键','Ctrl.*F'],['终端列文件命令','ls'],['终端读文件命令','cat'],['创建文本文件的命令','create'],['文件写入确认键','Ctrl.*A'],['取消文件创建的快捷键','Ctrl.*X'],['同名文件处理规则','不覆盖'],
 ['后台任务数量','0 个任务'],['当前任务列表','0 个任务'],['终端列任务命令','tasks'],['回显任务提交语法','echo'],['待审批任务提交方式','approve'],['任务详情查询命令','task show'],['批准任务的快捷键','Ctrl.*A'],['取消任务的快捷键','Ctrl.*X'],['任务导出快捷键','Ctrl.*E'],['已安装应用包数','2 个'],['已安装应用包名称','alpha.*beta'],['应用中心快捷键','Ctrl.*P'],['终端列应用指令','apps'],['alpha应用包安装状态','alpha'],['beta应用包安装状态','beta'],['回收站记录数','条'],['回收站记录类型','记录']
]
const prefix=['现在我需要核实一下','请直接告诉我这台 AIOS 的','帮我看一下本机的','我在整理使用记录，能查到以下信息吗，','查看一下','本机目前的']
const queryGroup=i=>i<network.length?'网络和连接':i<network.length+19?'硬件与固件':i<network.length+26?'宿主机隔离':i<network.length+35?'推理与缓存':'操作说明和状态'
for(const pre of prefix)for(const [i,[key,re]] of queries.entries()){
 if(rows.length>=800)break
 single(queryGroup(i),key,ask(pre+key+'？',re))
}
assert.equal(rows.length,800)
function emit(num,inputs,kind,start){
 const signatures=new Set()
 const cases=inputs.map((r,i)=>{
   const sig=r.steps.map(s=>norm(s.q)).join('\n')
   assert(!signatures.has(sig),r.q)
   signatures.add(sig)
   for(const s of r.steps){
     assert(s.q&&Buffer.byteLength(s.q)<=128&&!/[\r\n]/.test(s.q))
     if(s.want.match)new RegExp(s.want.match)
   }
   return {id:start+i,kind,...r}
 })
 const file=path.join(dir,'holdout-'+num+'.json')
 const data=JSON.stringify({version:1,mode:'matrix',notes:'按真实入口分别设置前置状态。单步按不同输入计数，含同意图不同表达，鼠标坐标基于 1024×768。多步按整条链计分。',cases},null,2)+'\n'
 if(fs.existsSync(file))assert.equal(fs.readFileSync(file,'utf8').trimEnd(),data.trimEnd(),'frozen set has changed')
 else fs.writeFileSync(file,data,{flag:'wx'})
 console.log(num,inputs.length,inputs.reduce((n,c)=>n+c.steps.length,0),Object.fromEntries([...new Set(inputs.map(r=>r.group))].map(g=>[g,inputs.filter(r=>r.group===g).length])))
}
emit('005',rows,'单步入口测试',2001)
// Cross-entry operations use the same editor, task commands, pointer and key paths.
const ic=i=>clicked(i,icon(i)),bar=i=>clicked(i,dock(i))
const closeMouse=i=>S(click(958,85),0,{closed:i})
const root=S('pwd',1,{exact:'/'})
const exit=p=>S('gui',p,{terminalVisible:false})
const run=(q,m)=>term(q,m)
const tkey=S('@t',8,{terminalVisible:true})
const cmdApps=run('apps list','alpha.*beta')
const cmdTasks=run('task list','暂无任务|#')
const kfiles=S('@f',3,{trace:[3]})
const kapps=S('@p',6,{trace:[6]})
const english=ask('当前输入法','英文')
const prev=S('@back',1,{})
for(let i=1;i<=7;i++){
 for(let j=1;j<=7;j++){
  if(i===j)continue
  many('桌面到任务栏','图标进入后从任务栏换应用',[ic(i),bar(j),closeMouse(j),bar(i),bar(0)],'desktop')
  many('窗口焦点与分屏','两个窗口分屏后交换焦点',[
   bar(i),S(click(841,88),i===1?2:1,{split:i}),bar(j),
   S(click(836,220),i,{split:j}),S('关闭当前窗口',j,{closed:i,split:0})])
 }
 many('标题栏','按钮最大化和还原',[ic(i),S(click(921,88),i,{maximized:true}),S(click(921,88),i,{maximized:false}),closeMouse(i)],'desktop')
 many('标题栏','最小化不关闭',[ic(i),S(click(879,90),0,{opened:i}),bar(i),closeMouse(i)],'desktop')
 many('标题栏','桌面隐藏后快捷键切换',[bar(i),bar(0),kapps,kfiles,bar(i)])
 many('设置与输入','状态栏切换到中文后返回英文',[ic(i),S(click(820,28),i,{ime:true}),S('@tab',i,{ime:false}),english],'desktop')
 many('设置与输入','设置页切换与查询',[op(i),bar(7),S(click(387,218),7,{ime:true}),S('@space',7,{ime:false}),english])
 many('应用中心和服务','查看两个安装包和已注册工具',[ic(i),kapps,ask('已安装应用包名称','alpha.*beta'),ask('已加载的工具列表','apps_list'),bar(i)],'desktop')
 many('任务审批保护','未选任务不可直接批准、取消、导出',[op(i),S('@a',i,{match:'请先选择'}),S('@x',i,{match:'请先选择'}),S('@e',i,{match:'请先选择'}),bar(4)])
 many('窗口到终端','命令查询后返回同一个应用',[bar(i),bar(8),cmdApps,cmdTasks,exit(i)])
 many('窗口到终端','会话内切换和命令清屏',[op(i),tkey,run('pwd','^/$'),run('clear','^$'),exit(i)])
 many('终端窗口','进入全屏、还原、退回上一窗口',[op(i),tkey,term('最大化窗口',undefined,{terminalMax:true}),term('还原窗口',undefined,{terminalMax:false}),exit(i)])
}
for(let i=0;i<queries.length;i++){
 const [q,m]=queries[i]
 const a=i%7+1,b=(i+2)%7+1
 const status=ask(q,m)
 const seq=[
  [ic(a),status,bar(b),status,bar(0)],
  [bar(a),tkey,i%2?cmdApps:cmdTasks,exit(a),status],
  [status,kfiles,kapps,op(b),status],
  [ic(a),bar(0),ic(b),status,bar(a)]
 ][i%4]
 many('跨入口 · '+queryGroup(i),q,seq,'desktop')
}
for(const [q,match] of [
 ['task show 0',invalid],['task approve 0',invalid],['task cancel 0',invalid],['task export 0 b.txt',invalid],
 ['task show 1000',invalid],['task approve 1000',invalid],['task cancel 1000',invalid],['task export 1000 note.txt',invalid],
 ['cat ..',invalid],['touch /bad',invalid],['mkdir ../bad',invalid],['create ..',invalid],
 ['ls','夹'],['dir','夹'],['files','夹'],['pwd','^/$'],['cat 夹','空文件'],['cd /','^/$'],
 ['task','暂无任务'],['tasks list','暂无任务'],['apps','alpha.*beta'],['apps list','alpha.*beta'],
 ['task run',invalid],['help x',invalid],['history x',invalid],['gui x',invalid]
]){
 many('终端恢复和帮助','帮助后执行 '+q,[term('help',undefined,{help:true}),term(q,match,{help:false}),run('pwd','^/$'),exit(1),kfiles],'terminal')
}
for(let i=0;i<16;i++){
 const n=['z.csv','表格','plan_2','test.txt','草稿.md','report','demo','ok.a'][i%8], folder=i>=8
 const create=folder?'mkdir '+n:'create '+n+' test'
 const confirm=folder?'目录撤销':'文件撤销'
 const reject=i%2?click(421,459):'@x'
 many('审批框与文件读回',confirm,[bar(3),S(create,3,{review:true,draft:'/'+n}),S(reject,3,{match:'取消'}),S(folder?'cd '+n:'cat '+n,1,{match:folder?'没有这个目录':'没有这个文件'}),S('ls',1,{exclude:n,match:'夹'})])
}
for(let i=0;i<7;i++){
 const name=names[i+1]
 many('对话历史与状态','用历史键核对原提问',[op(i+1),ask('内存总量','3071'),S('@back',1,{exact:'打开'+name}),S('@next',1,{exact:'内存总量'}),S('@n',1,{exact:''})])
 many('对话历史与状态','通过新对话按钮清空历史',[op(i+1),ask('CPU架构','64'),S(click(768,88),1,{exact:''}),S('@back',1,{exact:''}),root])
}
for(let i=0;i<7;i++){
 const j=i+1
 many('回收站和设置','清空后从窗口回到会话',[ic(j),bar(5),S(click(314,283),5,{recycled:0}),ask('回收站记录数','0 条'),bar(j)],'desktop')
}
const drafts=[
 ['mkdir inbox','inbox'],['create m.txt alpha','m.txt'],['新建文件 报告','报告'],['创建一个文件夹叫项目','项目'],
 ['create a file named todo','todo'],['touch zero','zero']
]
for(const [q,n] of drafts){
 const folder=q.includes('文件夹')||q.startsWith('mkdir')
 many('鼠标确认与落盘','确认并查证 '+n,[S(q,1,{draft:'/'+n,review:true}),S(click(592,460),1,{match:'已创建'}),S('ls',1,{match:n+(folder?'/':'')}),S(folder?'cd '+n:'cat '+n,1,{match:folder?'/'+n:n==='m.txt'?'alpha':'空文件'}),S('cd /',1,{exact:'/'})])
}
many('目录交叉验证','子目录新建文件并读回',[S('cd inbox',1,{exact:'/inbox'}),S('create in.txt inside',1,{review:true,draft:'/inbox/in.txt'}),S('@a',1,{match:'已创建'}),S('cat in.txt',1,{exact:'inside'}),S('cd /',1,{exact:'/'})])
many('目录交叉验证','父目录隔离和目录切换',[S('cat in.txt',1,{match:'没有这个文件'}),S('进入文件夹inbox',1,{exact:'/inbox'}),tkey,run('cat in.txt','inside'),run('cd /','^/$')])
for(const dest of ['inbox','项目']){
 for(const area of ['chat','terminal']){
  const t=area==='terminal'?8:1
  many('目录交叉验证','跨工作区入口查询 '+dest,[S((t===1?'进入目录 ':'cd ')+dest,t,{exact:'/'+dest}),S(t===1?'查看当前目录':'pwd',t,{exact:'/'+dest}),S('ls',t,{match:dest==='inbox'?'in.txt':'还没有文件'}),S('cd ..',t,{exact:'/'})],area)
 }
}
for(const [q,match,key,re] of [['approve:audit','批准执行','x','取消'],['approve:review','批准执行','a','完成|通过'],['echo:export','已完成','e','导出']]){
 many('真实任务与审批',q,[S(q,1,{match}),S('@'+key,1,{match:re}),bar(4),bar(8),term('tasks','已取消|已完成')])
}
for(let i=1;matrix.length<400;i++){
 const a=(i-1)%7+1,b=i%7+1
 const [q,re]=queries[i]
 many('工作台和系统查询','连续打开窗口与只读操作',[
    S('打开'+names[a]+'、'+names[b],b,{trace:[a,b]}),ask(q,re),tkey,
    run(i%2?'apps':'tasks',i%2?'alpha.*beta':'#|暂无任务'),exit(1)])
}
assert.equal(matrix.length,400)
emit('006',matrix,'跨入口组合场景',2801)