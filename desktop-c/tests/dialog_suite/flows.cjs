// Every case specifies the observed state after each individual action.
const names=['桌面','工作台','我的电脑','资源管理器','任务管理器','回收站','应用中心','系统设置']
const panels=['Desktop','Chat','Computer','Files','Tasks','Recycle','Apps','Settings']
const rows=[]
let id=1000
function scenario(group,title,steps){
  id++
  steps.forEach(([q,want],i)=>rows.push({id,group,title,step:i+1,q,want,cont:i>0}))
}
const open=(i,verb='打开')=>[verb+names[i],{panel:panels[i],trace:[i]}]
const key=(ch,panel,rest={})=>['@'+ch,{panel,...rest}]
const app=['apps',{panel:'Terminal',match:'2 apps.*alpha.*beta'}]
const tasks=['tasks',{panel:'Terminal',match:'暂无任务|#\\d+'}]
const ls=['ls',{panel:'Terminal',match:'还没有文件|\\.txt|\\.md|\\.csv|\\.log'}]
const term=key('t','Terminal'), home=key('n','Chat'), files=key('f','Files'), apps=key('p','Apps')
const dismiss=key('esc','Desktop')
const labels=['清点工作区','核对设备','查看已装程序','检查运行情况','查看历史记录','检查输入偏好']
let triples=[]
for(let a=2;a<=7;a++)for(let b=2;b<=7;b++)for(let c=2;c<=7;c++)
 if(a!==b&&b!==c&&a!==c)triples.push([a,b,c])
const fileset=[['qa1.txt','peach'],['qa2.md','blue'],['qa3.csv','x,y'],['qa4.log','run4']]
for(let i=0;i<20;i++){
 const [a,b,c]=triples[i*7%120], x=i%4, [file,body]=fileset[x]
 const route=[a,b,c].map(n=>names[n]).join(' → ')
 scenario('跨面板切换',route+'，退回桌面再进工作台',[
  open(a),open(b,'请打开'),open(c,'帮我打开'),dismiss,open(1)])
 scenario('重复操作与缓存',route+'，重复打开第一和第二个窗口',[
  open(a),open(b),open(a),open(c),open(b)])
 const compound=[
  '先打开'+names[a]+'，再打开'+names[b]+'，最后打开'+names[c],
  '依次打开'+names[a]+'、'+names[b]+'和'+names[c]+'，停在最后一个。',
  '请打开'+names[a]+'，随后进入'+names[b]+'，最后切到'+names[c]+'。',
  '我要检查三个窗口，按顺序打开：'+route+'。'
 ][x]
 scenario('单句多动作',route+'，核对真实打开顺序，再回工作台',[
  home,[compound,{panel:panels[c],trace:[a,b,c]}],files,apps,home])
 scenario('对话历史回看',route+'，前翻两轮再后翻一轮',[
  open(a),open(b),open(c),open(1),key('back','Chat',{exact:'打开'+names[c]}),
  key('back','Chat',{exact:'打开'+names[b]}),key('next','Chat',{exact:'打开'+names[c]}),home])
 scenario('输入法和焦点',names[a]+'与'+names[b]+'之间切换并检查输入法，最后进入'+names[c],[
  open(a),key(i%2?'tab':'space',panels[a],{ime:true}),open(b),
  key(i%2?'space':'tab',panels[b],{ime:false}),open(c),[i%2?'@p':'@f',{panel:i%2?'Apps':'Files',ime:false}],home])
 const cmd=[app,tasks,ls,['apps list',app[1]],['task list',tasks[1]]]
 const left=cmd[Math.floor(i/4)],right=cmd.filter(t=>t!==left)[x]
 scenario('终端跨应用',left[0]+' 后核对 '+right[0]+'，回看命令并返回图形界面',[
  term,left,right,['history',{panel:'Terminal',match:right[0]+'.*'+left[0]}],
  ['clear',{panel:'Terminal',exact:''}],['gui',{panel:'Chat'}],apps])
 const invalid=['task show 0','task show','task cancel bad','task approve x','task export','task export 1 bad/name',
 'task export 1 ..','task export 1 .','task export 1 a/b','task export x good.txt',
 'task show abc','task cancel','task approve','task export 0 ok.txt','task show -1','task approve 0',
 'task cancel 0','task export 1','task run','task show 999999999999999999999999'][i]
 scenario('任务参数错误恢复','查询任务，检测错误命令 '+invalid+'，确认可继续使用',[
  term,tasks,[invalid,{panel:'Terminal',match:'编号|参数|文件名|未识别|无效|任务不存在|找不到|失败|不可用|没有'}],app,tasks,['gui',{panel:'Chat'}]])
 const stem='reject'+i+['.txt','.md','.csv','.log','.txt'][i%5]
 const draft=['create '+stem+' no-write','新建文件 '+stem,'请帮我创建文件 '+stem,'make a file called '+stem,'touch '+stem][i%5]
 scenario('文件取消与查证',draft+'，放弃后确认没有落盘',[
  [draft,{review:true}],key(i%2?'esc':'x','Chat',{review:false,match:'取消'}),term,
  ['cat '+stem,{panel:'Terminal',match:'没有这个文件'}],['ls',{panel:'Terminal',exclude:stem}],['gui',{panel:'Chat'}]])
 const content=i<4?body:'override-'+i
 scenario('文件写入与防覆盖',(i<4?'新建':'不得覆盖')+' '+file+'，输入 '+content+'，回读验证并查目录',[
  ['create '+file+' '+content,{review:true}],key('a','Chat',{review:false,match:i<4?'已创建':'已存在|保留原内容'}),
  term,['cat '+file,{exact:body,panel:'Terminal'}],['ls',{match:file,panel:'Terminal'}],['gui',{panel:'Chat'}],files])
 const query=['查看任务列表','列出已安装应用','查看我的电脑','查询资源管理器','当前回收站有几条记录'][i%5]
 const fact=['任务管理器|没有.*任务|个任务','alpha.*beta','8核','qa1.txt','条'][i%5]
 const inspect=[files,apps,open(2),open(4)][Math.floor(i/5)]
 scenario('窗口与终端交叉核验',query+'，切换 '+inspect[0]+'，用终端复核后再查询',[
  [query,{panel:'Chat',match:fact}],inspect,term,[tasks,app,ls,ls,app][i%5],
  ['gui',{panel:inspect[1].panel}],home,[query,{panel:'Chat',match:fact}]])
}
if(id!==1200||new Set(rows.filter(r=>r.step===1).map(r=>r.title)).size!==200)throw Error('scenario count')
module.exports=rows
