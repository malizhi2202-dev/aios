const fs=require('fs'),assert=require('node:assert/strict')
process.chdir(__dirname)
const q8='全 Q8',q4='早期全 Q4',mix='长短混合',long='独立长答'
function extract(){
const root='../inference-sets/records/', dirs=fs.readdirSync(root)
const folder=n=>{const f=dirs.find(x=>x.startsWith(String(n).padStart(4,'0')+'-'));assert(f);return root+f+'/'}
const file=(n,f='README.md')=>fs.readFileSync(folder(n)+f,'utf8')
const table=(n,re,f)=>file(n,f).split(/\r?\n/).filter(l=>re.test(l)).map(l=>l.split('|').map(v=>v.trim()))
const col=(n,c)=>table(n,/^\| *\d+ *\|/).slice(0,5).map(x=>Number(x[c].split('→').pop()))
const d=require('../progress-20261228-2337/curve.json'), ws=d.ws
const z=JSON.parse(file(480,'results.json')).results
assert.deepEqual(z.map(x=>x.w),ws)
const comp=[z.map(x=>x.original.tps),z.map(x=>x.fixed.stats.tps),z.map(x=>x.fresh.stats.tps),d.rows.at(-1).speed]
assert.equal(d.rows.at(-1).id,'0448')
assert.equal(d.rows.at(-1).p,4)
const rows=[],put=(id,title,speed,group)=>rows.push({id:String(id).padStart(4,'0'),title,speed,group})
const resident=table(206,/^\|q4\|\d+\|\d+→/,'RESULTS.md')
for(const [n,v] of [[144,'5.8075'],[145,'6.1400'],[167,'8.42'],[174,'8.54'],[247,'18.58']]) assert(file(n).includes(v))
put(144,'跨步状态常驻、FP16 KV、完整自回归',[5.8075],q8)
put(145,'合并上传与热点计算重叠',[6.14],q8)
put(150,'批处理、公共前缀与异步供给',col(150,3),q8)
for(const [c,g] of [[2,q8],[3,'Q8 + Q4'],[4,q4]])put(155,'三精度对照',col(155,c),g)
for(const [c,g] of [[2,q8],[3,'Q8 + Q4'],[4,q4]])put(160,'同批缓存保护',col(160,c),g)
put(167,'复用与并行投影组合',[8.42],q8)
put(174,'单路长答 · 仅路由',[8.54],q8)
for(const [tag,g] of [['q8',q8],['mix','Q8 + Q4']])put(206,'按显存预算扩展常驻 · B',table(206,/^\|(q8|mix)\|\d+\|\d+→/,'RESULTS.md').filter(x=>x[1]===tag).map(x=>+x[5]),g)
put(206,'按显存预算扩展常驻 · B',resident.map(x=>+x[5]),q4)
put(247,'并行投影与累计频率复用 · 原题',[18.58],q4)
put(250,'精度实验原版',table(250,/^\|\d+\|原版/,'RESULTS.md').slice(0,5).map(x=>+x[4]),q4)
for(const r of d.rows)put(r.id,r.title+' · 配置 '+r.p,r.speed,r.long?long:mix)
put(480,'0448 配置 4 · 0374 原批次',comp[1],'历史重放')
put(480,'0448 配置 4 · 16 旧 + 4 新',comp[2],mix)
const gains=[
[153,'注意力按阶段提交',[null,null,null,70.53,74.78]],
[160,'同批缓存保护 · Q4',table(160,/^\| \d+ \| q4 /,'tables.md').map(x=>parseFloat(x[5]))],
[167,'投影并行与复用 · Q8',[37.91,null,null,null,null]],
[206,'按显存预算扩展常驻 · Q4',resident.map(x=>parseFloat(x[7]))],
[247,'并行投影与频率复用 · 原题',[9.05,null,null,null,null]],
[275,'并发读取权重与复用静态参数',table(275,/^\|\d+\|/).slice(0,5).map(x=>parseFloat(x[4]))],
...d.pairs.map(p=>[p.id,p.title,p.gains])
].map(([n,title,gains])=>({id:String(n).padStart(4,'0'),title,gains}))
const sources=Object.fromEntries([...rows,...gains].map(({id})=>[id,folder(id)+'README.md']))
return {ws,d,rows,comp,gains,sources}
}
const refresh=process.argv.includes('--refresh')
const input=refresh?extract():require('./snapshot.json')
const {ws,d,rows,comp,gains,sources}=input
assert.deepEqual(ws,[1,2,4,8,16])
assert.equal(rows.length,47)
assert.equal(gains.length,20)
for(const r of rows)assert([1,5].includes(r.speed.length)&&r.speed.every(x=>x>0&&isFinite(x)),JSON.stringify(r))
for(const r of gains)assert(r.gains.length===5&&r.gains.every(x=>x===null||Number.isFinite(x)))
for(const p of d.pairs)p.gains.forEach((v,i)=>assert(Math.abs(v-100*(p.after[i]/p.before[i]-1))<1e-5))
const main=[144,145,150,155,160,167,174,206,247,250,259,262,275,285,296,312,318,328,347,359,374,398,415,419,448,480].map(n=>rows.find(x=>+x.id===n&&(n!==206||x.group===q4)&&x.group!=='历史重放'))
const panels=d.rows.concat({id:'0480',stamp:'23:57',date:'2026-12-28',long:false,speed:comp[2]})
const write=(f,s)=>fs.writeFileSync(f,s+'\n')
if(refresh)write('snapshot.json',JSON.stringify(input,null,2))
write('history.json',JSON.stringify({ws,main,early:[q8,'Q8 + Q4',q4].map(g=>rows.filter(x=>x.group===g&&['0150','0155','0160','0206'].includes(x.id))),rows:panels,comp,gains},null,2))
const render=a=>ws.map((_,i)=>a[i]==null?'—':a[i].toFixed(2))
const link=id=>id
const lines=rows.map(r=>[r.id,r.group,r.title,...render(r.speed),sources[r.id]])
write('speeds.csv','\ufeff'+[['实验','负载或精度','方案',...ws.map(x=>x+'路'),'来源'],...lines].map(a=>a.map(x=>'"'+x.replaceAll('"','""')+'"').join(',')).join('\n'))
const header='|实验|分组|方案|1 路|2 路|4 路|8 路|16 路|\n|---|---|---|---:|---:|---:|---:|---:|'
write('README.md',`# AIOS GPU-First V2 · 35B 解码历史
[全尺寸图](history.png) · [速度表](speeds.csv) · [分档数据](history.json) · [输入快照](snapshot.json)

![历史图](preview.png)

## 读图方法

- 2026 年 12 月 24 日至 28 日，按里程碑选点，横轴等距。0144 是首个完整生成锚点。顶图中 Q8、早期 Q4、混合请求和独立长答分线。不同精度、题目、长度和批次只展示历史水平，不能直接计算算法增益。
- 0259 至 0448 沿用原图的筛选方法。每轮按五档几何平均选出同一配置，按完成时间排列，编号可能倒序。前期部分 16 路拆组执行。多路为合计解码 token/s，不含首次加载和预填充。
- 0480 仅运行 0448 配置 4。0374 历史批次的 160 份输出和路由一致，跨轮速度变化为 ${comp[1].map((v,i)=>'+'+((v/comp[0][i]-1)*100).toFixed(2)+'%').join(' / ')}。混排加入 4 道新题，8、16 路含额外四题尾批。旧题评分 7/12，新题 4/4。
- 下表中的百分比来自各自的同轮对照。组合可能重叠，不能相加或连乘。空格用破折号表示该比较未列此档。历史汇总不改变默认配置。

## 分档变化

${header}
${gains.map(r=>'|'+[link(r.id),d.rows.find(x=>x.id===r.id)?.long?long:+r.id>=259?mix:'早期',r.title,...render(r.gains).map(x=>x==='—'?x:x+'%')].join('|')+'|').join('\n')}

## 速度与原始记录

${header}
${lines.map(([id,...a])=>'|'+[link(id),...a.slice(0,-1)].join('|')+'|').join('\n')}

在此目录依次运行 \`node build.cjs\` 和 \`pwsh -NoProfile -File draw.ps1\` 重建图表。默认使用本目录的输入快照，无需模型或本地实验目录。早期单档锚点按报告摘录，后期使用 0259 至 0448 的 105 套配置及 0480 汇总。CSV 来源列记录原工作区的归档路径。具备完整实验归档时可用 node build.cjs --refresh 更新快照。`)
console.log(rows.length,gains.length,main.map(r=>r.speed[0].toFixed(1)))
