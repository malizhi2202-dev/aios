// Fixed pool, first shuffle only. No resampling based on model output.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const dir=path.resolve(__dirname,'../..');
const clean=s=>s.normalize('NFKC').toLowerCase().replace(/[\p{P}\p{Z}\s]/gu,'');
const seen=new Set();
for(const f of fs.readdirSync(dir).filter(s=>s.endsWith('.tsv')))
 for(const l of fs.readFileSync(path.join(dir,f),'utf8').trim().split(/\r?\n/).slice(1))seen.add(clean(l.split('\t').at(-1)));
const rows=`生活 8 一双手套加三双手套共有几只？
自然 8 竹子是草本还是木本植物？
物理 8 没有介质时声音能传播吗？
语言 8 写出“晴朗”的一个近义词。
数学 8 把分数七分之二乘以十四，结果是多少？
编程 8 Python 里 len('ab c') 返回多少？
英文 8 Which planet is known for its prominent rings?
常识 8 地图上的字母 N 通常指哪个方向？
生活 10 如果周日是六月一号，六月五号是星期几？
语言 10 用一个成语形容读书速度非常快。
自然 10 蜜蜂采蜜时顺便帮助花完成什么过程？
数学 10 长方形长九厘米宽五厘米，周长是多少？
英文 10 Translate 'turn the page' into Chinese.
编程 10 在命令行里，git status 用来查看什么？
科学 12 钟摆摆动时动能在哪个位置最大？
推理 12 蓝杯比黄杯高，黄杯比白杯高，哪个最矮？
家居 16 毛巾洗完没有晾开，为什么容易有怪味？用一句话解释。
写作 16 给社区旧物交换活动起个不超过十个字的标题。
编程 16 为什么遍历数组时要避免越界？请简短回答。
英文 16 In one sentence, why does a bicycle need brakes?
数学 16 书架每层放十八本书，七十五本书最少要几层？列出算式。
生活 16 一张纸对折三次再完全展开，最多有多少块等大的长方形？
语言 16 把“请勿倚靠玻璃门”改写成更亲切的提示。
推理 16 从一楼走到四楼花了九十秒，匀速走到五楼共用多久？
写作 20 给夜晚的山间小路写一句描写，里面要有松树和月亮。
技术 20 我准备把几百张照片从手机复制到电脑。怎样快速确认有没有漏掉文件？
科学 20 一杯冰柠檬水外壁上出现一层小水珠。用一句话告诉小朋友这是怎么回事。
英文 20 Write a short note asking a neighbor to water my basil while I am away.
生活 20 我想把画挂在墙上但不想钻孔。给出两种适合轻质相框的办法。
编程 20 用一句话告诉刚学编程的人，为什么把频繁使用的计算结果放进缓存会加快程序。
推理 20 一个盒子只装红蓝两色的球，摸出的球不放回。至少摸几个才能保证有两个同色？说一下理由。
写作 20 书店准备延迟一小时开门，原来九点开门。给等候的读者写一句含具体时间的通知。`.split('\n');
let seed=932617;
for(let n=rows.length;n>1;n--){
 seed=(Math.imul(seed,1664525)+1013904223)>>>0;
 const j=seed%n;[rows[j],rows[n-1]]=[rows[n-1],rows[j]];
}
function make(data){
 return '#v3\tq8-932617\tbatch,id,workspace,limit,style,scene,prompt\n'+data.map((line,i)=>{
 const [,scene,max,q]=line.match(/^(\S+) (\d+) (.+)$/);
 assert(!seen.has(clean(q)),q);seen.add(clean(q));
 return [i,i,1,max,+max<=8?'short':+max<=12?'medium':'long',scene,q].join('\t');
 }).join('\n')+'\n';
}
fs.writeFileSync(path.join(dir,'0093-experts.tsv'),make(rows),{flag:'wx'});
