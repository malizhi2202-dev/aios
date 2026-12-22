// Fixed pool, first shuffle only. No resampling based on model output.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const dir=path.resolve(__dirname,'../..');
const clean=s=>s.normalize('NFKC').toLowerCase().replace(/[\p{P}\p{Z}\s]/gu,'');
const seen=new Set();
for(const f of fs.readdirSync(dir).filter(s=>s.endsWith('.tsv')))
 for(const l of fs.readFileSync(path.join(dir,f),'utf8').trim().split(/\r?\n/).slice(1))seen.add(clean(l.split('\t').at(-1)));
const rows=`翻译 8 Translate “燕子低飞” into English.
地理 8 四川和青海交界的山脉举一个。
数学 8 七只蜗牛两两击掌，共几次？
校对 8 纠正这个成语里的错字：按步就班。
代码 8 Which Python builtin pairs two iterables?
天文 8 天王星和海王星哪个更靠近太阳？
口语 8 哎，咱这电脑上撤销上一步按啥？
诗词 8 补下一句：山随平野尽。
物理 8 光从空气斜射入玻璃，靠近法线吗？
分类 8 Which is a brass instrument, viola or tuba?
颜色 8 画水粉时用黄色混一点蓝会偏向什么色？
计时 8 早班五点四十开始，持续九十五分钟，几点散？
语法 8 Give the past participle of freeze.
文本 8 从“仓库在南门，库管叫小周”中只摘出地点。
生活 8 铜锅导热好还是木勺导热好？
排序 8 按从慢到快只排这仨：自行车、蜗牛、动车。
园艺 16 我在阳台种了几盆香菜，怎么判断盆底排水是否顺畅？
改写 16 把“怎么又漏填了”改成一句给新同事的礼貌提醒。
网络 16 用一句话说明浏览器中无痕窗口能隐藏什么。
编程 16 What does slicing a list with [::2] do?
音乐 16 节拍器上的六十和一百二十代表什么呀？
物理 16 刚开锅时锅盖上为什么会往下滴水？
沟通 16 请给去图书馆还绘本的志愿者拟一个简洁的微信群标题。
生活 16 纸箱开口容易割手，回收前怎么把它折平？
说明 16 Describe the purpose of a camera tripod to a child.
表格 16 我有十二行出库量，在表格 C2 到 C13，求最高值怎么写？
语言 16 把“靠窗的那两个座位已经预订了”翻成地道的英文。
创意 16 给一支每周去海边捡塑料瓶的队伍起两个队名。
排障 32 录音播放时只有左耳能听到声音。先不换任何设备，按优先顺序给我两个可以在电脑里做的检查。
办公 32 我是读书会召集人。原定周五晚上的活动因为场地施工改到周日上午，地点不变。请帮我写一条群公告，提醒大家回复能不能到场。
科学 32 Explain in two short sentences why a metal chair and a cloth cushion feel different in the same room.
规划 32 我和朋友打算周末去旧书市场摆摊。我们有折叠桌和三箱不同价位的书，怎样安排桌面能让买家快速看懂价钱？`.split('\n');
let seed=903517;
for(let n=rows.length;n>1;n--){
 seed=(Math.imul(seed,1664525)+1013904223)>>>0;
 const j=seed%n;[rows[j],rows[n-1]]=[rows[n-1],rows[j]];
}
function make(data){
 return '#v3\tq8-903517\tbatch,id,workspace,limit,style,scene,prompt\n'+data.map((line,i)=>{
 const [,scene,max,q]=line.match(/^(\S+) (\d+) (.+)$/);
 assert(!seen.has(clean(q)),q);seen.add(clean(q));
 return [i,i,1,max,+max<=8?'short':+max<=16?'medium':'long',scene,q].join('\t');
 }).join('\n')+'\n';
}
const main=make(rows),long=make(['设计 256 社区想用一间闲置教室办小型修理工坊，居民可以带来坏掉的玩具和日用品。请写一份试运行四周的方案，分别说明场地分区、志愿者分工、工具借还、如何记录修理成果和活动反馈，最后列出两条决定是否长期举办的指标。']);
fs.writeFileSync(path.join(dir,'0090-q8.tsv'),main,{flag:'wx'});
fs.writeFileSync(path.join(__dirname,'long.tsv'),long,{flag:'wx'});
