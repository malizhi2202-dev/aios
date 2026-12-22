// Fixed pool, first shuffle only. No resampling based on model output.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const dir=path.resolve(__dirname,'../..');
const clean=s=>s.normalize('NFKC').toLowerCase().replace(/[\p{P}\p{Z}\s]/gu,'');
const seen=new Set();
for(const f of fs.readdirSync(dir).filter(s=>s.endsWith('.tsv')))
 for(const l of fs.readFileSync(path.join(dir,f),'utf8').trim().split(/\r?\n/).slice(1))seen.add(clean(l.split('\t').at(-1)));
const rows=`地理 8 赤道把地球分成哪两个半球？
音乐 8 标准小提琴有几根弦？
英文 8 Which season follows winter in Canada?
时间 8 一刻钟加半小时共几分钟？
科学 8 铁生锈通常属于物理变化还是化学变化？
编程 8 二进制数 1010 等于十进制多少？
语言 8 “春风又绿江南岸”中的绿作什么词性？
生活 8 米尺上的一厘米含几毫米？
语言 10 “鸦雀无声”通常形容环境怎样？
英文 10 Give the past tense of the verb “bring”.
数学 10 直角三角形的两个锐角之和是多少度？
天文 10 看太阳东升西落，主要反映了地球哪种运动？
工具 10 量纸张厚度时，游标卡尺和卷尺哪个更合适？
自然 10 毛毛虫变成蝴蝶之前通常要经历什么阶段？
推理 10 书柜从左数第四格，从右数第六格，总共几格？
口语 10 我买了打折票，原价五十，八折，能少花多少钱呀？
编程 16 请写出把两个字符串 s 和 t 拼接起来的 Python 表达式。
生活 16 砧板下面为什么要垫一块拧干的湿毛巾？
烹饪 16 为什么刚出锅的面包切开后里面容易发黏？简答。
口语 16 快递员到了我不在，帮我写条短信，让他交给门房。
英文 16 Ask a hotel receptionist for an extra blanket in one polite sentence.
文案 16 给一个只能借用不能带走的共享雨伞架写一句提示。
科学 16 为什么人滑冰时比穿着普通鞋在水泥地上容易滑行？
推理 16 一根木棍锯成六段，每次只锯一处，要锯几次？解释一下。
园艺 20 我的薄荷盆栽放在窗台上，总是朝玻璃那边歪。要怎么让它长得匀一点？
语言 20 把“我明天或许大概会迟到”改成一句保留不确定语气又不重复的自然表达。
技术 20 同一份文档导出 PDF 后，别人电脑上看到的排版会更稳定。请解释一个主要原因。
英文 20 Write a two-sentence apology for missing a morning train and arriving late at a workshop.
整理 20 搬家前我想给一堆外观很像的充电线贴标签。每张标签最值得写哪三种信息？
设计 20 咖啡馆打算把工作日菜单缩成一张纸。怎样让第一次来的人快速找到不含咖啡因的饮品？
写作 20 描写一次深夜停电后突然看见漫天星星的场景，限一句话，不要直接写“很美”。
推理 20 有甲乙丙三盏灯，每次可以按开关改变其中一盏。开始全灭，全部打开最少要按几次？为什么？`.split('\n');
let seed=952661;
for(let n=rows.length;n>1;n--){
 seed=(Math.imul(seed,1664525)+1013904223)>>>0;
 const j=seed%n;[rows[j],rows[n-1]]=[rows[n-1],rows[j]];
}
rows.push('策划 128 一家小型博物馆想举办一次面向青少年的周末化石拓印活动。请写一份志愿者培训材料，分别介绍签到分组、材料分发、示范、现场指导和回收整理五个环节。每个环节至少六十字。',
 '流程 256 有一批上世纪的旧明信片要做成数字档案供家人查阅。请为没有档案经验的家庭成员编写操作手册，依次说明整理顺序、编号规则、拍摄光线、正反面对照、姓名地点录入、文件备份、最终抽查七部分。每部分至少一百字并举实例。');
assert.equal(rows.length,34);
const header='#v3\tq8-952661\tbatch,id,workspace,limit,style,scene,prompt\n';
const lines=rows.map((line,i)=>{
 const [,scene,max,q]=line.match(/^(\S+) (\d+) (.+)$/);
 assert(!seen.has(clean(q)),q);seen.add(clean(q));
 return [i,i,i%4===3?2:1,max,+max<=8?'short':+max<=12?'medium':'long',scene,q].join('\t')+'\n';
});
fs.writeFileSync(path.join(dir,'0095-split.tsv'),header+lines.join(''),{flag:'wx'});
fs.writeFileSync(path.join(__dirname,'short.tsv'),header+lines.slice(0,32).join(''),{flag:'wx'});
