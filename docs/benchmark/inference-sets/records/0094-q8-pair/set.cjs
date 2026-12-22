// Fixed pool, first shuffle only. No resampling based on model output.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const dir=path.resolve(__dirname,'../..');
const clean=s=>s.normalize('NFKC').toLowerCase().replace(/[\p{P}\p{Z}\s]/gu,'');
const seen=new Set();
for(const f of fs.readdirSync(dir).filter(s=>s.endsWith('.tsv')))
 for(const l of fs.readFileSync(path.join(dir,f),'utf8').trim().split(/\r?\n/).slice(1))seen.add(clean(l.split('\t').at(-1)));
const rows=`音乐 8 五线谱的线与线之间共有几个间？
天文 8 日食发生时，处于中间的是哪个天体？
英文 8 What is the plural of 'goose'?
生活 8 螺丝刀上标着 PH，通常对应什么形状的螺丝头？
数学 8 一个钟面上，分针走十五分钟转过多少度？
语言 8 请写出“陌生”的反义词。
技术 8 十六进制的 FF 等于十进制多少？
地理 8 从地球北极出发，任意方向迈一步是向哪边走？
常识 10 鲸鱼用鳃还是肺呼吸？只回答器官名。
英文 10 How many sides does a regular octagon have?
推理 10 甲在乙前面，丙紧跟乙。三人排队谁在中间？
生活 10 我用二十元买了三本四元的本子，还能找回几元？
语言 10 “不约而同”形容大家事先商量好了吗？
物理 10 太阳照射下，同样材质的黑布和白布哪块通常升温快？
编程 10 SQL 查询结果按价格降序要用 ASC 还是 DESC？
数学 10 体积是一立方米的水箱，最多能装多少升水？
文案 16 给社区种子交换会写一个押韵的短标语。
生活 16 新买的不锈钢饭盒有标签胶残留，用厨房里的什么能去掉？
技术 16 我在表格中有一列邮政编码，怎样防止开头的零消失？
英文 16 Rewrite “I need this today” as a polite request to a teammate.
自然 16 为什么猫在光线很强时瞳孔会变窄？用一句话解释。
推理 16 今天是周三，快递要过九天到，预计周几能收到？说一下算法。
编程 16 给一个 Python 表达式，取列表 data 中倒数三个元素。
语言 16 请用“即使”和“也”造个与跑步有关的短句。
维修 20 我的折叠伞收起来后总往外弹，绑带还完好。先从哪两个地方检查比较合适？
烹饪 20 我想把剩米饭做成炒饭，怎么才能让米粒分开一点？简短给两条建议。
英文 20 Write a warm two-line invitation to a free outdoor sketching session this Saturday.
设计 20 图书馆要给一排快到期的借书设置提醒标识，怎样让色觉不同的读者也能看懂？
写作 20 我在筹备校园广播节目，帮我写一句开场白，主题是雨后操场上重新出现的阳光。
科学 20 玻璃罐里的油和水摇一摇暂时混在一起，静置一会儿又分层。请给小学生解释原因。
技术 20 为什么在文档里一直用空格对齐不同列，换台电脑之后可能就歪了？一句话说明。
安排 20 三个人轮流照看展台，每班二十分钟，上午九点开始。第三个人要从几点值班到几点？`.split('\n');
let seed=942617;
for(let n=rows.length;n>1;n--){
 seed=(Math.imul(seed,1664525)+1013904223)>>>0;
 const j=seed%n;[rows[j],rows[n-1]]=[rows[n-1],rows[j]];
}
rows.push('手册 128 社区要给第一次参与鸟类观察的居民发一份指南，请按出发准备、观察距离、声音记录、拍摄和整理笔记五个部分各写一段，每段至少六十字，避免惊扰野生动物。',
 '方案 256 学校的戏剧社打算在一个月内完成一场没有台词的舞台剧。请写详细的排练方案，包括四周逐周目标、道具清单、演员配合训练、音乐节奏设计、换场安排、彩排检查和现场故障备选方案。每个部分至少一百字。');
assert.equal(rows.length,34);
const header='#v3\tq8-942617\tbatch,id,workspace,limit,style,scene,prompt\n';
const lines=rows.map((line,i)=>{
 const [,scene,max,q]=line.match(/^(\S+) (\d+) (.+)$/);
 assert(!seen.has(clean(q)),q);seen.add(clean(q));
 return [i,i,i%4===3?2:1,max,+max<=8?'short':+max<=12?'medium':'long',scene,q].join('\t')+'\n';
});
fs.writeFileSync(path.join(dir,'0094-pair.tsv'),header+lines.join(''),{flag:'wx'});
fs.writeFileSync(path.join(__dirname,'short.tsv'),header+lines.slice(0,32).join(''),{flag:'wx'});
