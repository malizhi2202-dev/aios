// Fixed pool, first shuffle only. No resampling based on model output.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const dir=path.resolve(__dirname,'../..');
const clean=s=>s.normalize('NFKC').toLowerCase().replace(/[\p{P}\p{Z}\s]/gu,'');
const seen=new Set();
for(const f of fs.readdirSync(dir).filter(s=>s.endsWith('.tsv')))
 for(const l of fs.readFileSync(path.join(dir,f),'utf8').trim().split(/\r?\n/).slice(1))seen.add(clean(l.split('\t').at(-1)));
const rows=`印刷 6 古书里用来标出页码的数字叫什么？
收纳 6 用哪个量词来数一卷透明胶带？
节气 6 夏至的下一个节气是什么？
方向 6 面向日落站着，左手边大致是哪边？
颜色 6 黑白照片里的深浅变化通常叫作什么？
声音 6 回声主要来自声波的哪种现象？
词性 6 Is "gently" a noun or an adverb?
时制 6 把凌晨一点半写成二十四小时制。
棋类 8 围棋中棋子相邻的空交叉点叫什么？
字谜 8 “休”字拆成哪两个有意义的偏旁？
容积 8 一升水正好倒满四个同样的杯子，一杯多少毫升？
票务 8 车票标注 16 车 07F，帮我找出座位号。
数列 8 What comes next in the list 1, 4, 9, 16?
听写 8 给“长江”的第一个字注上带声调的拼音。
部件 8 指南针中能自由旋转的细小磁铁叫什么？
表格 8 电子表格中 C 列的第九行该怎么表示？
改写 12 “啥时候能给俺寄出来呀？”改成正式的客服咨询。
匹配 12 Which word fits a leather shoe better, sole or soul? Explain briefly.
物理 12 自行车转弯时，车把主要控制哪个车轮？
图标 12 给下载失败后的再次尝试按钮写一句简短文案。
复述 12 纪要说“培训改线上，时间照旧”。说说变了什么。
工序 12 织围巾时，第一排下针之前需要做什么？
代码 12 JavaScript 中如何取列表的最后两项？只给表达式。
语序 12 把“投进、信箱、把、信”排成通顺的指令。
导览 16 为自然博物馆陨石陈列柜写一句能激发孩子好奇心的导语。
数据 16 日志记录设备在上午九点上线、九点二十离线，请用一句话概括运行时长。
语气 16 Rewrite “Send the minutes” so it sounds polite in a team chat.
日常 16 我手头只有两种尺寸的信封，小卡片晃来晃去，有什么简单办法固定它？
格式 16 将“红笔三支，橡皮一块”转成一行 JSON，物品名称作键。
提醒 16 图书馆门口正在维修台阶，写一条引导读者改走东门的简短公告。
建议 24 想把办公室旧墙历改作桌上的便签盒，给我两个能立刻动手的小建议。
排班 32 一家社区电台周末上午有播音、导播、热线三个岗位。小陶会播音和导播，小吴只接热线，老周擅长导播。如何安排才能各尽所长？`.split('\n');
let seed=990517;
for(let n=rows.length;n>1;n--){
 seed=(Math.imul(seed,1664525)+1013904223)>>>0;
 const j=seed%n;[rows[j],rows[n-1]]=[rows[n-1],rows[j]];
}
rows.push('记录 64 我想观察阳台上每天来访的鸟，只有一本笔记本和一支铅笔。帮我安排第一次二十分钟的观察，列出记录表字段和一条例子，不要打扰鸟。',
 '运营 128 社区旧物修理角准备在每月第一个周日开放。只有三名志愿者，一间带两张长桌的活动室。居民会带来拉链损坏的背包、松动的椅子和脱线的衣服。请拟一个从预约登记到完工领回的流程，解释怎么排队、怎样标记物品、遇到现场修不了的情况怎么处理。');
assert.equal(rows.length,34);
const header='#v3\tq8-990517\tbatch,id,workspace,limit,style,scene,prompt\n';
const lines=rows.map((line,i)=>{
 const [,scene,max,q]=line.match(/^(\S+) (\d+) (.+)$/);
 assert(!seen.has(clean(q)),q);seen.add(clean(q));
 return [i,i,i%4===3?2:1,max,+max<=8?'short':+max<=12?'medium':'long',scene,q].join('\t')+'\n';
});
fs.writeFileSync(path.join(dir,'0099-tail.tsv'),header+lines.join(''),{flag:'wx'});
fs.writeFileSync(path.join(__dirname,'short.tsv'),header+lines.slice(0,32).join(''),{flag:'wx'});
