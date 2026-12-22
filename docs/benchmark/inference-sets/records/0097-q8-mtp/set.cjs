// Fixed pool, first shuffle only. No resampling based on model output.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const dir=path.resolve(__dirname,'../..');
const clean=s=>s.normalize('NFKC').toLowerCase().replace(/[\p{P}\p{Z}\s]/gu,'');
const seen=new Set();
for(const f of fs.readdirSync(dir).filter(s=>s.endsWith('.tsv')))
 for(const l of fs.readFileSync(path.join(dir,f),'utf8').trim().split(/\r?\n/).slice(1))seen.add(clean(l.split('\t').at(-1)));
const rows=`物理 8 把橡皮筋拉长后放手，它会恢复原状，这体现什么性质？
历史 8 古代丝绸之路通往欧洲的重要内陆交通工具是什么动物？
算术 8 货架有六层，每层放九本书，借走十三本，还剩多少本？
英语 8 What is the past tense of "teach"?
转换 8 将罗马数字 XIV 写成阿拉伯数字。
自然 8 青蛙的幼体在中文里称为什么？
地理 8 故宫博物院所在的城市属于中国哪个直辖市？
逻辑 8 共五人站一排，我站最中间，身后有几个人？
中文 12 把“他修好了收音机”改写为被字句。
常识 12 蚯蚓是通过什么器官呼吸的？只写名称。
数学 12 圆形披萨切成八块，吃掉三块，还剩原来的几分之几？
乐理 12 钢琴上相邻两个同名音之间隔了多少个半音？
时间 12 现在是周六晚上九点，再过九小时是星期几几点？
英文 12 Give a one-word synonym for rapid that starts with S.
单位 12 长方形池塘长十米宽五米，沿池边绕一圈是几米？
文本 12 翻译成英文，周三的排练改在楼下大厅举行。
旅行 16 帮我写一句短信，提醒朋友明早出门前带上护照原件。
中文 16 请用四个字概括一个人只看到眼前利益、忽视长远后果。
常识 16 煎鸡蛋时为什么蛋清会从透明变成白色？简短解释。
英文 16 Name two ways to reduce glare on a computer screen.
阅读 16 “门外的脚步声越来越轻”，这句话暗示来人正在做什么？
口语 16 我今天实在走不开，帮我委婉拒绝朋友的野餐邀请吧。
编程 16 JavaScript 中用哪个数组方法可以判断是否存在满足条件的元素？
科学 16 轮船排开的水受到的重力和船所受的浮力有什么关系？
教育 20 设计一道能让小学生理解分数大小的切西瓜问题，不要给答案。
推理 20 甲比乙早到五分钟，丙比甲晚到两分钟，丙和乙谁先到？相差多久？
数学 20 某商品先打八折再涨价两成，最后比原价便宜多少百分比？
写作 20 用听觉描写一列缓慢驶出山区隧道的火车，限一句。
英文 20 Write a polite email subject requesting a new key for the storage room.
烹饪 20 做菜时误把汤煮得过咸，有哪些不需要再加调料的补救办法？
整理 20 设计一种按颜色和编号收纳不同长度充电线的方法。
技术 20 用一个图书馆的例子解释什么是数据库索引，控制在两句话内。`.split('\n');
let seed=974081;
for(let n=rows.length;n>1;n--){
 seed=(Math.imul(seed,1664525)+1013904223)>>>0;
 const j=seed%n;[rows[j],rows[n-1]]=[rows[n-1],rows[j]];
}
rows.push('活动 128 一家社区烘焙教室要为十二名初学者举办面包制作体验课。请为助教撰写详细流程，涵盖材料称量、揉面、发酵、整形和烘烤后的分装。每部分至少六十字并指出一个容易出错的细节。',
 '维护 256 学校合唱团有一批演出服需要在返校季前完成整理。请给新加入的后勤志愿者编写一份操作指南，依次介绍尺码登记、衣物编号、瑕疵检查、清洁分类、试穿预约、借还登记以及存放环境。每一项至少写八十字，最后给一份可以打印的空白借用表。');
assert.equal(rows.length,34);
const header='#v3\tq8-974081\tbatch,id,workspace,limit,style,scene,prompt\n';
const lines=rows.map((line,i)=>{
 const [,scene,max,q]=line.match(/^(\S+) (\d+) (.+)$/);
 assert(!seen.has(clean(q)),q);seen.add(clean(q));
 return [i,i,i%4===3?2:1,max,+max<=8?'short':+max<=12?'medium':'long',scene,q].join('\t')+'\n';
});
fs.writeFileSync(path.join(dir,'0097-mtp.tsv'),header+lines.join(''),{flag:'wx'});
fs.writeFileSync(path.join(__dirname,'short.tsv'),header+lines.slice(0,32).join(''),{flag:'wx'});
