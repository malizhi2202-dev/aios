// Fixed pool, first shuffle only. No resampling based on model output.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const dir=path.resolve(__dirname,'../..');
const clean=s=>s.normalize('NFKC').toLowerCase().replace(/[\p{P}\p{Z}\s]/gu,'');
const seen=new Set();
for(const f of fs.readdirSync(dir).filter(s=>s.endsWith('.tsv')))
 for(const l of fs.readFileSync(path.join(dir,f),'utf8').trim().split(/\r?\n/).slice(1))seen.add(clean(l.split('\t').at(-1)));
const rows=`交通 8 地铁站里的换乘标志主要帮助乘客做什么？
地理 8 台湾海峡位于福建的哪一侧？
单位 8 2.5公斤换算成克是多少？
计算 8 十四打铅笔一共有多少支？
常识 8 猫头鹰通常在什么时段捕猎？
语言 8 英语单词mouse的复数怎么写？
英文 8 Which ocean borders the eastern shore of Brazil?
指令 8 只写出简体汉字“雲”的对应字。
数学 12 写出大于30的最小质数，简述判断依据。
换算 12 一个半小时减去四十分钟还剩多久？
科学 12 水结成冰后体积怎样改变，密度呢？
程序 12 Python怎样拿到元组 t 的最后两项？仅给表达式。
归类 12 从黄豆、燕麦、豌豆中找出非豆类的那一个。
英文 12 Complete the series with two more terms. 7, 14, 28, 56.
逻辑 12 从四楼走到九楼，一共要上几层楼梯？
文本 12 把“展览将于周日结束”翻译成简洁的英文。
生活 16 刚洗过的玻璃杯为什么容易从手中滑落？
管理 16 写一句通知提醒同事下午三点清理会议室白板。
编程 16 用 SQL 列出 books 表里出版年份最早的三条记录，年份字段是 pubyear。
英文 16 Explain the difference between a lake and a pond in one sentence.
推理 16 飞机比火车快，火车比自行车快，三者中谁最慢？用一句话回答。
改写 16 把“你说得太快了”改成一句礼貌的请求。
文本 16 给一只喜欢睡在键盘上的小狗取三个名字。
算术 16 27名学生分小组，每组最多四人，至少需要几组？
物理 20 解释在冬天用手摸木凳和铁凳为什么感觉冷热不同。
英文 20 Give one example of a recursive process in nature and explain it briefly.
设计 20 请为城市公园里新修的观鸟木栈道写一句文明游览提示。
逻辑 20 小红有四枚邮票，小蓝的邮票数是她的两倍少一枚，两人共几枚？
中文 20 用“雨点”和“树影”造一句话，避免使用比喻。
文案 20 为市民读书会的第一次诗歌分享夜写一个标题。
技术 20 简要描述在文本编辑器里撤销和重做的关系。
学习 20 如何向小学生解释为什么月亮的形状每天看起来不同？`.split('\n');
let seed=963271;
for(let n=rows.length;n>1;n--){
 seed=(Math.imul(seed,1664525)+1013904223)>>>0;
 const j=seed%n;[rows[j],rows[n-1]]=[rows[n-1],rows[j]];
}
rows.push('科普 128 为小学自然社团设计一个一周内观察绿豆发芽的实验。请写出材料、对照条件、逐日观察记录和总结方法。每部分至少八十字，最后列出常见失败原因。',
 '流程 256 社区图书馆需要对旧书进行一次全面盘点。为参与的志愿者写一份工作手册，按准备、分组、登记、异常分类、交叉核对、重新上架、汇总复盘七部分展开。每部分至少一百字并给出一个细节示例。');
assert.equal(rows.length,34);
const header='#v3\tq8-963271\tbatch,id,workspace,limit,style,scene,prompt\n';
const lines=rows.map((line,i)=>{
 const [,scene,max,q]=line.match(/^(\S+) (\d+) (.+)$/);
 assert(!seen.has(clean(q)),q);seen.add(clean(q));
 return [i,i,i%4===3?2:1,max,+max<=8?'short':+max<=12?'medium':'long',scene,q].join('\t')+'\n';
});
fs.writeFileSync(path.join(dir,'0096-dflash2.tsv'),header+lines.join(''),{flag:'wx'});
fs.writeFileSync(path.join(__dirname,'short.tsv'),header+lines.slice(0,32).join(''),{flag:'wx'});
