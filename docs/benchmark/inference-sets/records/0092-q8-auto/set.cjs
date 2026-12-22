// Fixed pool, first shuffle only. No resampling based on model output.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const dir=path.resolve(__dirname,'../..');
const clean=s=>s.normalize('NFKC').toLowerCase().replace(/[\p{P}\p{Z}\s]/gu,'');
const seen=new Set();
for(const f of fs.readdirSync(dir).filter(s=>s.endsWith('.tsv')))
 for(const l of fs.readFileSync(path.join(dir,f),'utf8').trim().split(/\r?\n/).slice(1))seen.add(clean(l.split('\t').at(-1)));
const rows=`科技 家里有两台电脑同时用云盘编辑同一文档，如何防止覆盖？
地理 哪个大洋横跨的经度最多？
计算 一只钟慢了九分钟，钟面显示七点五十八，实际几点？
办公 邮件里抄送和密送最主要的区别是什么呀？
写作 给校门口失物认领摊起一个五字以内的名字。
自然 Is a sea anemone an animal or a plant?
语文 把“我把木门推开了”变成被字句。
绘画 铅笔素描中的明暗交界线通常在哪个位置？
常识 飞机在停机坪上倒着移动时，一般靠什么车来推？
生活 杯子叠在一起拔不开，用温水要浇外杯还是内杯？
编程 What does the JavaScript expression Array.isArray([]) return?
天文 哪颗行星表面的红色最容易被肉眼看出来？
数学 给出一个大于二十、小于三十的完全平方数。
语言 Translate “暂缓发货，等待确认” into business English.
科普 早上草地上有很多小水珠，这些水主要从哪里来？
美术 请给初学者一个建议，怎样让水彩画里的云边缘看起来柔和？
情景 想跟同桌借一本字典，然后放学前还给他，怎么说比较礼貌？
代码 用一句话说明 Rust 里的 Vec 和数组的长度区别。
整理 四个抽屉分别放电缆、工具、证件和笔记本，怎么给它们贴标签方便找？
园艺 空花盆底部有几个小孔，浇水时有什么作用？
食品 打发蛋白时为什么要把盆里的油先擦干？
沟通 Give a friendly one-line reminder to return a library key.
排序 按字母顺序排列 violin, cello, flute。
交通 同一辆地铁，车头与车尾哪个先驶出隧道？
语法 把 run 变成现在分词，直接给单词就行。
生活 洗过的毛线帽怎样晾，能减少变形？
科学 为什么同样大小的铝块比铁块轻？
程序 Return the result of Python's list(range(2, 7, 2)).
历史 古代刻在龟甲或兽骨上的文字叫什么？
计算 圆周率取三点一四，直径十厘米的圆周长是多少？
文案 将“本店今日因故停止提供营业服务”改成简短门牌提示。
设计 用积木搭一座小桥，怎样让桥墩不容易向两边滑开？`.split('\n');
let seed=921846;
for(let n=rows.length;n>1;n--){
 seed=(Math.imul(seed,1664525)+1013904223)>>>0;
 const j=seed%n;[rows[j],rows[n-1]]=[rows[n-1],rows[j]];
}
const lines=['#v3\tq8-921846\tbatch,id,workspace,limit,style,scene,prompt'];
const fixed=[lines[0]+ '\tpolicy'];
const widths=[1,2,4,8,1,1,2,4,8,1];
let id=0;
for(const [batch,n] of widths.entries())for(let j=0;j<n;j++,id++){
 const [,scene,q]=rows[id].match(/^(\S+) (.+)$/);
 assert(!seen.has(clean(q)),q);seen.add(clean(q));
 const limit=n===1?32:[8,12,16,20][(batch+j)%4];
 const line=[batch,id,id+1,limit,limit<=8?'short':limit<=16?'medium':'long',scene,q].join('\t');
 lines.push(line);fixed.push(line+'\t'+(n===8?'throughput':'latency'));
}
assert.equal(id,32);
fs.writeFileSync(path.join(dir,'0092-auto.tsv'),lines.join('\n')+'\n',{flag:'wx'});
fs.writeFileSync(path.join(__dirname,'manual.tsv'),fixed.join('\n')+'\n',{flag:'wx'});
