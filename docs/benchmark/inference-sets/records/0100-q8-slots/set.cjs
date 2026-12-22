// Fixed pool, first shuffle only. No resampling based on model output.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const dir=path.resolve(__dirname,'../..');
const clean=s=>s.normalize('NFKC').toLowerCase().replace(/[\p{P}\p{Z}\s]/gu,'');
const seen=new Set();
for(const f of fs.readdirSync(dir).filter(s=>s.endsWith('.tsv')))
 for(const l of fs.readFileSync(path.join(dir,f),'utf8').trim().split(/\r?\n/).slice(1))seen.add(clean(l.split('\t').at(-1)));
const rows=`乐理 6 四分音符通常画成空心还是实心符头？
围栏 6 羊圈的“圈”读什么音？写拼音。
词组 6 How do you abbreviate September?
画幅 6 画面宽高相等时，宽高比是多少？
地貌 6 两座山中间较低的通道叫什么？
工种 6 修整钟表的人通常叫什么师傅？
辨别 6 木鱼、古筝、琵琶中哪个靠敲击发声？
阅读 6 书架上标着 B-17，我该去哪个分区？
词序 8 哪个表达更自然，浓咖啡还是厚咖啡？
历法 8 平年的最后一个季度有几个月？
方向 8 指针从十二点转到三点，顺时针转过多少度？
配色 8 用一个英文单词表示浅紫色。
编织 8 做竹篮常用的窄竹条叫什么？
比赛 8 A game ended in a tie. Did anyone win?
图片 8 海报原图宽 600 像素，等比例放大两倍后宽多少？
厨房 8 馒头掰开能看到小孔，这和哪一步有关？
行程 12 九点四十发车，车程五十分钟。几点到？
命名 12 给一个记录每周散步路线的电子相册取个名字。
软件 12 文档里发现一个重复的段落，按什么快捷键能撤销刚才的粘贴？
书面语 12 把“我赶明儿把图发你”改成正式一点的说法。
文具 12 在纸张边角打两个孔，是为了方便后续做什么？
检索 12 旧档案袋上写着“二厂，维修，秋季”。帮我列出三个检索关键词。
物态 12 为什么浴室镜面上会出现小水珠？
英语 12 Give a short response to a colleague who says “Thanks for the lift.”
家务 16 旧棉布洗干净后能拿来做什么？请推荐两个简单用法。
策展 16 为一组展示城市桥梁夜景的黑白照片想一个简洁展名。
指示 16 会议室从南楼二层换到北楼大厅，写一张贴在原门口的提示。
抽取 16 “许老师代借了两台录音机和一套三脚架”，把物品和数量列出来。
命令 16 写一条在 Git 中只显示最近三次提交标题和短哈希的命令。
语法 16 Write a one-line example sentence using the past tense of “teach”.
故事 24 用云朵、风车和一张车票写一个让人好奇的童话开头。
整理 32 我得把几十张散落的邮票分装进透明小袋，以后还想按发行年代查找。说说怎么分类和编号。`.split('\n');
let seed=1006213;
for(let n=rows.length;n>1;n--){
 seed=(Math.imul(seed,1664525)+1013904223)>>>0;
 const j=seed%n;[rows[j],rows[n-1]]=[rows[n-1],rows[j]];
}
rows.push('对话 64 咖啡店来了位喜欢果香又不太能接受酸味的顾客，店员准备向他介绍两种冲泡方法。请写四句自然的对话，最后由顾客做出选择。',
 '项目 128 村里的老戏台要举办一场口述历史分享夜，现场有投影仪、一支无线话筒和几排长凳。六位老人愿意讲自己的故事，还有学生负责记录。请设计九十分钟的活动流程，留出换场和观众提问时间，并说明现场如何征得录音同意和整理文字稿。');
assert.equal(rows.length,34);
const header='#v3\tq8-1006213\tbatch,id,workspace,limit,style,scene,prompt\n';
const lines=rows.map((line,i)=>{
 const [,scene,max,q]=line.match(/^(\S+) (\d+) (.+)$/);
 assert(!seen.has(clean(q)),q);seen.add(clean(q));
 return [i,i,i%4===3?2:1,max,+max<=8?'short':+max<=12?'medium':'long',scene,q].join('\t')+'\n';
});
fs.writeFileSync(path.join(dir,'0100-slots.tsv'),header+lines.join(''),{flag:'wx'});
fs.writeFileSync(path.join(__dirname,'short.tsv'),header+lines.slice(0,32).join(''),{flag:'wx'});
