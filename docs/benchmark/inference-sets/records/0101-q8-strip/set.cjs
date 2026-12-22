// Fixed pool, first shuffle only. No resampling based on model output.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const dir=path.resolve(__dirname,'../..');
const clean=s=>s.normalize('NFKC').toLowerCase().replace(/[\p{P}\p{Z}\s]/gu,'');
const seen=new Set();
for(const f of fs.readdirSync(dir).filter(s=>s.endsWith('.tsv')))
 for(const l of fs.readFileSync(path.join(dir,f),'utf8').trim().split(/\r?\n/).slice(1))seen.add(clean(l.split('\t').at(-1)));
const rows=`测绘 6 地图上等高线挤得很密，坡通常更陡还是更缓？
杂技 6 顶碗表演主要靠哪种能力保持碗不倒？
航海 6 船头朝北，右舷在什么方向？
机械 6 六角螺母通常配几角的螺栓头？
鞋码 6 鞋底上标着 245，常见国标以什么为长度单位？
园艺 6 想让藤本往上攀，先给它搭个啥？
词性 6 In “birds chirp”, which word is the verb?
颜色 6 What color is opposite blue on a traditional artist's color wheel?
工艺 8 我准备给木勺上油，表面有毛刺，应该先做什么？
演出 8 歌剧里两个人一起唱的段落怎么称呼？
清单 8 只提取工具名：小张拿着凿子，在石碑上刻字。
打包 8 玻璃杯寄快递，杯子中间用什么隔开？
换算 8 十五分钟的录音以三倍速播放需要几分钟？
反义 8 “松散的结构”里，松散的反义词是什么？
阅读 8 给“午夜的值班员听见走廊有脚步声”这句提取时间。
编排 8 把“放映、检票、散场”按观众经历排序。
转述 10 把“我明早拿样书给你”改成第三人称转述。
标签 10 为低噪声的手动咖啡磨设计一个货架标签。
音效 10 哪一种日常用品可以模拟踩在枯叶上的声音？
地址 10 从“去河畔路邮局二楼的失物处”中只取楼层。
翻译 10 Translate “spare bicycle chain” into Chinese.
起名 10 用潮汐和石头给海边书摊起个四字名字。
修辞 12 改写“炉火很旺”，让读者能听见声音。
短评 12 朋友画了幅被风吹歪的树，我想夸构图有动感，帮我说一句。
拼写 12 Fix this sentence: The keys is beside the radio.
简报 12 纸箱到货 20 个，两个压坏了，写一句验收结论。
设计 14 在黑色幕布上印文字，推荐两种容易辨认的颜色。
古籍 14 为什么有人看线装书时会在桌上先铺一块软布？
流程 16 电台直播访谈快结束了，主持人需要提醒来宾时间，写一句自然的过渡。
索引 16 写一个文件名，表示这是木偶剧第三幕的第二次彩排录音，扩展名 wav。
提问 20 我要采访一位专门制作皮影的老师傅，请想一个能让他讲出具体经历的问题。
说明 24 学校的天文社要招募志愿者帮忙整理观测手稿，工作内容是按日期装袋和核对记录，写一条简短的招募语。`.split('\n');
let seed=1019347;
for(let n=rows.length;n>1;n--){
 seed=(Math.imul(seed,1664525)+1013904223)>>>0;
 const j=seed%n;[rows[j],rows[n-1]]=[rows[n-1],rows[j]];
}
rows.push('讲解 64 一家社区博物馆收到一台老式手摇缝纫机，导览对象是第一次见这种机器的小学生。用浅显的话说说它怎样把上下两根线留在布里，再给孩子们提一个观察问题。',
 '方案 128 我们的业余合唱团打算为视力不好的老团员录制各声部的练习材料，只有两部手机和一间偶尔会有风扇噪声的排练室。请给出从分段、报幕、录音和试听到命名分享的操作顺序，解释怎样让老人仅凭声音就能定位第二段副歌。');
assert.equal(rows.length,34);
const header='#v3\tq8-1019347\tbatch,id,workspace,limit,style,scene,prompt\n';
const lines=rows.map((line,i)=>{
 const [,scene,max,q]=line.match(/^(\S+) (\d+) (.+)$/);
 assert(!seen.has(clean(q)),q);seen.add(clean(q));
 return [i,i,i%4===3?2:1,max,+max<=8?'short':+max<=12?'medium':'long',scene,q].join('\t')+'\n';
});
fs.writeFileSync(path.join(dir,'0101-strip.tsv'),header+lines.join(''),{flag:'wx'});
fs.writeFileSync(path.join(__dirname,'short.tsv'),header+lines.slice(0,32).join(''),{flag:'wx'});
