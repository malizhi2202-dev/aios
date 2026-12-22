// Fixed pool, first shuffle only. No resampling based on model output.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const dir=path.resolve(__dirname,'../..');
const clean=s=>s.normalize('NFKC').toLowerCase().replace(/[\p{P}\p{Z}\s]/gu,'');
const seen=new Set();
for(const f of fs.readdirSync(dir).filter(s=>s.endsWith('.tsv')))
 for(const l of fs.readFileSync(path.join(dir,f),'utf8').trim().split(/\r?\n/).slice(1))seen.add(clean(l.split('\t').at(-1)));
const rows=`常识 8 企鹅的翅膀在水下主要用来做什么？
自然 8 海星靠哪种小结构爬行？
音乐 8 What is a group of four singers called?
文字 8 把“即将起飞”四个字倒着写。
数学 8 直角三角形两条直角边是六和八，斜边呢？
历史 8 造纸术的改进一般归功于东汉的谁？
翻译 8 Translate “屋檐下” into English.
语言 8 写出 child 和 tooth 的英文复数。
编程 12 Which SQL keyword removes duplicate rows in a query?
图形 12 在白纸上画出六边形最少需要几条直线段？
时间 12 晚上九点一刻过两小时五十分，跨天了吗？
标点 12 句末写着“你带伞了吗”，应补上什么标点？
科普 12 叶片背面密密麻麻的小气孔有什么用啊？
分类 12 Which is a browser, Firefox or SQLite?
园艺 12 多肉新换了盆能直接摆到大太阳下吗？
口语 12 我想婉拒同事的拼车邀请，帮我想一句简短回复。
写作 16 用十来个字给河边新开的旧唱片店写句广告。
代码 16 Explain why a queue is called FIFO, using a bus stop as the example.
地理 16 比较雨林和草原的降雨季节分布。
摄影 16 黄昏拍人像背后天空太亮，怎样让脸看清楚？
室内 16 我家的书架挨着落地窗，怎么减少书脊褪色？
物流 16 装箱寄送玻璃相框时，四个角用什么材料保护？
翻译 16 帮我用英文写条留言，告诉室友新换的门铃坏了。
厨房 16 蒸好的馒头放凉后缩成一团，可能和哪些操作有关？
排障 20 开会时别人说我的声音时断时续，关掉摄像头后有所好转。请列两个优先检查的地方。
说明 20 Explain in plain English why a website might look different in print preview.
编辑 20 把“因为灯泡损坏的原因，所以读书角暂停开放”改得简练一些，保留原意。
数据 20 我的表格里产品编码有前导零，打开 CSV 后这些零都消失了。下次怎么导入才能保留？
活动 20 周末带孩子去科技馆做观察记录，给我两个适合小学生在展厅里找答案的问题。
编程 20 Return a short JavaScript expression that keeps only the nonempty strings of an array named names.
办公 20 帮我拟个简短的邮件主题，说明周四的读书分享改成了线上，原定会议链接继续有效。
生活 20 我用旧毛衣改了一个抱枕套，套上后有点松。有没有不拆掉重做就能让它更贴合的办法？`.split('\n');
let seed=913521;
for(let n=rows.length;n>1;n--){
 seed=(Math.imul(seed,1664525)+1013904223)>>>0;
 const j=seed%n;[rows[j],rows[n-1]]=[rows[n-1],rows[j]];
}
function make(data){
 return '#v3\tq8-913521\tbatch,id,workspace,limit,style,scene,prompt\n'+data.map((line,i)=>{
 const [,scene,max,q]=line.match(/^(\S+) (\d+) (.+)$/);
 assert(!seen.has(clean(q)),q);seen.add(clean(q));
 return [i,i,1,max,+max<=8?'short':+max<=12?'medium':'long',scene,q].join('\t');
 }).join('\n')+'\n';
}
fs.writeFileSync(path.join(dir,'0091-verify8.tsv'),make(rows),{flag:'wx'});
