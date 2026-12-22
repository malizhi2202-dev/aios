// Fixed pool, first shuffle only. No resampling based on model output.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const dir=path.resolve(__dirname,'../..');
const clean=s=>s.normalize('NFKC').toLowerCase().replace(/[\p{P}\p{Z}\s]/gu,'');
const seen=new Set();
for(const f of fs.readdirSync(dir).filter(s=>s.endsWith('.tsv')))
 for(const l of fs.readFileSync(path.join(dir,f),'utf8').trim().split(/\r?\n/).slice(1))seen.add(clean(l.split('\t').at(-1)));
const rows=`航海 8 船上指示航向的磁性仪器叫什么？
艺术 8 颜料中蓝色和黄色混合通常得到哪种颜色？
语言 8 Complete the pair with the missing verb: borrow and ___.
算术 8 两箱各有十一罐果汁，平均分给两人，每人几罐？
植物 8 莲藕属于莲的根、茎还是果实？
交通 8 火车票上的始发站指上车站还是终点站？
编辑 8 请给“山雨欲来风满楼”加上句末标点。
识别 8 找出不是乐器的一项：长笛、口琴、扳手。
语法 10 把“院子里堆着木柴”改成一个问句。
气象 10 Give one English adjective for a very foggy morning.
日期 10 今天星期五，往前推三天是星期几？
逻辑 10 甲比乙高，乙比丙高，三人中谁最矮？
排序 10 按含水量从少到多排列：干沙、泥浆、清水。
单位 10 纯数字回答，三分之一小时是多少秒？
地理 10 欧洲和非洲之间的著名海峡叫什么？
材料 10 做窗户时，玻璃和木板相比有什么明显优点？
归类 12 发票、住宿收据、火车票，起一个归档文件夹名字。
写作 12 把“花坛里禁止扔果皮”改为一句友善的提醒。
工具 12 在一个只有字母和空格的字符串里，Python 如何删去两端空格？
翻译 12 Translate "Leave the door ajar." into natural Chinese.
工艺 12 为什么面团揉好以后要盖上一块湿布？
阅读 12 前台说“您的雨伞已经由保安收到了”，物品现在由谁保管？
通知 12 临时停水，请用不超过十二个汉字提醒宿舍同学提前储水。
动词 12 给“风筝”配两个合适的动作词，用逗号隔开。
策划 16 为小学班级的一场旧书互换活动起两个风格不同的小标题。
生活 16 衣架上的针织衫容易变形，建议一种更适合它的收纳方式。
改写 16 把“他几乎差一点就迟到了”改成没有语病的一句话。
测试 16 如果输入框只接收两位整数，请给出一个合法和一个非法输入。
科普 16 冬天从室外走进温暖屋子后，镜片为什么会起雾？一句话。
口语 16 A visitor asks where the lifts are. Reply politely that they are on the left.
抽取 16 快递单写着“周二下午三点，北门收发室，刘师傅签收”。只提取时间和地点。
结构 16 为手作店的库存表选三个必要的列名，第一列用来标记商品种类。`.split('\n');
let seed=981247;
for(let n=rows.length;n>1;n--){
 seed=(Math.imul(seed,1664525)+1013904223)>>>0;
 const j=seed%n;[rows[j],rows[n-1]]=[rows[n-1],rows[j]];
}
rows.push('流程 64 小区公共花园招募了几名周末志愿者，第一次值班需要完成浇水、清点工具和记录虫害。写一份容易照着操作的值班卡，每项说明检查方法和交接内容。',
 '展览 128 一所中学准备举办学生摄影作品展，每班可以交六张照片，展出一周，展厅有三个不同主题的区域。请给筹备组写一份执行手册，分别说明征集、排版、布展、轮值和撤展的具体流程，每部分至少四十个字，最后附一份材料清单。');
assert.equal(rows.length,34);
const header='#v3\tq8-981247\tbatch,id,workspace,limit,style,scene,prompt\n';
const lines=rows.map((line,i)=>{
 const [,scene,max,q]=line.match(/^(\S+) (\d+) (.+)$/);
 assert(!seen.has(clean(q)),q);seen.add(clean(q));
 return [i,i,i%4===3?2:1,max,+max<=8?'short':+max<=12?'medium':'long',scene,q].join('\t')+'\n';
});
fs.writeFileSync(path.join(dir,'0098-layout.tsv'),header+lines.join(''),{flag:'wx'});
fs.writeFileSync(path.join(__dirname,'short.tsv'),header+lines.slice(0,32).join(''),{flag:'wx'});
