// Version 1. Fixed pool, seeded order, no performance-based selection.
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const dir=path.resolve(__dirname,'../..');
const seed='q8-0097-103-957124';
const seen=new Set();
const key=s=>s.normalize('NFKC').toLowerCase().replace(/[\p{P}\p{Z}\s]/gu,'');
for(const f of fs.readdirSync(dir).filter(f=>f.endsWith('.tsv')&&f!=='0103-q8-read.tsv')){
  for(const l of fs.readFileSync(path.join(dir,f),'utf8').trim().split(/\r?\n/).slice(1)){
    const a=l.split('\t'); seen.add(key(a[6]??a.at(-1)));
  }
}
const list=String.raw`操作 8 录音笔出现两条竖杠的按钮一般有什么用？只写功能名。
展览 12 “原作在修复，现为复制品”怎样写成简短展签？
数字 8 一场跳绳赛要跳两分半钟，计时器该设多少秒？
辨字 8 选正确的一个词：按步就班、按部就班。
逻辑 8 甲比丙先到，乙比甲先到，谁最后到？
英文 12 Name the punctuation mark that joins two words in ice-cream.
自然 12 咋回事，冬天说话能看见一团白气儿？
格式 8 把 7 月 9 日写成两位月和两位日，用斜杠分开。
分类 8 海带、紫菜、青菜，哪一个通常种在陆地上？
语言 12 Translate “fragile, keep upright” for a parcel label in Chinese.
代码 8 Which Python keyword starts an anonymous function?
设计 16 海报背景是深蓝色，小字选深灰还是白色容易看清？说个理由。
音乐 12 大提琴演奏时底部撑在地上的金属杆叫什么？
口语 12 飞机上头顶的小风口，想让风小一点通常咋弄？
顺序 8 从周日下午往前推两整天，写星期几。
拆分 12 从“港口-木箱-待称重”里只取最后一个字段。
推理 12 袋里只有黑白棋子，闭眼至少拿几个，才能保证有两个同色？
食物 12 软面包放进敞口纸袋过夜后变硬，主要失去了什么？
出行 12 怎么用英语问司机能不能带折叠车上车？
算术 8 印一份说明书要三张纸，四十张能印几份完整的？
文案 16 手工课上的彩棉容易被风吹跑，给窗户旁贴一句提醒。
筛选 12 列出梨、青椒、杏、葡萄中名字恰好一个汉字的水果。
邮件 16 Rewrite “Send your slides now” as a polite question for a teammate.
查错 12 小周说棱长翻倍，正方体体积也是两倍。正确的倍数是多少？
代码 12 写出 JavaScript 求数组 a 最后一个元素的 at 调用。
科普 16 把手指浸到水里，为什么看起来在水面处折了一下？
流程 16 旧杂志有订书针，拆页做拼贴前先做哪一步比较安全？
文本 12 找出“清晨的雾像薄纱”中充当比喻的物品。
收纳 16 桌下有三根颜色相同的充电线，拔错过好几次。咋标才方便？
空间 12 座位左边是墙，正前方是窗。向右转九十度，窗在哪边？
通知 48 合唱团排练厅下雨漏水，今晚改到二楼琴房，进门需换鞋套。帮领队写一条群消息，保留地点和入场要求，语气别太生硬。
讲解 64 小观众看皮影戏时发现，幕布上的小动物有时突然放大。请用台灯、手掌和白墙做演示，解释移动手掌时影子大小怎样变化，并提醒大家保持哪两样东西不动。`.split('\n');
assert.equal(list.length,32);
let counter=0;
for(let i=list.length-1;i>0;i--){
  const k=createHash('sha256').update(seed+'/'+counter++).digest().readUInt32LE()%(i+1);
  [list[i],list[k]]=[list[k],list[i]];
}
const rows=list.map((l,i)=>{
  const [,scene,limit,prompt]=l.match(/^(\S+) (\d+) (.+)$/);
  assert(!seen.has(key(prompt)),prompt);
  seen.add(key(prompt));
  return [i,(i%5<3?1:2),limit,+limit>=48?'long':+limit<=12?'short':'medium',scene,prompt].join('\t');
});
const header='#v3\t'+seed+'\tbatch,id,workspace,limit,style,scene,prompt\n';
for(const width of [1,2,4,8]){
  const file=width===1?path.join(dir,'0103-q8-read.tsv'):path.join(__dirname,'frames'+width+'.tsv');
  const tsv=header+rows.map((r,i)=>Math.floor(i/width)+'\t'+r+'\n').join('');
  if(fs.existsSync(file))assert.equal(fs.readFileSync(file,'utf8'),tsv);
  else fs.writeFileSync(file,tsv,{flag:'wx'});
}
console.log(seed,rows.length,'prompts verified');
