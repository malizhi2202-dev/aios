// Version 1. Fixed pool, seeded order, no performance-based selection.
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const dir=path.resolve(__dirname,'../..');
const seed='q8-0097-102-673521';
const seen=new Set();
const key=s=>s.normalize('NFKC').toLowerCase().replace(/[\p{P}\p{Z}\s]/gu,'');
for(const f of fs.readdirSync(dir).filter(f=>f.endsWith('.tsv')&&f!=='0102-replay97.tsv')){
  for(const l of fs.readFileSync(path.join(dir,f),'utf8').trim().split(/\r?\n/).slice(1)){
    const a=l.split('\t'); seen.add(key(a[6]??a.at(-1)));
  }
}
const list=String.raw`方位 8 面向北站好，先向左转再向后转，现在面向哪边？只写方向。
换算 8 一张票卖八角五分，换成分是多少？只写数字。
排序 12 按拼音首字母排序，先写哪一个地名，舟山还是绍兴？
园艺 16 为什么换盆后不能立刻把蕨类放在阳光最强的窗台？
脚本 16 在命令行里查看 Git 当前分支名称，用一条不显示提交历史的命令。
命名 12 Give a two-word English label for a switch that hides archived receipts.
排班 12 某展亭 9:40 开放，每隔 25 分钟入场一批，第四批几点入场？
烘焙 12 把 240 克面粉按三比一分到两个盆，大盆多少克？
推理 20 蓝车比红车先出库，黄车最后，红车不排第一，给三辆车排序。
文字 16 把“唉，我压根儿没想到还能这样”换成正式会议记录的语气。
科普 24 用一两句话说明拉链为什么能一拉就把两排齿扣在一起。
列表 12 只保留用电的物品，逗号分隔。茶漏、风扇、橡皮、投影仪。
检索 8 记录 A7 是松木，B3 是铁，K8 是铜。只答 K8 的材质。
英文 16 A guest left a scarf on the tram. Ask for its color in one short question.
维修 20 衣柜门关上以后还是会自己打开，先检查哪两处？
标注 12 给“到货还挺快，纸箱却压瘪了”贴一个情绪标签，正面、负面或混合。
环保 24 下雨时，花园里铺碎石的小路和铺水泥的小路，哪条更有利于雨水下渗？说出原因。
数学 8 四人轮流敲钟，每人敲一次算一轮，敲完第七轮一共响了几次？
比喻 16 用一个比喻描写在风里晃动的白色床单，不能出现“云”字。
表格 20 将“周一借三把伞，周五归还两把”改成两行 CSV，无表头。
行程 24 坐过站了，下一站可以换乘回去。帮我给在站台等我的人发一条不超过二十字的消息。
抽取 12 请只写收件人。记录为“寄件人刘敏，代办人陈勇，交苏珊签收”。
翻译 20 Translate into plain English: 洗完画笔后请把笔尖朝上放回陶罐。
命令 16 写一个 Python 表达式，把 counts 里出现次数超过五次的键筛出来。
简报 48 南门自动门临时检修，骑车人员和步行访客都改走东门，预计午后两点恢复。起草入口告示，先说绕行，再说明何时恢复。
复盘 64 书法社义卖当天遇到大风，标价签被吹走，志愿者临时改用夹子固定，结账时仍有三件标价不清。写一段复盘，区分已经采取的措施和下次开摊前的准备。
办公 24 把文件名“春游照片最终版修改后定稿”整理成含 2026 年 4 月及第二版的短文件名。
教育 48 新同学不理解为什么把长方形剪成两个三角形后总面积不变。请设计一个能在课桌上做的小演示，说明材料和两步操作。
自然 16 一块刚从冰箱拿出的白瓷盘，放在潮湿厨房里为什么表面很快有水？
代码 12 Which Python built-in checks whether every item of a list is truthy? Name only.
推断 16 钥匙只可能在帽盒或抽屉里。帽盒已经彻底检查过，里面是空的。下一步该查哪里？
写作 64 一家老裁缝铺退休前准备把旧纸样捐给社区学校。请以学徒的口吻写一张附在箱子里的便签，表达感谢，并提醒新同学按年份和尺码整理。`.split('\n');
assert.equal(list.length,32);
let counter=0;
for(let i=list.length-1;i>0;i--){
  const k=createHash('sha256').update(seed+'/'+counter++).digest().readUInt32LE()%(i+1);
  [list[i],list[k]]=[list[k],list[i]];
}
const ids=[1,2,4,8,1,8,4,2,1,1].flatMap((w,i)=>Array(w).fill(i));
const rows=list.map((l,i)=>{
  const [,scene,limit,prompt]=l.match(/^(\S+) (\d+) (.+)$/);
  assert(!seen.has(key(prompt)),prompt);
  seen.add(key(prompt));
  return [i,(i%5<3?1:2),limit,+limit>=48?'long':+limit<=12?'short':'medium',scene,prompt].join('\t');
});
const header='#v3\t'+seed+'\tbatch,id,workspace,limit,style,scene,prompt\n';
for(const [file,group] of [[path.join(dir,'0102-replay97.tsv'),false],[path.join(__dirname,'mixed.tsv'),true]]){
  const tsv=header+rows.map((r,i)=>(group?ids[i]:i)+'\t'+r+'\n').join('');
  if(fs.existsSync(file))assert.equal(fs.readFileSync(file,'utf8'),tsv);
  else fs.writeFileSync(file,tsv,{flag:'wx'});
}
console.log(seed,rows.length,'prompts verified');
