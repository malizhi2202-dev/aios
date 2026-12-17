// A single transfer round. After freezing the predictors, author prompts
// independently of the first generator. The seed shuffles within styles.
const fs=require('node:fs'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const dir='docs/benchmark/inference-sets';
const seed=process.argv[2]??crypto.randomBytes(8).toString('hex');
assert(/^[0-9a-f]{16}$/.test(seed));
const pool={
 short:[
  ['物品','雨伞老往下滴水，咋办'],
  ['纠错','能帮我改下这句吗，己经到家。'],
  ['计算','一打半有几个？'],
  ['缩写','ETA 咋读，指啥？'],
  ['字谜','日和月拼成哪个字'],
  ['辨义','橙子和橙色有啥关系'],
  ['节奏','拍子总跟不上咋练'],
  ['观察','为啥车窗会起雾呀']
 ],
 medium:[
  ['排期','展厅十点开门，我得提前半小时到，路上要四十分钟。几点走？'],
  ['润色','群里发“你又漏填了”有点冲，换个说法，保留提醒。'],
  ['转换','帮我把七点一刻、下午四点半都改成二十四小时制。'],
  ['分词','“乒乓球拍卖完了”可能有两种意思，各自怎么断句？'],
  ['总结','抓一下重点，设计稿已通过，文案待改，演示延到周四。'],
  ['反例','有人说会飞的全是鸟，找两个反例反驳他。'],
  ['检索','从订单串 AB7已付、CC8待付、DX2已付 中挑出已付编号。'],
  ['用词','I am boring 和 I am bored 用法差在哪儿，举个情境。']
 ],
 long:[
  ['交接','明天我休假，小陈值班，若投影仪没送到就先用白板。替我给他留个简短便条。'],
  ['脚本','在 Python 里有个字符串列表，想忽略大小写去重，还得保留原拼写和顺序。代码怎么写？'],
  ['约束','三件事得排个序，调光要在拍照前，布景又得在调光前。列出顺序并说明原因。'],
  ['循环','我写了循环往空列表里追加同一个字典，结果每一项都跟着变了。哪里出了问题？'],
  ['数据','取件柜记录为东区三件、西区五件、东区两件。合并同区后给我一个 JSON 对象，省略说明。'],
  ['协商','约好今晚排练，同伴临时有事，我想改到周末又怕他没空。替我写条消息，语气自然点。'],
  ['取舍','两个背包，一个轻却没侧袋，一个略重但能放水瓶。每天骑车通勤，怎么选？说下理由。'],
  ['推理','袋里只有黑白两色袜子，闭眼至少摸出多少只才能保证有两只同色？讲给孩子听。']
 ],
 brief:[
  ['sql','Show SQL to count orders per city in a table named orders.'],
  ['换算','Convert 2 h 15 min to seconds. Show the arithmetic.'],
  ['写作','Open a short mystery with a missing violin and a ticket stub.'],
  ['通知','Draft a sign for a lift that only goes up to floor six.'],
  ['改写','Make this active voice. The maps were printed by Sam.'],
  ['排序','Sort these by length, shortest first. olive, fig, peach, pear.'],
  ['命名','Suggest three variable names for time since the last save.'],
  ['类比','How is a queue like a line at a bakery? Use one concrete example.']
 ]
};
const norm=x=>x.normalize('NFKC').toLowerCase().replace(/[\s\p{P}]/gu,'');
const seen=new Set(),previous=fs.readdirSync(dir).filter(x=>x.endsWith('.tsv')).sort();
for(const file of previous){
 const [head,...rows]=fs.readFileSync(dir+'/'+file,'utf8').trimEnd().split(/\r?\n/);
 assert.notEqual(head.split('\t')[1],seed);
 for(const r of rows)seen.add(norm(r.split('\t')[6]));
}
const styles=['short','long','brief','medium','short','long','medium','brief','brief','short','brief','short','long','medium','long','medium','short','medium','long','brief','long','short','brief','medium','medium','short','brief','long','short','long','medium','brief'];
const lines=[['#transfer1',seed,'batch,id,workspace,limit,style,scene,prompt'].join('\t')];
let id=0;
for(const [batch,w] of [1,1,1,1,2,2,4,4,8,8].entries()){
 for(let j=0;j<w;j++,id++){
  const style=styles[id],bank=pool[style];
  const pick=crypto.createHash('sha256').update(seed+'/'+id).digest().readUInt32LE()%bank.length;
  const [[scene,q]]=bank.splice(pick,1);
  assert(q.length>0 && Buffer.byteLength(q)<=128&&!/[\t\r\n]/.test(q)&&!seen.has(norm(q)),q);
  seen.add(norm(q));
  lines.push([batch,id,batch<4||batch===9?1:id+2,[16,48,32,64][(id+batch*2)%4],style,scene,q].join('\t'));
 }
}
assert.equal(id,32);
const file=dir+'/'+String(previous.length+1).padStart(4,'0')+'-'+seed+'.tsv';
fs.writeFileSync(file,lines.join('\n')+'\n',{flag:'wx'});
console.log(file);
