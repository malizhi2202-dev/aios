// Deterministic, append-only workloads for the Windows Qwen inference path.
// node tools/New-InferenceSet.cjs [seed]     (run from the repository root)
const fs = require('node:fs');
const crypto = require('node:crypto');
const dir = 'docs/benchmark/inference-sets';
const seed = process.argv[2] ?? crypto.randomBytes(8).toString('hex');
if (!/^[a-zA-Z0-9_-]{1,48}$/.test(seed)) throw Error('invalid seed');
let counter = 0;
function pick(a) {
  const hash = crypto.createHash('sha256').update(seed + '/' + counter++).digest();
  return a[hash.readUInt32LE() % a.length];
}
function shuffle(a) {
  const pool = a.slice(), result = [];
  while (pool.length) result.push(pool.splice(pick(pool.map((_, i) => i)), 1)[0]);
  return result;
}
// Each scene has a choice of subjects and an independent, contextual task.
// Grow this bank when new application scenarios become available.
const bank = [
  ['科普','彩虹|月食|潮汐|海市蜃楼|极光','给小学生解释{题}的成因，举个生活例子','What causes {en}?','rainbows|lunar eclipses|tides|mirages|auroras'],
  ['编程','递归|闭包|哈希表|二分查找|迭代器','用 Python 演示{题}，写出输入和预期输出','Give a simple use of {en}.','recursion|closures|hash tables|binary search|iterators'],
  ['文案','读书会|摄影展|音乐节|义卖会|运动会','周六下午有{题}，写一条招募志愿者的通知','Write a tagline for {en}.','a book club|a photo show|a festival|a fair|a sports day'],
  ['排障','打印机|投影仪|蓝牙耳机|摄像头|键盘','电脑找不到{题}，按先易后难列检查步骤','Why might {en} stop working?','a printer|a projector|a headset|a webcam|a keyboard'],
  ['环保','旧书|纸箱|旧衣服|玻璃瓶|咖啡渣','社区收了很多{题}，请设计两种再利用办法','How could we reuse {en}?','books|boxes|clothes|bottles|coffee grounds'],
  ['计划','露营|观鸟|徒步|骑行|野餐','周末打算去{题}，请列出必备品和雨天备选','What should I pack for {en}?','camping|birding|hiking|cycling|a picnic'],
  ['教学','分数|概率|对称|负数|面积','用纸牌讲解{题}，再给一道检验理解的练习','Explain {en} to a child.','fractions|probability|symmetry|negative numbers|area'],
  ['办公','周报|会议纪要|项目简报|交接单|采购单','设计一份{题}模板，标出必须由负责人填的项','Outline {en}.','a report|meeting notes|a brief|a handover note|an order'],
  ['园艺','薄荷|罗勒|绿萝|吊兰|芦荟','窗台光照不足，{题}叶片发黄，该如何排查','How do I grow {en}?','mint|basil|pothos|spider plants|aloe'],
  ['创作','灯塔|月亮|沙漏|风筝|雨伞','以{题}为线索写一个有反转的微型故事','Write a haiku about {en}.','a lighthouse|the moon|an hourglass|a kite|an umbrella'],
  ['翻译','请稍候|辛苦了|改天见|请慢用|别客气','把“{题}”译成英文，区分口语和正式用法','Translate "{en}" into Chinese.','one moment|nice work|see you|enjoy|no problem'],
  ['数据库','索引|主键|外键|事务|视图','用学生选课表解释{题}，给出简短 SQL 示例','Why use {en} in SQL?','indexes|primary keys|foreign keys|transactions|views'],
  ['饮食','豆腐|南瓜|蘑菇|西红柿|萝卜','只用一口锅，怎么用{题}给两人做一份晚餐','Suggest a dish with {en}.','tofu|pumpkin|mushrooms|tomatoes|radish'],
  ['数据分析','中位数|均值|众数|方差|极差','考虑样本 2,3,3,4,98，求{题}并解释含义','Define {en} in statistics.','median|mean|mode|variance|range'],
  ['产品设计','闹钟|日历|笔记|相册|词典','为视力不好的用户改进{题}应用，提出两点','How might {en} help a student?','an alarm|a calendar|a notebook|a gallery|a dictionary'],
  ['文化','端午节|元宵节|春节|中秋节|重阳节','向交换生介绍{题}，包括一种习俗及其寓意','Describe {en} briefly.','Dragon Boat Festival|Lantern Festival|Chinese New Year|Mid-Autumn Festival|Double Ninth Festival'],
  ['客服','快递延误|包装破损|尺码不符|重复发货|缺少配件','顾客反馈{题}，拟一段道歉并询问必要信息','Reply politely about {en}.','a delay|damage|a wrong size|a duplicate|a missing part'],
  ['运动','游泳|慢跑|滑冰|瑜伽|乒乓球','新手想学{题}，设计首节课的步骤与目标','Explain the basics of {en}.','swimming|jogging|skating|yoga|table tennis'],
  ['网络','域名|路由器|缓存|带宽|延迟','结合打开网页的过程，说明{题}起什么作用','What is {en}?','a domain|a router|a cache|bandwidth|latency'],
  ['摄影','构图|光圈|快门|白平衡|曝光','拍夜景时如何调整{题}，给出一个具体例子','Explain {en} in photography.','composition|aperture|shutter speed|white balance|exposure'],
];
// The earlier revisions are available for replay in an empty archive
// containing just the preceding sets, in their original order.
const version = process.argv[3] === '--v1' ? 1 : process.argv[3] === '--v2' ? 2 : 3;
if (version >= 2) bank.push(
  ['物流','图书|茶叶|陶瓷|鲜花|玻璃杯','打包寄送{题}，比较两种包装方法和成本','How should I pack {en}?','books|tea|pottery|flowers|glasses'],
  ['阅读','寓言|游记|散文|诗歌|小说','给阅读小组设计两道关于{题}写法的讨论题','What makes {en} interesting?','a fable|a travelogue|an essay|a poem|a novel'],
  ['声音','回声|噪声|共振|音调|音色','以音乐教室里的现象解释{题}，举两个例子','Explain {en} in one sentence.','an echo|noise|resonance|pitch|timbre'],
  ['信息整理','错题|票据|相片|文献|食谱','为一百份{题}设计分类法，演示一次查找','How do you organize {en}?','mistakes|receipts|photos|papers|recipes'],
  ['实验设计','水温|光照|湿度|风速|气压','研究{题}对蒸发的影响，说明要控制哪些变量','How do you measure {en}?','water temperature|light|humidity|wind speed|air pressure'],
  ['展览','竹编|书法|剪纸|木雕|刺绣','给第一次接触{题}的游客写展签，配一个提问','Describe {en} to a visitor.','basketry|calligraphy|paper cutting|wood carving|embroidery'],
  ['社区','图书角|活动室|菜园|游乐场|停车区','社区新增{题}，写一条开放公告，提醒文明使用','Suggest a rule for {en}.','a library|a lounge|a garden|a playground|a car park'],
  ['格式转换','日期|姓名|地址|邮箱|邮编','用示例说明如何把{题}列表从 CSV 转成 JSON','Give a JSON example with {en}.','dates|names|addresses|emails|postal codes'],
  ['语言学习','动词|名词|形容词|副词|介词','给初学者设计一道英语{题}填空题，附答案','Give two examples of {en}.','verbs|nouns|adjectives|adverbs|prepositions'],
  ['时间管理','复习|家务|阅读|写作|整理','晚饭后有九十分钟，帮我安排{题}和两次休息','Plan an hour of {en}.','revision|chores|reading|writing|tidying'],
  ['出行','地铁|公交|步行|轮渡|共享单车','游客第一次到陌生城市，介绍{题}出行的利弊','Give a travel tip for {en}.','the subway|a bus|walking|a ferry|bike sharing'],
  ['图表','柱状图|折线图|饼图|散点图|箱线图','判断{题}能否展示逐月销量趋势，并推荐替代图表','When would you use {en}?','a bar chart|a line chart|a pie chart|a scatter plot|a box plot'],
);
if (version >= 3) bank.push(
  ['家居','书桌|衣柜|沙发|鞋架|餐桌','小户型放置{题}时，如何兼顾采光和通行空间','Where should I place {en}?','a desk|a wardrobe|a sofa|a shoe rack|a table'],
  ['天文','火星|木星|水星|土星|金星','比较{题}和地球的两个差异，给天文社做科普','Describe {en} from space.','Mars|Jupiter|Mercury|Saturn|Venus'],
  ['面试','团队合作|沟通|自学|领导力|执行力','应聘实习岗位，怎么用社团经历说明{题}能力','Ask an interview question about {en}.','teamwork|communication|learning|leadership|execution'],
  ['节能','空调|冰箱|洗衣机|热水器|照明','合租公寓想省电，给出两条合理使用{题}的建议','How can I save energy with {en}?','AC|a fridge|a washer|a water heater|lighting'],
);
fs.mkdirSync(dir, { recursive: true });
const previous = fs.readdirSync(dir).filter(f => f.endsWith('.tsv')).sort();
const normalize = q => q.normalize('NFKC').toLowerCase().replace(/[\s\p{P}]/gu,'');
const seen = new Set(), mixes = new Set();
const signature = groups => [...new Set(groups)].sort().join('/');
for (const f of previous) {
  const [header,...rows] = fs.readFileSync(dir+'/'+f,'utf8').trimEnd().split(/\r?\n/);
  if (header.split('\t')[1] === seed) throw Error('seed already archived');
  const groups = [];
  for (const row of rows) {
    const fields = row.split('\t');
    seen.add(normalize(fields[6]));
    groups.push(fields[5]);
  }
  mixes.add(signature(groups));
}
let scenes;
for (let i = 0; i < 128; i++) {
  scenes = shuffle(bank).slice(0,version >= 3 ? 32 : 16);
  if (!mixes.has(signature(scenes.map(s => s[0])))) break;
  scenes = null;
}
if (!scenes) throw Error('expand scenario bank');
function question(scene, style) {
  const [name, words, task, english, terms] = scene;
  const options = [];
  for (const [i,word] of words.split('|').entries()) {
    const detail = task.replace('{题}', word);
    if (style === 'brief') {
      const prompt = english.replace('{en}',terms.split('|')[i]);
      options.push(prompt);
      if (version >= 2) {
        for (const extra of [' Use simple words.', ' Answer in Chinese.', ' Give an example.', ' Be concise.'])
          options.push(prompt+extra);
      }
    } else if (style === 'short') {
      for (const prompt of ['聊聊{题}？','{题}是啥？','咋理解{题}？','介绍下{题}。','能介绍{题}吗？','{题}有啥特点？'])
        options.push(prompt.replace('{题}',word));
    } else {
      const endings = style === 'long'
        ? ['。分点写，控制在三句内。','。指出一个常见误区。','。请先说结论，再说理由。','。语言自然，不使用术语。','。最后附一句简短的总结。','。用一句话概括核心思路。']
        : ['。','，好吗？','，请简答。','，按条列出。'];
      if (version >= 2 && style === 'long') {
        for (const intro of ['请帮我准备一个课堂展示，','我在整理一份入门指南，','今天的小组任务是'])
          for (const end of ['，请尽量精炼。','，用简短的中文回答。'])
            options.push(intro+detail+end);
      }
      for (const end of endings) options.push(detail+end);
    }
  }
  const valid = options.filter(q => Buffer.byteLength(q)<=128 && !seen.has(normalize(q)));
  if (!valid.length) throw Error('expand '+name+'/'+style+' bank');
  const q = pick(valid);
  seen.add(normalize(q));
  return q;
}
const lines = [['#v'+version, seed, 'batch,id,workspace,limit,style,scene,prompt'].join('\t')];
const list = ['short','long','brief','medium','short','long','medium','brief',
  'brief','short','brief','short','long','medium','long','medium',
  'short','medium','long','brief','long','short','brief','medium',
  'medium','short','brief','long','short','long','medium','brief'];
let id = 0;
for (const [batch,width] of [1,1,1,1,2,2,4,4,8,8].entries()) {
  for (let lane=0;lane<width;lane++) {
    const scene = version >= 3 ? scenes[id] : scenes[(id + (id>=16 ? 5 : 0))%16];
    const style = list[id];
    const workspace = batch < 4 || batch === 9 ? 1 : id+2;
    const limit = [16,48,32,64][(id+batch*2)%4];
    lines.push([batch, id++, workspace, limit, style, scene[0], question(scene, style)].join('\t'));
  }
}
const file = dir + '/' + String(previous.length + 1).padStart(4,'0') + '-' + seed + '.tsv';
fs.writeFileSync(file, lines.join('\n')+'\n', {flag:'wx'});
console.log(file);
