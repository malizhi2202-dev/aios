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
  // Extend an exhausted pool without changing any previously valid draws.
  if (!valid.length && name === '科普' && style === 'medium') {
    for (const prompt of [
      '为什么一杯冰水放在桌上，杯子外面会有小水珠？',
      '给小学生解释纸飞机为什么会滑翔，附一个对比实验。',
      '为什么山谷里能听到回声，开阔草地上却很难听到？',
      '自行车反光片没有电池，晚上为什么看起来很亮？',
      '怎么用手电筒和纸板演示影子的大小变化？',
      '海边白天为什么常有风吹向陆地？用两句话解释。',
    ]) {
      if (Buffer.byteLength(prompt)<=128 && !seen.has(normalize(prompt))) valid.push(prompt);
    }
  }
  if (!valid.length && name === '图表' && style === 'medium') {
    for (const prompt of [
      '两个城市人口相差很大，怎样画图比较人均用水量？',
      '一周的气温记录缺了周三，折线图怎样标明缺测？',
      '用图展示公交车到站时间的波动，如何突出迟到的班次？',
      '某饼图各项合计超过百分之百，先排查哪些问题？',
      '如何让色觉障碍读者也能区分图上的三条路线？',
      '想比较不同年级的阅读时长分布，推荐一种图并说明理由。',
    ]) {
      if (Buffer.byteLength(prompt)<=128 && !seen.has(normalize(prompt))) valid.push(prompt);
    }
  }
  if (!valid.length && name === '编程' && style === 'brief') {
    for (const prompt of [
      'Why does zip stop at the shorter list in Python?',
      'Show a stable sort of tasks by priority.',
      'How can I count empty lines while streaming a file?',
      'When should a Python function return None?',
      'Explain shallow copy with a nested list.',
      'How do I remove duplicates and preserve order?',
    ]) {
      if (Buffer.byteLength(prompt)<=128 && !seen.has(normalize(prompt))) valid.push(prompt);
    }
  }
  if (!valid.length && name === '网络' && style === 'medium') {
    for (const prompt of [
      '视频通话有回声又卡顿，如何分别判断声音和网络问题？',
      '同一个网站手机能打开，电脑打不开，先检查哪两项？',
      '搬家后书房的无线网络总断线，怎样定位信号盲区？',
      '家里两个人同时上传视频，游戏延迟突然变高，为什么？',
      '网页改版后仍显示旧图片，如何判断是浏览器缓存还是服务器的问题？',
    ]) {
      if (Buffer.byteLength(prompt)<=128 && !seen.has(normalize(prompt))) valid.push(prompt);
    }
  }
  if (!valid.length && name === '教学' && style === 'medium') {
    for (const prompt of [
      '如何用折纸向小学生演示两个分数大小相同？',
      '学生能背公式却不会解题，怎样安排一次课堂练习？',
      '小组讨论时只有一个人在说话，老师怎样引导其他人参与？',
      '给听不懂抽象概念的学生设计一个学习浮力的小实验。',
      '如何用一道课末小测判断学生是否理解平均数？',
    ]) {
      if (Buffer.byteLength(prompt)<=128 && !seen.has(normalize(prompt))) valid.push(prompt);
    }
  }
  if (!valid.length && name === '环保' && style === 'medium') {
    for (const prompt of [
      '学校食堂想减少剩饭，怎样记录一周的浪费情况？',
      '缺水的社区花园怎么给植物浇水更省水？',
      '小区回收桶总有人投错，怎样改进分类提示？',
      '周末市集要减少一次性餐具，怎样设计归还流程？',
      '办公室想减少空调耗电，该从哪些习惯开始改？',
    ]) {
      if (Buffer.byteLength(prompt)<=128 && !seen.has(normalize(prompt))) valid.push(prompt);
    }
  }
  if (!valid.length && name === '运动' && style === 'medium') {
    for (const prompt of [
      '四支球队打单循环赛，只有一块场地，怎么安排对阵顺序？',
      '社区接力赛有两名计时员，遇到读数不一致该怎么记录？',
      '羽毛球社只有两块场地，十二位同学怎样轮换双打？',
      '下雨后篮球社改在教室活动，设计一个战术讨论游戏。',
      '怎样给盲人观众用两句话解说一次足球角球配合？',
    ]) {
      if (Buffer.byteLength(prompt)<=128 && !seen.has(normalize(prompt))) valid.push(prompt);
    }
  }
  if (!valid.length && name === '办公' && style === 'medium') {
    for (const prompt of [
      '会议结论经常没人跟进，怎样改进纪要里的任务栏？',
      '团队共享文件夹里有三个终稿，怎样统一版本命名？',
      '办公室有两台共用投影仪，借用登记表需要哪些字段？',
      '跨时区同事无法同时参会，如何收集大家对议案的意见？',
      '两场培训预订了同一间会议室，写一条协调消息。',
    ]) {
      if (Buffer.byteLength(prompt)<=128 && !seen.has(normalize(prompt))) valid.push(prompt);
    }
  }
  if (!valid.length && name === '排障' && style === 'medium') {
    for (const prompt of [
      '打印机能打测试页，电脑发出的任务却一直排队，先查什么？',
      '视频会议里只有我听不到声音，如何逐步检查输出设备？',
      '相机能看到照片，插到电脑上却找不到文件，怎样排查？',
      '鼠标在桌面上偶尔跳动，如何判断是不是垫子的问题？',
      '显示器接上笔记本后提示无信号，怎样区分线缆和设置问题？',
      '一个表格在两台电脑上显示的日期不同，应该检查哪些设置？',
    ]) {
      if (Buffer.byteLength(prompt)<=128 && !seen.has(normalize(prompt))) valid.push(prompt);
    }
  }
  if (!valid.length && name === '网络' && style === 'medium') {
    for (const prompt of [
      '家里换了路由器，旧打印机连不上无线网络，该查哪些设置？',
      '电脑插网线比用无线网络慢，怎样找出原因？',
      '同一个视频每天晚上都要缓冲，怎样记录网络状况供排查？',
      '手机连接公共无线网络却没跳出登录页，先检查什么？',
      '家里有访客要上网，如何让他们无法访问共享文件？',
      '两台电脑传文件忽快忽慢，怎样区分磁盘和网络的影响？',
    ]) {
      if (Buffer.byteLength(prompt)<=128 && !seen.has(normalize(prompt))) valid.push(prompt);
    }
  }
  if (!valid.length && name === '园艺' && style === 'medium') {
    for (const prompt of [
      '阳台只有上午有阳光，香草盆栽该怎样摆放？',
      '两盆番茄同时播种却长得不一样，怎么记录条件找原因？',
      '准备出门一周，怎样提前测试花盆的自动吸水装置？',
      '旧花盆底部总积水，换盆前要检查哪些地方？',
      '想把一株薄荷分给三位朋友，怎样分株和养护？',
      '小院里的落叶怎样做成腐叶土，什么时候能用？',
    ]) {
      if (Buffer.byteLength(prompt)<=128 && !seen.has(normalize(prompt))) valid.push(prompt);
    }
  }
  if (!valid.length && name === '运动' && style === 'medium') {
    for (const prompt of [
      '五人制足球赛积分相同，如何按净胜球和进球数排出名次？',
      '校运会跳远比赛有三次试跳，帮忙设计一张裁判记录表。',
      '第一次看棒球比赛，怎么看懂记分牌上的局数和出局数？',
      '给新加入的队员解释排球场上六个位置怎样轮转。',
      '公园定向比赛担心选手跟跑，怎样设计分批出发的规则？',
      '用一个比分例子说清楚网球抢七局什么时候交换场地。',
    ]) {
      if (Buffer.byteLength(prompt)<=128 && !seen.has(normalize(prompt))) valid.push(prompt);
    }
  }
  if (!valid.length && name === '文化' && style === 'medium') {
    for (const prompt of [
      '给外国朋友解释春节为什么要贴春联，举一副常见的例子。',
      '博物馆展签上的青花和釉里红有什么区别？',
      '给小学生介绍皮影戏，说明演出需要哪些道具。',
      '怎样向第一次看京剧的人解释脸谱的作用？',
      '用三个例子介绍端午节各地不同的习俗。',
    ]) {
      if (Buffer.byteLength(prompt)<=128 && !seen.has(normalize(prompt))) valid.push(prompt);
    }
  }
  if (!valid.length && name === '摄影' && style === 'medium') {
    for (const prompt of [
      '拍夜景时远处路灯变成星芒，怎样让光点更圆？',
      '在玻璃展柜前拍照总能看到自己的倒影，如何避开？',
      '傍晚拍跑步的人，怎么让背景模糊又保留人物轮廓？',
      '我想拍一组老街的照片，怎样安排远景和细节？',
      '室内拍白纸总是发灰，如何调整曝光？',
    ]) {
      if (Buffer.byteLength(prompt)<=128 && !seen.has(normalize(prompt))) valid.push(prompt);
    }
  }
  if (!valid.length && name === '社区' && style === 'medium') {
    for (const prompt of [
      '小区共享工具箱经常缺零件，如何登记借还？',
      '社区想开办周末修伞摊，怎样安排志愿者和物料？',
      '楼道里有人堆放快递纸箱，请写一条友善的提醒。',
      '邻里交换闲置物品，如何避免同一件物品重复预约？',
      '楼下公共花园需要轮流浇水，怎样设计值班表？',
    ]) {
      if (Buffer.byteLength(prompt)<=128 && !seen.has(normalize(prompt))) valid.push(prompt);
    }
  }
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
