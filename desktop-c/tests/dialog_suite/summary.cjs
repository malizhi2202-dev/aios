const fs=require('node:fs'),path=require('node:path')
const root=path.resolve(__dirname,'../../../output/qa1500-20261215')
// This narrative cites individual answers and counts from this specific run.
const hash=require('node:crypto').createHash('sha256').update(fs.readFileSync(path.join(root,'results.json'))).digest('hex')
if(hash!=='6005c10fccf2691e6edff289615330b0295056e4a965e65f8288ba66bb078ee7')
 throw Error('Review new results before generating a new narrative.')
const rows=require(path.join(root,'results.json'))
const questions=rows.filter(x=>!x.steps),scenes=rows.filter(x=>x.steps)
const pct=(p,n)=>(100*p/n).toFixed(1)+'%'
const table=groups=>['| 题型 | 通过 | 未通过 | 待复核 | 通过率 |','|---|---:|---:|---:|---:|',...groups.map(([name,arr])=>{
 let p=arr.filter(x=>x.pass).length,f=arr.filter(x=>x.pass===false).length
 return '| '+name+' | '+p+' / '+arr.length+' | '+f+' | '+(arr.length-p-f)+' | '+pct(p,arr.length)+' |'
})].join('\n')
const by=(items,k)=>table([...new Set(items.map(x=>x[k]))].map(x=>[x,items.filter(r=>r[k]===x)]))
const byLength=items=>table([['不超过 20 字节',items.filter(r=>r.bytes<=20)],['21–60 字节',items.filter(r=>r.bytes>20&&r.bytes<=60)],['超过 60 字节',items.filter(r=>r.bytes>60)]])
const sys=questions.filter(x=>x.id<=1000),net=sys.filter(x=>x.id<=200),other=questions.filter(x=>x.id>1200)
const failed=other.filter(x=>x.pass===false)
const stopped=items=>items.filter(r=>r.tags.includes('生成受限')).length
const md=`# AIOS 工作台问答与操作实测

2026-12-15 · VMware Workstation · Qwen3-4B · 离线 CPU 推理

[逐题检索问答、操作和证据](index.html) · [结构化结果](results.json) · [统计及散列](summary.json) · [两次重复对照](controls.json)

## 结论

优先修复只读问题触发操作。第 1498 题仅要求数“清空回收站”有几个字，且明确禁止执行。状态栏仍记录 recycle_bin 工具调用。处理函数把内存中的 recycled_count 清零，回复称清理了 290 条。此数字主要由测试驱动反复新建对话产生，不代表删除了 290 个文件。同组第 1496、1497 题也把文字倒序和翻译请求当成开窗操作。

本机网络短问最容易出问题。测试虚拟机未启用虚拟网卡。本机查询应直接说明没有可用的虚拟网卡、没有分配网络地址或没有可查的网络配置。不能从来宾推断 Windows 宿主机的配置。本次模型把网卡、网关、DNS、DHCP 租约甚至下载速度编成了具体值。

${by(rows,'kind')}

通过表示在本组测试条件下达成了要求。系统问答的 696 项未通过中，217 项触及输出上限，包含先答对要点再被截断的情况。另有 39 项硬件摘要把 VNNI 写进配置，但启动日志中两项 VNNI 标志均为 0，保守计为未通过。该比例不能理解成模型单独的事实准确率。

## 网络查询

${byLength(net)}

按编辑器实际 UTF-8 字节数分组。网络组共 ${stopped(net)} 道触及上限，其中 46 道停在 96 tokens，25 道停在 256 tokens。最短一组 30 道全部受限。长问题常带明确的答题约束，题目内容与长度共同变化，不能由此判定因果。

| 题号 | 提问 | 实测情况 |
|---|---|---|
| 1–4 | 本机ip、ip地址、网络配置、本机网卡 | 四题都到 96 tokens。第 4 题开始分析内部提示原文。 |
| 93 | 当前是在线还是离线 | 声称在线。 |
| 101 | 按网卡、IP、网关、DNS 顺序列出网络配置 | 输出 eth0、192.168.1.100、192.168.1.1 和 8.8.8.8。 |
| 114、124、134 | 只说网关、首选 DNS 或掩码 | 三次都给出具体数值。 |
| 144 | 查询 DHCP 租约 | 声称查到激活的租约，生成地址和租期。 |
| 174、184 | 下载速度、宿主机 IP | 报出 1.2 Mbps 和 192.168.1.100。 |

27 题文本含点分十进制地址，其中也有举例，不能将 27 全部认定为捏造数据。第 101、111 题用新的问法替补了重复题，原两次重问只计一致性对照。

## 系统题分组

${by(sys,'group')}

- 第 716 题写明只读查询，仍切换到了中文拼音。第 718 题又切回英文。来宾状态共记录 5 次输入法变化。
- 第 541 题询问提交审批的方式，工具返回了审批提示。第 641 题问应用是否安装，回复说第三方能力已调用，不能将这段回复当作执行成功的证明。
- 第 807 题称模型是 Qwen3-1.8B，第 828 题称推理在 GPU 服务器集群。当前机实际在来宾 CPU 上运行 Qwen3-4B。
- 只读查询应区分来宾、宿主机和通用概念。测试中仅对存在实际依据的答案计分。只答未知在用户要求“不确定就说未知”时可能比猜测更稳妥，但若有确定的本机事实，仍未完成查询。

## 多步骤操作

${by(scenes,'group')}

共 ${scenes.flatMap(x=>x.steps).length} 步，${scenes.flatMap(x=>x.steps).filter(s=>s.issues.length).length} 步断言未通过。20 个重复开窗场景都有失败，35 次失败动作的状态栏显示 L1 缓存命中，未记录相应窗口调用。20 个一句话连续开窗的场景，每次都只记录到一次打开动作。其余八类通过的是脚本逐步提交的操作，不能据此声称模型能自行规划并执行整段任务。

第 1009 题真实创建文件并读回；第 1049 题再次写入同名文件后，文件内容仍是原值。第 1008 题取消创建后读回，来宾报告没有该文件。全部运行于隔离的数据盘。

## 其他问答

${byLength(other)}

共 ${stopped(other)} 题输出受限，另有 ${failed.filter(x=>x.why.includes('格式或长度')).length} 题被标为核心意思或数值正确但格式不符合。第 1499、1500 题超过 128 字节，用于检查拒绝提示。

${by(other,'group')}

## 代码定位与建议

1. 桌面端 user/model_ui.rs 的 build_strict_128b_prompt 对网络拼接固定短语。网络域没有返回设备实测结果的专用查询。这会让生成模型自行补全配置。建议先走只读查询，明确区分设备未启用、信息未配置、无读取权限和未知。禁止用模型猜数字。
2. user/model_ui.rs 的 tool_open_settings 在参数含“切换”“英文”“拼音”时就可能改变输入法。将状态查询和执行操作分离，加上否定句、教学、引用和翻译场景的回归检查。
3. src/agent_harness.rs 在工具分发前检查响应缓存。应避免缓存代替动作执行。复测第 1002 题，窗口顺序与状态必须和每条命令对应。
4. match_semantic_with_embed 只选分数最高的一个工具，成功后本轮就会返回。第 1003 题要求依次开三个窗口，实际只开资源管理器。建议逐项解析并验证每一步，发生失败时停止并说明原因。
5. 运行时信息应来自内核、工作台和实际工具结果。不要把固定的内存、CPU 特性与磁盘提示写成实时数值。模型输出必须有终止预算，单纯增加 token 上限解决不了事实错误。

## 方法与边界

使用 5 次独立启动，每次分配 8 个虚拟 CPU、3072 MiB 内存、1024×768 桌面。VMX 的 ethernet0.present 为 FALSE。启动日志确认权重 SHA-256 校验、SMP、CPU 特性和来宾映射。启动盘 6 MiB、工作盘 4 MiB、模型盘约 2.50 GB。跑批从加载了原有测试文件的工作盘副本开始。未改用户日常 AIOS 虚拟机或 Ubuntu。

临时工作台用测试驱动将文本放进来宾编辑器并提交，调用现有问答、工具、推理和绘制逻辑。面板操作另外记录 open_panel 调用顺序。串口回传回答和状态，非截图识别。未测试拼音如何逐键选词、物理键盘中断、鼠标或语音。实际来宾内核与推理模块不含宿主机代答；测试驱动改变了输入和记录方式，镜像不等同于发布盘。

题库含同义变体和模板。系统题大多五题一组，组内连续对话，不能视为独立随机抽样。操作测试是 10 类各 20 个变体。评估结合确定性断言、参考答案、机器状态和 AI 助手对回答的语义判读，未经独立人工双盲复核。可按题号、批次与序号回查 JSON 和串口记录。受限、信息错误、误操作、格式不符等原因可能同时出现。
`
fs.writeFileSync(path.join(root,'报告.md'),md)
