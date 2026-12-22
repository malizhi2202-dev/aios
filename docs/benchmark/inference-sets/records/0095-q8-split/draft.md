# 0095 专用草稿接入核对

本轮生成测试使用原有 MTP。下列数据只用于评估专用草稿的输入接口和显存预算。

依据 [RadixArk 模型说明](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)、[草稿配置](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/main/config.json)和[权重文件的 SHA-256](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/main/model.safetensors)。此草稿依赖目标模型提供嵌入、词表头和输入协议。没有复制外部推理代码、加载模型仓库 Python 文件或引入框架。发布方使用的目标量化、硬件和并发不同，不能把发布方成绩代入本机。

原站 API 的本机访问先出现[沙箱解析错误](hf-fetch.log)，出沙箱后连接超时。通过 HF 镜像对同名模型进行范围读取，只解析前 64 KiB 的 safetensors 目录，留存 [JSON 目录](draft-layout.json)。头部长度 8776 字节，加 8 字节长度标记和 BF16 数据段，预期文件长 790,326,352 字节。目录检查只验证结构，完整文件模式还要求 SHA-256 一致。用只有 64 KiB 的范围文件做[反例](truncated-check.txt)，完整检查正确拒绝。

```powershell
$a95='docs/benchmark/inference-sets/records/0095-q8-split'
node aios-inference-lab/dflash2-check.cjs --layout $a95/draft-layout.json
node aios-inference-lab/dflash2-check.cjs --weights undefined
```

[检查工具](../../../../../aios-inference-lab/dflash2-check.cjs) 根据本地目标配置和预期结构核对 81 个张量的名称、形状、BF16 类型和偏移连续性。[预算](draft-plan.json) 覆盖全部 395,158,784 个参数，合计 753.706 MiB，其中候选选择器约 243.5 MiB。单路 5 层各 2048 个位置、2 个 KV 头、每头 128 维，按 BF16 的 K 和 V 共 10 MiB 估算。使用 0095 实际热槽分配前的可用预算和每档 K 135 MiB、保留 128 MiB 计算。

| 路径 | 分配热点前 MiB | K39 后扣除保留空间 MiB | 若增加全 BF16 草稿与单路 KV，最多 K |
| --- | ---: | ---: | ---: |
| 原主干 | 5517 | 124 | 34 |
| 融合主干 | 5416 | 23 | 33 |

以上上限未含草稿激活、对齐和暂存。后续可先在 CPU 侧验证草稿投影并保留 K39，若迁移 GPU，需增加同 K、无专用草稿对照，单列因热点槽减少造成的开销。

## 接口缺口

* 目标模型 19、23、27、31、35 层是全注意力层，草稿 fc.weight 为 2048 × 10240。每层应提供 2048 维，但本地目标的四路残差合计 8192 维。依据[社区移植报告](https://gist.github.com/tom-doerr/a3893c7ad2ddfa6f631feca363580143)选择下一层的注意力输入作为候选，需通过草稿与主模型的真实接受率进一步核实。
* 草稿掩码 ID 248077 在目标词表范围内。本地 tokenizer_config.json 的 added_tokens_decoder 并未列出该 ID，不能靠文本编码推定其语义。需核对目标嵌入行并验证按 ID 直接构造输入。
* 尚未在 Lab 生成中运行专用草稿的五层注意力、卷积、候选选择器或跨步 KV 提交与回滚。不能从权重目录推算实际接受率。

## 独立诊断构建

0095-TAPS 在性能实验后单独构建，未替换主测速二进制。新增 Cargo 功能 dflash-probe，默认不编入。仅在编入功能、显式提供新输出路径、单路联合预填充时抓取一次。诊断文件包含处理过的输入特征，测试只用公开固定题，保存在忽略目录 output。仓库中只留固定题输出、形状和散列。

```powershell
$a95='docs/benchmark/inference-sets/records/0095-q8-split'
node aios-inference-lab/prepare.cjs
$env:RUSTFLAGS='-C target-cpu=native'
cargo build --release --offline --locked --manifest-path aios-inference-lab/Cargo.toml --features dflash-probe --bin aios-lab --target-dir output/aios-dflash-0095
Copy-Item -LiteralPath output/aios-lab/release/aios_dx12.dll -Destination output/aios-dflash-0095/release/aios_dx12.dll
node $a95/probe.cjs probe1
node $a95/project.cjs output/dflash2-radixark-cb9d9b2.safetensors output/dflash2-0095-probe1.f32
```

复跑时更换 probe1 后缀，避免覆盖输出。[构建记录](probe-build.txt)和[固定四题](probe1.txt)对应[抓取结果](probe-result.txt)。用零起始的第 20、24、28、32、36 层，取 attn_hyper_connection 混合后、注意力投影前的输入，按位置和层号顺序拼接。首批 5 个位置，各 10,240 个 FP32 值，四题输入、输出和停止原因与 guard1 一致。此处只验证抓取不改变输出，未与官方运行时的中间状态对齐。

## 完整权重与局部数值验证

首个整文件请求在 230 秒后超时，保留前 84,674,893 字节。以 HTTPS 范围读取其余 43 段，部分连接超时后重试。按偏移检查分段连续性，合并前按顺序计算 SHA-256，写入完成后再次校验。与发布方 SHA-256 一致。已逐项确认分段内容等于完整文件对应区间后清除重复分段。工作区保留 `output/dflash2-radixark-cb9d9b2.safetensors`，完整文件 790,326,352 字节，未纳入 Git。[完整检查结果](draft-weights.json)确认 81 个 BF16 张量均符合预期。原始数据来自发布方同名模型的 HF 镜像，未执行远程代码。

[离线输入投影](project.cjs)直接读取已核验的 fc.weight，一次解码一个 BF16 系数并用于 5 个真实位置。每个位置输入 10,240 维，输出 2,048 维，按 FP32 累加。[独立逐位置双精度复算](projection.json)共比较 10,240 个投影值，整体相对 L2 误差 9.4921 × 10⁻⁷，最大绝对误差 0.000581。未做官方实现的逐层差分；此结果只覆盖这批输入与第一步线性投影。仍需实现归一化、五层草稿前向、候选选择、提交与回滚并与现有 MTP 对照。
