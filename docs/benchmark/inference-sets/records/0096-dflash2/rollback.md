# 0096 回退至 MTP

单路吞吐下降 53.16%，2、4、8 路也全部下降。撤销本轮五层 DFlash2 在线前向、候选选择、主干特征采集分支、验证调度和环境变量。保留 0095 独立离线探针与 [0096 原始负收益记录](README.md)。复用原题及同一 K39 配置检查回退前后的 MTP 输出。

## 回退范围

操作前将工作树八个源文件与 [0096 摘要](source.sha256)逐项比对，全部相同。移除四个新增草稿模块及对应的构建树副本。只撤销 mod.rs、model.rs、waves.rs、waves/joint.rs 中与 0096 有关的改动。保留 0087–0095 的既有改动，未修改冻结的 CPU、CUDA 版本。已移除 Lab README 启用示例及测试启动器的草稿模式。历史日志解析工具仍可检查旧结果。原始模型权重文件没有删除。

[发布构建](revert-build.txt)重新生成常规 Lab 可执行文件。[Rust 测试](revert-test.txt)库测试 129 通过，另两项通过，6 忽略，无失败。与原 135 项通过相比减少的是被移除模块自带的四项测试。

## 复核

```powershell
$a96='docs/benchmark/inference-sets/records/0096-dflash2'
tools/Build-Qwen4Dx.cmd general
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --release --locked --offline --manifest-path aios-inference-lab/Cargo.toml --target-dir output/aios-lab
node $a96/run.cjs base4 two4 quad4 wide4
node $a96/check.cjs base4 two4 quad4 wide4
node $a96/rollback.cjs
```

命令按实测顺序记录。现存日志不覆盖，重跑需换用新编号。沿用 0096 全 Q8 的 K39、FP32 KV、16 词元公共前缀、相同线程和异步主干。每个档位回归一次，不据此声称相对原版 MTP 有加速。首字后吞吐按总解码词元数除以各批首字后时间之和计算。单路使用 34 题，并发使用其中前 32 题。与各自同档的 2 号 MTP 日志比对。检查的是生成一致性，不涉及其它精度、来宾系统或问答准确率。

| 路数 | 日志 | 输出一致 | 提议 / 接受 | 首字后 token/s | 整卡采样 |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | [base4](base4.txt) | 34/34 | 466 / 318 | 17.02 | [CSV](base4.csv) |
| 2 | [two4](two4.txt) | 32/32 | 181 / 145 | 19.52 | [CSV](two4.csv) |
| 4 | [quad4](quad4.txt) | 32/32 | 174 / 139 | 21.30 | [CSV](quad4.csv) |
| 8 | [wide4](wide4.txt) | 32/32 | 173 / 138 | 22.78 | [CSV](wide4.csv) |

[复核脚本](rollback.cjs)核对 130 次请求的输入、输出词元、长度、停止原因和每批提议及接受数，全部通过。发布程序中查不到 DFlash2 运行开关和候选日志标识，MTP 已生效。[详细统计](rollback.json)另含首字、总耗时、间隔及资源数据。维持回退。
