# Tensor 单分支验证实验

Windows x64 宿主，RTX 5070 Laptop，Qwen3-4B-Instruct-2507 Q4_K_M，Tensor 默认 FP32 KV，贪心选择。使用 PowerShell 7、Node、nvidia-smi 和可离线构建的 Rust 工具链。所有生成源码、程序和运行文件只写入新建的 output 子目录。生产代码保持不变。

## 复现实验

仓库根目录执行，每次使用新的运行目录名。命令失败时保留原路径和日志。旧版本独立验证使用工作区保留的 output/engine-next-1216/verified-target/workload.exe，SHA-256 为 6B9AAF803AB3F18CE103FDF60D4728D6C5066D7118975AFA323EE1FCE00B3CB8。没有旧二进制时仍可运行主实验与报告，跳过控制组复核，无法用 archive.cjs 建立包含独立核对的新归档。

```powershell
$run='tensor-branch-repeat'
$dir="output/$run"
node tools/tensor-branch/build.cjs $run
$env:AIOS_CPU_THREADS='12'
$env:AIOS_CPU_REPACK='1'
$env:AIOS_PINNED='1'
$env:AIOS_DISABLE_GRAPHS=$null
$model='models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
foreach($tag in 'tree','branch','base'){
  $env:SPEC_TEST=$tag
  & "$dir/bench.exe" $model tensor docs/benchmark/inference-sets/0007-da9ad04f21423bbf.tsv 1 > "$dir/smoke-$tag.log" 2> "$dir/smoke-$tag.err"
  if($LASTEXITCODE){throw $tag}
}
./tools/tensor-branch/run.ps1 -Run $run -SetPath docs/benchmark/inference-sets/0012-6ab6fffc0ecde1a9.tsv
node tools/tensor-branch/summary.cjs $run
node tools/tensor-branch/report.cjs $run
& ./output/engine-next-1216/verified-target/workload.exe $model tensor (Get-Content "$dir/set.txt") 1 > "$dir/control.log" 2> "$dir/control.err"
$env:CARGO_TARGET_DIR=(Resolve-Path $dir).Path+'/test-target'
$env:RUSTFLAGS='-C target-cpu=native'
Push-Location "$dir/engine"
cargo test --locked --offline --lib --features host *> ../host-test.log
cargo test --locked --offline --lib --no-default-features *> ../no-default-test.log
Pop-Location
```

独立新测省略 -SetPath，在构建后生成新题。新题首次归档才执行 `node tools/tensor-branch/archive.cjs $run`。脚本核对旧题与控制组输出后在题集 records 下新建专用目录。-Start 只用于延续尚未启动的轮次，已有日志不覆盖。

## 算法边界

- greedy 关闭推测。base 使用原有查找、请求内历史和后继预测。branch 使用本请求已有预测或上下文找不同的首猜。short 使用部分层的结果替换首猜。tree 把部分层的结果放到原候选链之外的第二条分支。所有路径完整验证后才提交 token。
- 仅当剩一个活跃请求、正在解码、当前只需要一个真实输入且有至少 3 个普通预测位置时尝试新增候选。适用于单路及并发批次尾部。分支复用原候选链的最后一个位置。候选已相同、没有可用提示或草稿给出停止符时不增加分支。主路径和分支共用同一次完整前向。
- 18 层草稿复用已有模型第 0–11、30–35 层和输出头，在真实前缀 KV 上单独跑一个位置。中间 18 层不执行。单独的 CUDA Graph 槽位避免和单位置完整图混用。当前位置 KV 在验证前向中由完整模型重写，不提交半深度计算产生的状态。没有训练模型。
- 兄弟节点与主链首猜使用相同逻辑位置，物理 KV 写到本请求最后一条未提交候选的位置。页表只允许它读取已确认的前缀、真实输入和自己。若完整模型选择该分支，可同时发出它的已验证后继。下一次前向在正式位置重算分支，避免把未验证 KV 发布到缓存。落选分支从预测学习范围移除。
- build.cjs 对源码副本使用唯一锚点替换，propose.rs、verify.rs、sibling.rs 是插入的 Rust 片段。实验入口固定 Tensor。summary.cjs 核对 token ID、停止原因、输入、命中、重复请求、决策计数、按批累加的权重字节和计时。若有输出分歧，不可据此宣称等价加速。

## 记录与口径

每次启动先测 1/2/4/8 路混合，再用新服务把同样 32 条逐条运行。每种负载分别预热，额外重复请求独立记录。按 [workload 格式](../../docs/benchmark/inference-sets/README.md) 保存 ROW。TRACE 行先是负载编号和批号，随后为总提议数、接受数、部分层调用数、部分层首猜命中数、同位置原首猜命中数、部分层独有的非停止命中数、有效第二分支数、分支命中数、部分层耗时纳秒、部分层投影字节、完整前向投影字节、完整前向含分块重复的投影字节。

计时包含分词、预测、传输、验证、KV 重算、调度和提交。排除模型加载、预热、额外重复请求、日志写入及文本还原。草稿时间包含独立上传、部分层及输出头、同步回传。逻辑字节按每次调用所用的矩阵计一次，包含输出头，排除 KV、归一化和 embedding 读取。无法推断物理显存带宽。每种配置正反序各一次，报告取两轮各项均值。进程私有内存约 50 ms 采样，整卡显存约 750 ms 加命令耗时采样，峰值可能漏采。
