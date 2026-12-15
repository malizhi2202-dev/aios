# AIOS v33 · 纯 CPU 推理优化

2026-12-14 · Windows 主机 · Ryzen 9 8945HX · AVX2 · Qwen3-4B-Instruct-2507 Q4_K_M · FP32 KV

[源码包](../logs/qwen-service/aios-inference-v33.crate) · [汇总数据](../logs/qwen-service/cpu-summary33.json) · [复核脚本](../logs/qwen-service/verify-cpu33.ps1) · [引擎使用说明](../aios-inference/README.md)

同一台机器，回答“为什么白天的天空是蓝色的？”并输出 64 个 token。与本次重跑的 v32 单线程比较，v33 默认 12 线程把总用时从 16.61 秒降至 5.19 秒，全程吞吐达到 3.20 倍，首字后解码达到 2.87 倍，首字等待缩短 87.5%。进程工作集采样峰值降低 49.6%。

## 同题复测

|版本与投影线程数|首字（秒）|总用时（秒）|首字后 token/s|全程 token/s|工作集峰值（GB）|专用字节峰值（GB）|
|---|---:|---:|---:|---:|---:|---:|
|[v32 · 1](../logs/qwen-service/cpu-baseline32-rerun.log)|2.744|16.614|4.530|3.852|[5.023](../logs/qwen-service/cpu-baseline32-rerun.csv)|2.809|
|[v33 · 1](../logs/qwen-service/cpu-1-final33.log)|1.719|15.465|4.590|4.138|[2.532](../logs/qwen-service/cpu-1-final33.csv)|0.313|
|[v33 · 12（默认）](../logs/qwen-service/cpu-final33.log)|0.342|5.188|13.003|12.337|[2.532](../logs/qwen-service/cpu-final33.csv)|0.315|
|[v33 · 16](../logs/qwen-service/cpu-16-final33.log)|0.316|5.130|13.095|12.476|[2.532](../logs/qwen-service/cpu-16-final33.csv)|0.315|

同样只使用一个投影线程，v33 的首字等待缩短 37.3%，全程吞吐提高 7.4%，解码只提高 1.3%，这项小幅差异仍需更多样本确认。大部分解码收益来自多线程。v33 的 16 线程比 12 线程解码快 0.7%，全程吞吐高 1.1%。默认使用可用逻辑处理器数与 12 的较小值，不承诺适合每台机器。

**测试口径**

- 上表版本链接指向逐轮日志，工作集链接指向内存采样和可执行文件哈希。每组在独立进程中先预热 8 个输出 token，再正式运行 3 次，每项时间或吞吐取三次中位数。每轮重建服务，无前缀命中或跨请求共享。计时从提交开始，不含模型打开、校验、状态分配和服务初始化。首字指第一个输出 token，首字后速度按随后 63 个时间间隔计算。各版本顺序测试，未锁定频率。
- 各正式轮次输入 16、输出 64 个 token，前向 65 次，处理 102,103,288 个 CPU 投影行。GPU 行数、GPU 权重字节数和推测接受数均为零。每组内部逐轮比较 ID，另用复核脚本与[已冻结的本引擎贪心参考](../logs/qwen-service/isolated-v24.ids)首题交叉核对，四组均 64/64 一致。
- 每约 100 毫秒采集一次 Windows 进程工作集和专用字节，表中为包含预热的进程采样最大值，1 GB 取 10⁹ 字节。工作集包含文件映射页，专用字节也可能包含未驻留页，两者不能相加。这里没有测整机物理内存占用率或内存带宽利用率。
- 比较对象仅是本引擎的 [v32 单线程](AIOS-Qwen-v32.md#主机纯-cpu-中文问答)。未运行 llama.cpp、vLLM、SGLang 或 GPU 基准。原定外部性能、利用率和高并发验收条件保持不变。未改 VMware 镜像，Windows 线程池也未移入来宾。这组速度仅适用于本次主机负载。

## 做了哪些改动

- [CPU 线程池](../aios-inference/src/host/cpu.rs)按行分派投影。调用线程也参与计算，常驻工作线程等待有界通道。每个工作线程复用自己的结果缓冲区，归并时写入对应行。小矩阵会减少参与线程。设置 `AIOS_CPU_THREADS=1` 可以单线程运行。线程数只控制纯 CPU 投影，不包括预取线程。
- [共享投影内核](../aios-inference/src/kernel/wide.rs)让每 4 个位置复用一次 Q4_K、Q6_K 解包，8 个位置分两组处理。Q4_K 的缩放值和最小值按字节并行提取，8 个分组的修正项用 AVX2 整数运算。保持原有激活量化和 FP32 分块累加顺序。单位置更新和批量预填充共用实现。
- [Windows 模型映射](../aios-inference/src/host/mapping.rs)保留只读句柄。CPU 预算内的投影矩阵直接访问校验过的 GGUF，省去 2,489,930,520 字节的堆副本。预算外矩阵仍按最多 4 MiB 的块异步预取。拷贝只读句柄不会复制权重。
- [CPU 基准](../aios-inference/examples/cpu.rs)可选择线程数、轮数、问题编号、输出上限和映射预算。测试进程检查 GPU 计算行数和 GPU 权重字节数为零，并核对各轮 token ID。没有启动第三方引擎或引入新依赖。

## 正确性

- [真实模型测试](../logs/qwen-service/cpu-model-tests33.log)先关闭推测，单线程独立生成 4 道中文和 4 道英文题，再用 12 线程同时运行 8 个工作区。输出上限分别为 8、12、16、20、20、16、12、8。8 路共 112 个 token 全部相同，工作区之间共享 token 为零。这里核对的是输出一致性，未测 8 路吞吐。
- 同一份测试中，映射预算设为 3000 和 0 MiB，4 线程都正确回答了 23 × 7。零预算走了 4308 次异步块读取。文件读取计数包含 Windows 页缓存命中，无法由此推断 SSD 实际带宽。零预算仅指投影矩阵映射预算，模型文件仍有只读映射。
- [系数校验](../logs/qwen-service/cpu-coef-green33.log)覆盖 4096 种 6 位缩放值和最小值组合。随机矩阵测试覆盖 Q4_K、Q6_K、不同批次、非零行偏移和非均匀分片，按浮点位模式与逐行计算比较。

## 回归检查

|范围|结果|
|---|---|
|[AVX2 无主机依赖](../logs/qwen-service/no-std-v33.log) / [SSE2](../logs/qwen-service/cpu-sse2-33.log)|30 / 29 项通过|
|[AVX2 主机及示例](../logs/qwen-service/host-all-v33.log)|45 项通过。默认跳过的 22 项中，另行运行 2 项 CPU 真模型测试，其余 20 项 GPU 测试本轮未执行|
|[SSE2 线程池](../logs/qwen-service/pool-sse2-33.log) / [AVX-512 VNNI 线程池](../logs/qwen-service/pool-vnni-33.log)|各 2 项通过，未做这两种指令集的速度比较|
|[桌面共享代码 AVX2](../logs/qwen-service/desktop-shared-v33.log) / [SSE2](../logs/qwen-service/desktop-sse2-v33.log)|33 / 31 项通过，测试构建仍有 host 特性声明和未使用方法警告|
|[4 线程配置](../logs/qwen-service/cpu-accept33.log) / [中文控制台](../logs/qwen-service/cpu-console33.log)|4 线程生效，12 线程控制台回答 161|
|[离线打包](../logs/qwen-service/package-v33.log)|已编译验证，src、examples、README 共 39 个文件与工作目录逐个比对哈希。包不含权重，未发布|

## 复现

在 `D:\ai\aios\aios-inference` 目录，使用支持 AVX2 的 Windows x64 和已备好依赖的 Rust 工具链。默认线程数测试应在未设置 `AIOS_CPU_THREADS` 的环境下运行。

```powershell
$env:RUSTFLAGS='-C target-feature=+avx2'
$model=(Resolve-Path '../models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf').Path
cargo build --offline --release --features host --examples
foreach ($count in 'auto','1','16') {
    & ./target/release/examples/cpu.exe $model $count 3 0 64 3000
}
$env:AIOS_QWEN_FILE=$model
cargo test --offline --release --features host --lib host::capacity_tests:: -- --ignored --nocapture --test-threads=1
& ../logs/qwen-service/verify-cpu33.ps1
& ./target/release/examples/ask.exe $model cpu
```

`verify-cpu33.ps1` 读取本次存档，校验输出、运行参数、样本数量与可执行文件哈希。上面独立运行的命令只显示新结果，不覆盖存档。归档包 SHA-256 为 `BE8BCD91D4DFE8042B27091996397CD595F6B2F3580985C9EFD246A8C12E7868`。
