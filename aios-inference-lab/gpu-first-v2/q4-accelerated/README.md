# 0318 自研 GPU-First V2 入口

本目录固定了[独立长答达标版](../../../docs/benchmark/inference-sets/records/0318-v2-q4-sustained-assist/RELEASE.md)的源码差异。构建时从相邻的 q4-device 读取共用源文件，再用本目录同名文件覆盖。原始程序保留了早期 stream.cpp 文件头注释。实际 CPU 分担条件以 pipeline.hpp、generate.hpp 和逐层计数为准。

从仓库根目录执行，使用 Windows x64、Node.js、原生 DX12，GPU 需支持 32 线程波。辅助模式需要 AVX-512F、BW、F16C。启动前核对 3 GiB 物理内存余量、384 MiB 显存余量和 512 MiB DXGI 非本地余量。无法满足时报告失败。

```powershell
node tools/restore-0318.cjs --restore
node --test aios-inference-lab/gpu-first-v2/ask-q4-accelerated.test.cjs
node aios-inference-lab/gpu-first-v2/ask-q4-accelerated.cjs 32 "为什么山顶通常更冷？" "给出一种防止水分蒸发的方法。"
```

也可单独运行 `node aios-inference-lab/gpu-first-v2/q4-accelerated/build.cjs`。本地重建需 Visual Studio x64 C++、Windows SDK、DXC。编译器和构建时间会影响二进制摘要，按标签重现原程序请优先用恢复命令。构建产物使用源码摘要划分目录。两种方式均只使用自研推理路径。

运行数据沿用原有路径。需要 `output/qwen4-q4-v1` 的 716 个 Q4 主矩阵、`models/qwen4-parts` 的分词资源与原始分片、`output/gpu-first-v2-live` 的参数、索引与查表文件。固定专家频率来自仓库内的 [0066 布局统计](../../../docs/benchmark/inference-sets/records/0066-q8-hot/routes.tsv)。没有复用历史回答。

命令行首参为最大输出长度，其后每条文本是一项请求，支持 1、2、4、8、16 路，单条输入含模板加最大输出不得超过 129 个 token。各自停止。环境变量 `AIOS_V2_Q4_ASSIST` 的默认值 `auto` 对应 0318 配置 2，活跃数至少 2 时才允许辅助。`off` 全部专家用 GPU，`wide` 从 4 路起允许辅助，`on` 从 1 路起允许辅助。CPU 仅接收 GPU 选出的旁路专家。默认设置来自独立长答组。

在 Node.js 中可调用 `askSession([{prompts,limit,policy}])` 同进程执行多个同宽批次。limit 支持每条不同的上限，policy 取同名环境变量的值。输出中的 totalTokensPerSecond 为首字之后的总吞吐。processMs 包含冷启动，每条回答附生成 ID、停止原因、路由摘要和首尾 token 时间。
