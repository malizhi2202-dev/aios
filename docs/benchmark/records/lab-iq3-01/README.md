# LAB-IQ3-01

基于 d55cf4a，Windows 8945HX，RTX 5070 Laptop 8 GB，32 GB。核实 [GSQ-RCO IQ3_XXS 第一分片](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/38e9fe264223145a2c0b52e77d569da0a1161e9f/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf)，用独立标量解码核对自研实现。先验文件、块、投影，完整性校验通过后才允许启用权重。保留现有 Q8 主干与 MTP，专家单独验证。无 CUDA 或第三方计算库。预期块 256 权重占 98 字节。命令为 node aios-inference-lab/iq3.cjs 和 rustc --test。先验证功能，不作为速度或质量验收。

直连原站及镜像超时，改用系统代理下载。文件长 15537914144，SHA-256 为 6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033。

## 实测与范围

上面的长度和 SHA-256 来自原站响应头。检查到 911 个张量后暂停整包下载，保留前 129,056,768 字节，未校验整包。只对固定版本三个范围分别做了长度和 SHA-256 核对。[头部与范围](header.txt)中主模型 120 个路由专家张量按 GGUF 类型号分别为 16×11、17×9、18×10、21×66、22×22、29×2。仅第 37 层三组均为类型 18。下载 gate 和 up 时遇到 curl 56，分别从字节 59179719、40921547 起按 8 MiB 区间补齐。单矩阵抽样、分块和未完成的大文件都在 models 内，均不进 Git。三个区间的[本地首份摘要](verify.txt)固定在 [iq3-37.json](../../../../aios-inference-lab/iq3-37.json)，用于后续复现校验。

[解码实现](../../../../aios-inference-lab/src/host/qwen4/iq3.rs)按 98 字节块读取半精度比例、64 个格点索引和 8 个缩放与符号字，恢复 256 个权重并直接点积。按照 [GGML 格式码本](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h)的数值映射生成格点掩码，见 [NOTICE](../../../../aios-inference-lab/NOTICE)。没有引入第三方计算代码或运行库。该层路由专家的压缩数据由原 Q8 布局 816 MiB 降为 294 MiB，减少 64.0%。这里计算的是矩阵字节数。Q8 缓存仍需存在，实验一次性读入整个 IQ3 层，不能据此推算实际工作集节省。

用 [Node 标量程序](audit.cjs)独立解码，格点成员数据与 Rust 共用，比较对象为本机原始 BF16。先[部分抽样](partial.txt)，再[完整文件抽样](audit.txt)，最后[逐个检查全部矩阵](all.txt)。256 个专家 × 3 组 × 1,048,576 权重，共 805,306,368 个值。768 个矩阵余弦相似度最小 0.965764，平均 0.979609，最大 0.983330。范数比 0.969883–0.995585。均通过预设的余弦 >0.9、范数比在 0.8 和 1.2 之间的格式检查。不能用此结果推断回答正确率。

实际使用 Cargo 运行 Rust 测试，取代预案中直接调用 rustc。[构建](build1.txt)通过，[测试](test1.txt)的库测试 116 通过、6 忽略，另有二进制和集成测试各 1 通过。两项新测试覆盖 256 种格点、128 种符号组合、缩放和块顺序。保留已有的 submitted_tokens 未使用警告。

## 从仓库根目录复核

```powershell
node aios-inference-lab/iq3.cjs fetch
node aios-inference-lab/iq3.cjs verify
node docs/benchmark/records/lab-iq3-01/audit.cjs --all
tools/Build-Qwen4Dx.cmd general
$env:RUSTFLAGS='-C target-cpu=native'
cargo test --release --locked --offline --manifest-path aios-inference-lab/Cargo.toml --target-dir output/aios-lab
```

额外的无参数 `node aios-inference-lab/iq3.cjs` 需要本机保留的 `models/gsq-iq3-01.gguf.part` 前 16 MiB，用于重读头部。日常 fetch 与 verify 不需要这份文件。生成路径详见 [0087](../../inference-sets/records/0087-iq3/README.md)。本次未改冻结引擎，未测试整模 GSQ-RCO、GPU 专家、长上下文和来宾系统。
