# Qwen4-35B-A3B 单流 CPU 调试

诊断结束。接续 0026，dev 354721f 加上未提交的 Qwen4 主机例程，原程序 51bceef8a2d5。目标为原 Q8_0 权重、FP32 激活、无 GPU 或 MTP，单路后续生成达到 10 token/s。新旧版都使用相同的非思考模板、贪心解码。以下固定输入用于调试，[独立新题集](../../inference-sets/0027-2f2fd13227c49d0a.tsv)用于判定目标。

每版在 aios-inference 以 rustc 1.100.1、RUSTFLAGS=-C target-cpu=native 和 `cargo build --offline --release --features host --example qwen4` 构建。回仓库根目录用 `node tools/qwen4-cpu.cjs '解释一下为什么会下雨' 40 80`，除记录中另注。原始日志记录 ID、输出、耗时、进程工作集、CPU 时间和读取计数。初期调试版未留逐版二进制摘要。

| 记录 | 变更 | 观察 |
| --- | --- | --- |
| [diag1](diag1.txt) | 8 线程、80 槽、缓冲复用、异步直接读取、AVX-512。原题 `1+1等于几？` 上限 12 | 与 0026 修正后 12 个 ID 一致 |
| [diag2](diag2.txt) | 并行循环状态、少数缺失专家分行计算、记录注意力前 top8 预测，暂不预取 | 收到完整 40 个 ID |
| [diag3](diag3.txt) | 注意力前预测前 7 名，最多预读 2 个未缓存专家 | 同题 40 个 ID 一致 |
| [diag4](diag4.txt) | 同 diag3，加 AIOS_Q4_THREADS=12 | 同题 40 个 ID 一致，耗费更多 CPU 时间，保持默认 8 线程 |
| [diag5](diag5.txt) | 8 线程，改用 88 槽、预测 top8、延后等待读取、在并行投影中完成 sigmoid 加权 | 40 个 ID 一致，转入 0027 新题首测 |

单题各跑一次。IO-1 的 12 token 为 6.61 t/s。IO-2 至 IO-5 分别为 7.26、8.14、8.20、8.27 t/s，首字 4.79、5.07、4.73、5.30 秒。IO-5 一次改变了多项，无法据此拆分各自收益。输入与 IO-1 不同，不能跨题比较。正式测量前又增加了预取单独计时。IO-1 至 IO-5 未单独保存二进制，最终构建的摘要见 [0027](../../inference-sets/records/0027-qwen4-io/hashes.json)。
