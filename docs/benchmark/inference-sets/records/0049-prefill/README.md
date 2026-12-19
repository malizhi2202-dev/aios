# 0049 35B 预填充路径恢复验证。固定单路 8 线程 Q4，比较冻结版与新二进制两条路径输出。命令见 run.ps1。

## 按模型选择代码路径

- 35B-A3B 全 Q4 使用 qwen4 联合解码，保留 mmap、Stripe16 和原生 MTP。AIOS_QWEN4_PREFILL=0045 使用逐位置预填充，未设置或 chunked 使用分块。保持原有默认。仅 Qwen4 joint::execute 读取此变量，不会开启公共模板或改专家缓存。
- 4B Instruct 的 0025-A 采用 [cpu-tiles 的 route 专用入口](../../../../tools/cpu-tiles/run.cjs)，其逐层选核表只在对应实验版本使用。通用 GenericModel 可通过 generate_draft_verified 使用 0.6B 草稿，不能把两个分数叠加。
- 0.6B 独立推理可在 GenericModel 上使用 generate_greedy 的推测模式与 FP16 KV。作为草稿时由 4B 验证。没有 Qwen4 专家缓存设置。

## 恢复边界与命令

dev 354721f 加工作区改动。0045 的 qwen4 源码未单独提交。原可执行文件 SHA256 00C88D264D45D1A6B9B84D2AF303F6B3121AABB0F4C2364BF7005A909492795E。[joint-0045.rs.txt](joint-0045.rs.txt) 以本次修改前文件为基础，逆用 Antigravity 原会话第 963、965 步的两个编辑目标。第 946 步可交叉核对原预填充循环及 undo 大小。只确认这两个片段的来源，其他代码和构建依赖没有完整历史快照。

从仓库根执行 cargo test --manifest-path aios-inference/Cargo.toml --offline --locked --features host --lib qwen4::waves::joint，RUSTFLAGS 为 -C target-cpu=native。1 项通过。构建与调用见 [run.ps1](run.ps1)。复测使用归档 short.tsv，跳过出题，换新的日志目录。node check.cjs 对比逐题 token。此项验证输出，未测长回答、并发、来宾和小模型性能。
单路 8 线程，Q4、MTP、256 槽、prefix=0。冻结版、新程序 0045、新程序 chunked 各 32 题 × 8 token，后两者分别与冻结版 256/256 一致。仅确认短输出兼容性。见 results.txt、hashes.txt、frozen.txt、0045.txt、chunked.txt。
