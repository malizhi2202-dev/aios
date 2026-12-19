# 0055 预热后独立单路。0054 重复问句可触发 HiddenBank 在线学习，本次用 0054 前四题预热，0055 只计第一次单路，再批量校验。

先 4B + 0.6B 草稿，进程退出后再 0.6B 独立运行。复用 [0054 程序和分词器](../0054-gguf-resident/hashes.txt)，同样线程、权重、开关，AIOS_GGUF_PRELOAD=1。node tools/New-InferenceSet.cjs fresh55 后运行同目录 run.cjs（从仓库根调用，复测另选新证据目录）。每题固定 16 token。计时包含提示处理，不含加载和页采样。两份模型不同，不互相对比答案。

|单路首次新题|t/s|本模型与 8 路核对|实测权重页|
|---|---:|---:|---:|
|4B + 0.6B 草稿|19.44|512/512 一致|主模型 700050/700050，草稿 128577/128577|
|0.6B|176.04|512/512 一致|128575/128575|

前提是 0054 前四题预热。只测一套独立题，不能证明超过其他预算的历史高点。见 [新题](../../0055-fresh55.tsv)、[4B](4.txt)、[0.6B](06.txt)、[原始统计](results.txt)。[4B 连续交互](interactive4.txt) 与 [0.6B 起停](interactive06.txt) 记录入口检查，固定预算可能截断回答，不作为语义评分。
RUSTFLAGS=-C target-cpu=native 下 cargo test --manifest-path aios-inference/Cargo.toml --offline --locked --features host --lib --target-dir output/resident54，95 通过，0 失败，30 忽略。见 [宿主日志](tests.txt)。
