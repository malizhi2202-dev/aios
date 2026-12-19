# 0056 V3 复跑。使用 Antigravity 第 1064 步的原始参数，先 0045 原始分词，再测全新 0056，核对内置 greedy 断言、前向及接受次数。

Windows 8945HX 32GB，dev 354721f 工作区。执行前确认原 guide.exe 与 output/cache46/guide.exe 散列相同（6BF22D8D688A62F6814F71FB51B59B62065B36ABE6931B800A9588F27CC72212）。未重新编译，未切换常驻入口。参见 [程序、权重与原题摘要](hashes.txt) 和 [命令](run.ps1)。AIOS_CPU_TILE_MODE=matrix、AIOS_PINNED=1、AIOS_DRAFT_MAX=3。按原命令传入 PINNED，不据此推断 CPU 绑核。两个测试进程串行，先原题后新题，已存在的交互进程保留。未控制系统频率、功耗和全部后台负载。

从仓库根执行 node tools/New-InferenceSet.cjs v3replay56 后使用 tools/cpu-tiles/prompt.cjs 的 encode 生成 [新题输入](prompts.tsv)。复测请沿用输入并在新目录保存日志。原题 32 条输入长度 11–38，共 678 token。新题 32 条 12–36，共 695 token。两组统一生成每题 64 token，每模式 2048 token，包含输入处理。单路草稿由 0.6B 提议，4B 验证，8 路走 4B 批量计算，非八个草稿并行。程序内部逐题比对单模型推测、草稿、批量与本进程贪心 token，一旦不一致即失败。上午的日志仅有统计值，没有逐题 ID，不能证明跨时间 token 全等。

[上午日志](../../records/qwen3-small-20261219/qwen3-4b-v3-draft.txt) · [原题复测](original.txt) · [新题](fresh.txt) · [进程状态](status.txt)

原题四种模式的前向次数与上午均一致。草稿 2426 个候选、987 个通过，40.7%。单路 23.57→23.51（−0.25%），8 路 87.47→85.14（−2.66%）。原题 exit=0。此前 0054/0055 每题只生成 16 token，与本次口径不同。
新题 exit=0，贪心 17.28、单模型推测 19.57、草稿 23.44、8 路 84.27 t/s。草稿 2422 提交、995 接受。两套测试均完成内置逐 token 校验，均为单轮。保留上午基线，8 路未追平，不更改默认策略。
