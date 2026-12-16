use aios::agent_harness::{
    AgentHarness, CacheTier, CompletionVerdict, TextBuf, ToolOutcome, ToolSpec,
};
use std::time::Instant;

#[test]
fn loop_guard_distinguishes_repetition_from_a_normal_list() {
    use aios::agent_harness::repeating_tail;
    let phrase = "我来回答你的问题。";
    assert!(repeating_tail(&format!("好的，{}", phrase.repeat(3))));
    assert!(!repeating_tail(&phrase.repeat(2)));
    assert!(!repeating_tail("第一步，创建文件。第二步，编辑文件。第三步，保存文件。"));
    assert!(!repeating_tail(&"-".repeat(80)));
}

#[test]
fn interactive_turns_never_retry_or_cache_partial_answers() {
    use aios::agent_harness::InferenceEnd;
    let mut h = AgentHarness::<4, 2>::interactive();
    let mut out = TextBuf::new();
    for (end, verdict) in [
        (InferenceEnd::Cancelled, CompletionVerdict::Cancelled),
        (InferenceEnd::Limit, CompletionVerdict::MaxSteps),
    ] {
        let mut once = Some(end);
        let r = h.run_engine_turn("问题一", &mut out, |_, dst| {
            dst.set("未完成");
            once.take().unwrap()
        });
        assert_eq!(r.steps, 1);
        assert_eq!(r.verdict, verdict);
        assert_eq!(h.memory.stats().entries, 0);
    }
    let prefix = "相似问题".repeat(9);
    for suffix in ["1.2", "12", "13"] {
        let q = format!("{prefix}{suffix}");
        let r = h.run_engine_turn(&q, &mut out, |prompt, dst| {
            assert_eq!(prompt, q);
            dst.set(suffix);
            InferenceEnd::Eos
        });
        assert_eq!(r.cache_tier, CacheTier::Miss);
        assert_eq!(r.steps, 1);
        assert_eq!(out.as_str(), suffix);
    }
}

fn tool_tasks(_args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    out.set("当前共 2 个任务：#1 echo(完成)、#2 approve(待审批)");
    ToolOutcome::Completed
}

fn tool_apps(_args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    out.set("已安装 2 个应用：org.example.alpha、org.example.beta");
    ToolOutcome::Completed
}

fn tool_probe(_args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    out.set("CPU=8核 AVX2+FMA 内存=3072MB");
    ToolOutcome::Observation
}

fn tool_mutate(_args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    out.set("已提交新任务 #3");
    ToolOutcome::Completed
}

fn tool_pkg_run(args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    out.set("动态应用包已触发: ");
    out.push_str(args);
    ToolOutcome::Completed
}

#[test]
fn l1_and_l2_semantic_cache_hit_rate_and_no_false_positives() {
    let mut h = AgentHarness::<16, 12>::new();
    let mut out = TextBuf::<512>::new();
    let mut infer_calls = 0usize;

    // Cold miss -> calls inference
    let r1 = h.run_turn("请介绍一下人工智能操作系统的核心架构", &mut out, |_, dst| {
        infer_calls += 1;
        dst.set("AIOS 是以大模型推理为原生内核能力的操作系统。");
        true
    });
    assert_eq!(r1.cache_tier, CacheTier::Miss);
    assert_eq!(r1.verdict, CompletionVerdict::Done);
    assert_eq!(infer_calls, 1);

    // L1 exact hit (different punctuation/whitespace) -> 0 inference calls!
    let r2 = h.run_turn("  请介绍一下人工智能操作系统的核心架构？！ ", &mut out, |_, _| {
        infer_calls += 1;
        true
    });
    assert_eq!(r2.cache_tier, CacheTier::L1Exact);
    assert_eq!(infer_calls, 1);
    assert!(out.as_str().contains("AIOS"));

    // L2 semantic paraphrase hit -> 0 inference calls!
    let r3 = h.run_turn("介绍一下人工智能操作系统的核心架构吧", &mut out, |_, _| {
        infer_calls += 1;
        true
    });
    assert_eq!(r3.cache_tier, CacheTier::L2Semantic);
    assert_eq!(infer_calls, 1);
    assert_eq!(h.memory.stats().hit_rate_pct(), 66); // 2 hits / 3 lookups = 66%

    // Unrelated query MUST NOT false-hit L2!
    let r4 = h.run_turn("今天北京天气怎么样", &mut out, |_, dst| {
        infer_calls += 1;
        dst.set("晴天");
        true
    });
    assert_eq!(r4.cache_tier, CacheTier::Miss);
    assert_eq!(infer_calls, 2);
}

#[test]
fn dynamic_tool_registration_packages_and_volatile_invalidation() {
    let mut h = AgentHarness::<16, 12>::new();
    assert!(h.tools.register(ToolSpec {
        name: "tasks_list",
        triggers: "查看任务|任务列表|tasks",
        requires_approval: false,
        volatile_read: true,
        mutates_state: false,
        dynamic_pkg: false,
        handler: tool_tasks,
    }));
    assert!(h.tools.register(ToolSpec {
        name: "task_create",
        triggers: "新建任务|提交任务",
        requires_approval: false,
        volatile_read: false,
        mutates_state: true,
        dynamic_pkg: false,
        handler: tool_mutate,
    }));
    // Dynamic package discovery
    let added = h.tools.sync_dynamic_packages(&["org.example.alpha", "org.example.beta"], tool_pkg_run);
    assert_eq!(added, 2);
    assert_eq!(h.tools.active_count(), 4);

    let mut out = TextBuf::<512>::new();
    let r1 = h.run_turn("帮我查看任务列表", &mut out, |_, _| panic!("should hit dynamic tool"));
    assert_eq!(r1.verdict, CompletionVerdict::Done);
    assert_eq!(r1.tools_invoked, 1);
    assert_eq!(r1.last_tool.as_str(), "tasks_list");
    assert!(out.as_str().contains("2 个任务"));

    // Repeat volatile query before any mutation -> L1 cache hit!
    let r2 = h.run_turn("帮我查看任务列表", &mut out, |_, _| panic!("should hit L1"));
    assert_eq!(r2.cache_tier, CacheTier::L1Exact);

    // Mutating tool bumps state_epoch -> invalidates volatile tasks_list cache!
    let r3 = h.run_turn("新建任务", &mut out, |_, _| panic!("should run task_create"));
    assert_eq!(r3.last_tool.as_str(), "task_create");

    let r4 = h.run_turn("帮我查看任务列表", &mut out, |_, _| panic!("should re-run tool after mutation"));
    assert_eq!(r4.cache_tier, CacheTier::Miss);
    assert_eq!(r4.tools_invoked, 1);

    // Unregister dynamic tool at runtime
    assert!(h.tools.unregister("pkg:org.example.beta"));
    assert_eq!(h.tools.active_count(), 3);
}

#[test]
fn multi_step_observe_tool_feedback_and_approval_gate() {
    let mut h = AgentHarness::<16, 12>::new();
    h.tools.register(ToolSpec {
        name: "sys_probe",
        triggers: "硬件诊断|系统探针",
        requires_approval: false,
        volatile_read: false,
        mutates_state: false,
        dynamic_pkg: false,
        handler: tool_probe,
    });
    h.tools.register(ToolSpec {
        name: "disk_format",
        triggers: "格式化磁盘",
        requires_approval: true,
        volatile_read: false,
        mutates_state: true,
        dynamic_pkg: false,
        handler: tool_mutate,
    });
    h.tools.register(ToolSpec {
        name: "apps_list",
        triggers: "应用列表|apps",
        requires_approval: false,
        volatile_read: true,
        mutates_state: false,
        dynamic_pkg: false,
        handler: tool_apps,
    });

    // Multi-step loop: Step 1 model asks for `[TOOL:sys_probe]`, harness runs tool -> Observation,
    // Step 2 feeds observation back to model -> model synthesizes final answer -> Done!
    let mut out = TextBuf::<512>::new();
    let mut step_seen = 0usize;
    let r = h.run_turn("检查一下当前机器配置", &mut out, |prompt, dst| {
        step_seen += 1;
        if step_seen == 1 {
            dst.set("[TOOL:sys_probe]");
        } else {
            assert!(prompt.contains("CPU=8核"));
            dst.set("当前机器为 8 核 AVX2+FMA，内存 3072MB，状态正常。");
        }
        true
    });
    assert_eq!(r.verdict, CompletionVerdict::Done);
    assert_eq!(r.steps, 2);
    assert_eq!(r.tools_invoked, 1);
    assert!(out.as_str().contains("8 核"));

    // Approval gate test: sensitive tool MUST NOT execute without AR5 approval!
    let r_app = h.run_turn("请帮我格式化磁盘", &mut out, |_, _| panic!("must stop at approval gate"));
    assert_eq!(r_app.verdict, CompletionVerdict::NeedApproval);
    assert!(out.as_str().contains("需审批"));
}

#[test]
fn ultra_low_latency_cache_and_routing_benchmark() {
    let mut h = AgentHarness::<16, 12>::new();
    h.tools.register(ToolSpec {
        name: "tasks_list",
        triggers: "查看任务|任务列表|tasks",
        requires_approval: false,
        volatile_read: false,
        mutates_state: false,
        dynamic_pkg: false,
        handler: tool_tasks,
    });
    h.memory.store("什么是量子计算", "量子计算利用量子叠加与纠缠进行并行计算。", false);
    let mut out = TextBuf::<512>::new();
    let t0 = Instant::now();
    for _ in 0..5_000 {
        let tier = h.memory.lookup("什么是量子计算？", &mut out);
        assert_eq!(tier, CacheTier::L1Exact);
    }
    let elapsed_us = t0.elapsed().as_micros();
    let avg_ns = (elapsed_us * 1000) / 5_000;
    println!("AIOS Harness L1 lookup: 5000 ops in {elapsed_us} us ({avg_ns} ns/op)");
    assert!(elapsed_us < 100_000, "L1 cache too slow: {elapsed_us} us");
}

fn mock_neural_embed(text: &str, out: &mut [i8; 64]) -> bool {
    out.fill(0);
    // Simulate a semantic space where completely different words about "background jobs" share axis 0,
    // and unrelated topics use orthogonal axes.
    if text.contains("后台") || text.contains("任务") || text.contains("进度") {
        out[0] = 127;
    } else if text.contains("天气") {
        out[1] = 127;
    } else {
        out[2] = 127;
    }
    true
}

#[test]
fn neural_cosine_l2_cache_and_cross_wording_tool_routing() {
    let mut h = AgentHarness::<16, 12>::new();
    h.tools.register(ToolSpec {
        name: "tasks_list",
        triggers: "查看任务|任务列表",
        requires_approval: false,
        volatile_read: false,
        mutates_state: false,
        dynamic_pkg: false,
        handler: tool_tasks,
    });
    h.set_embedder(mock_neural_embed);

    // Zero keyword overlap ("后台在跑啥" vs "查看任务"), yet neural cosine == 100% -> routes directly!
    let mut out = TextBuf::<512>::new();
    let r = h.run_turn("帮我瞅瞅后台在跑啥", &mut out, |_, _| {
        panic!("neural router should route directly to tasks_list")
    });
    assert_eq!(r.verdict, CompletionVerdict::Done);
    assert_eq!(r.last_tool.as_str(), "tasks_list");

    // Different wording on same semantic topic -> hits L2 neural cache in 0 ms!
    let r2 = h.run_turn("现在进度如何", &mut out, |_, _| {
        panic!("neural L2 cache should hit")
    });
    assert_eq!(r2.cache_tier, CacheTier::L2Semantic);
    assert!(out.as_str().contains("2 个任务"));
}

#[test]
fn truncation_auto_continuation_loop() {
    let mut h = AgentHarness::<16, 12>::new();
    let mut out = TextBuf::<512>::new();
    let mut calls = 0usize;
    let r = h.run_turn("写一段黄昏巷子的散文", &mut out, |prompt, dst| {
        calls += 1;
        if calls == 1 {
            // Visibly truncated mid-sentence (no terminal punctuation)
            dst.set("黄昏的巷子，青石板被夕阳晒得微温，一只猫蜷在石阶上，眯眼望着天，云");
        } else {
            assert!(prompt.contains("接着续写完"));
            dst.set("朵被晚霞染成了橘红色，巷口飘来一阵阵茶香。");
        }
        true
    });
    assert_eq!(calls, 2);
    assert_eq!(r.steps, 2);
    assert_eq!(r.verdict, CompletionVerdict::Done);
    assert!(out.as_str().contains("眯眼望着天，云朵被晚霞染成了橘红色"));
}

#[test]
fn aios_cap_v1_wire_protocol_and_dynamic_dispatch() {
    use aios::aios_cap::{CapAction, CapPermission, RECORD_BYTES};
    let cap = CapAction::new(
        "org.example.notes",
        "notes.search",
        "便签|笔记|查找笔记",
        "app://org.example.notes/search",
        CapPermission::ReadOnly,
    );
    let mut wire = [0u8; RECORD_BYTES];
    cap.encode(&mut wire);
    let decoded = CapAction::decode(&wire).expect("valid AIOS-CAP/v1 wire record");
    assert_eq!(decoded.app_id.as_str(), "org.example.notes");
    assert_eq!(decoded.action_id.as_str(), "notes.search");
    assert_eq!(decoded.deeplink.as_str(), "app://org.example.notes/search");
    assert_eq!(decoded.permission, CapPermission::ReadOnly);

    // The modified byte must fail the FNV-1a checksum.
    wire[50] ^= 0xFF;
    assert!(CapAction::decode(&wire).is_none());
}

#[test]
fn semantic_decomposition_and_strict_128b_sentence_relay() {
    use aios::agent_harness::{
        decompose_intent, relay_sentence_split, split_clauses, SemanticAction, SemanticDomain,
    };
    let f1 = decompose_intent("当前系统的性能配置怎么样");
    assert_eq!(f1.domain, SemanticDomain::Hardware);
    assert_eq!(f1.action, SemanticAction::Query);

    let f2 = decompose_intent("当前系统的网络配置");
    assert_eq!(f2.domain, SemanticDomain::Network);
    assert_eq!(f2.action, SemanticAction::Query);

    let f3 = decompose_intent("当前的任务有哪些");
    assert_eq!(f3.domain, SemanticDomain::Tasks);
    assert_eq!(f3.action, SemanticAction::Query);

    let f4 = decompose_intent("打开我的电脑");
    assert_eq!(f4.domain, SemanticDomain::Hardware);
    assert_eq!(f4.action, SemanticAction::Open);

    // Long multi-sentence input (> 128B) cleanly splits into <= 96B clauses (zero engine widening!)
    let mut clauses = [TextBuf::<96>::new(); 4];
    let long_in = "请帮我分析一下当前操作系统的架构设计。另外再说明一下为什么零堆分配对裸机推理很重要。最后给出一句总结。";
    assert!(long_in.len() > 128);
    let n = split_clauses(long_in, &mut clauses);
    assert!(n >= 2);
    for i in 0..n {
        assert!(clauses[i].len() <= 96);
    }

    // Sentence-boundary output relay splits complete sentences from hanging tail
    let (done, tail) = relay_sentence_split("第一句写完了。第二句也结束了！第三句还没");
    assert_eq!(done, "第一句写完了。第二句也结束了！");
    assert_eq!(tail, "第三句还没");
}

#[test]
fn kpi_24_case_semantic_accuracy_over_90pct_and_sub_100ms_latency() {
    use aios::agent_harness::{decompose_intent, SemanticAction, SemanticDomain};

    let cases: [(&str, SemanticDomain, SemanticAction); 24] = [
        ("当前系统的性能配置怎么样", SemanticDomain::Hardware, SemanticAction::Query),
        ("我的电脑里边剩余多少内存", SemanticDomain::Hardware, SemanticAction::Query),
        ("查看CPU和磁盘空间", SemanticDomain::Hardware, SemanticAction::Query),
        ("打开我的电脑", SemanticDomain::Hardware, SemanticAction::Open),
        ("当前系统的网络配置", SemanticDomain::Network, SemanticAction::Query),
        ("这台电脑能不能连WiFi上网", SemanticDomain::Network, SemanticAction::Query),
        ("查看网卡和IP地址", SemanticDomain::Network, SemanticAction::Query),
        ("我现在进行中的有哪些任务", SemanticDomain::Tasks, SemanticAction::Query),
        ("打开任务管理器", SemanticDomain::Tasks, SemanticAction::Open),
        ("后台正在运行的进程有几个", SemanticDomain::Tasks, SemanticAction::Query),
        ("批准当前待审批任务", SemanticDomain::Tasks, SemanticAction::Mutate),
        ("打开资源管理器", SemanticDomain::Files, SemanticAction::Open),
        ("本地工作区有哪些文件", SemanticDomain::Files, SemanticAction::Query),
        ("新建一个本地文件", SemanticDomain::Files, SemanticAction::Mutate),
        ("打开回收站", SemanticDomain::Recycle, SemanticAction::Open),
        ("帮我清空回收站", SemanticDomain::Recycle, SemanticAction::Mutate),
        ("已安装了哪些应用软件", SemanticDomain::Apps, SemanticAction::Query),
        ("打开应用中心", SemanticDomain::Apps, SemanticAction::Open),
        ("打开便签alpha", SemanticDomain::Apps, SemanticAction::Open),
        ("打开系统设置", SemanticDomain::Settings, SemanticAction::Open),
        ("切换中英文输入法", SemanticDomain::Settings, SemanticAction::Mutate),
        ("打开终端命令行", SemanticDomain::Terminal, SemanticAction::Open),
        ("打开工作台", SemanticDomain::Workbench, SemanticAction::Open),
        ("写一个200字关于春天的散文", SemanticDomain::General, SemanticAction::Generate),
    ];

    let t0 = Instant::now();
    let mut correct = 0usize;
    for &(prompt, exp_dom, exp_act) in &cases {
        let frame = decompose_intent(prompt);
        for i in 0..frame.clause_count {
            assert!(frame.clauses[i].len() <= 96, "clause exceeded strict 96B bound");
        }
        if frame.domain == exp_dom && frame.action == exp_act {
            correct += 1;
        }
    }
    let elapsed_us = t0.elapsed().as_micros();
    let acc_pct = (correct * 100) / cases.len();
    println!(
        "AIOS Semantic KPI: {}/{} ({}%) accuracy, total={}us ({:.2}us/query, target < 100,000us)",
        correct,
        cases.len(),
        acc_pct,
        elapsed_us,
        elapsed_us as f64 / cases.len() as f64
    );
    assert!(acc_pct >= 90, "Semantic accuracy {acc_pct}% < 90% KPI");
    assert!(elapsed_us < 100_000, "Total latency {elapsed_us}us >= 100ms KPI");
}
