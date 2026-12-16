# 为 AIOS 桌面开发可供模型调用的应用

[中文首页](../README.md) · [English](APP-DEVELOPMENT.en.md) · [完整示例](../desktop-c/examples/reverse/main.rs)

假设你有一个处理文本的应用。用户说“把 AIOS你好 从后往前排”，你希望工作台把 `AIOS你好` 交给应用，得到 `好你SOIA`。本指南用一个只读动作 `reverse.text.v1` 演示从声明、打包到调用的过程。

**当前接入范围**　可以构建签名应用包，在主机验证权限、动作编码和工具调用。桌面版仍使用内置的 Alpha、Beta 示例包，需要系统维护者接入新应用。把文件复制到虚拟机、在对话框粘贴工具指令，都不会自动执行第三方代码。经典版和 Windows 独立推理程序不加载桌面应用。

## 1. 先跑通一次调用

在仓库根目录使用 Rust 1.85 或更高版本。第一次运行需要 Cargo 依赖，无需模型、显卡或虚拟机。

```powershell
cargo run --locked --manifest-path desktop-c/Cargo.toml --example reverse
cargo test --locked --manifest-path desktop-c/Cargo.toml --example reverse
```

预期输出如下。

```text
Simulated model: [TOOL:reverse.text.v1 AIOS你好]
Host tool: 好你SOIA
Selected action: 好你SOIA
```

示例用固定回调模拟模型输出，实际执行 Rust 函数。第一条路径通过 `AgentHarness::new()` 解析指令，第二条通过 `AgentHarness::interactive()` 显式选择动作。测试还验证了空参数、停用工具、校验失败、冒用应用 ID 和越权声明。

## 2. 写应用清单和处理程序

应用包负责定义系统允许调用哪个程序。复制 [reverse.manifest](../desktop-c/examples/reverse/reverse.manifest)，替换应用 ID 和能力 ID。

```ini
app_id=org.example.reverse
version=1.0.0
abi_min=1
abi_max=1
capability=reverse.text.v1|text.v1|1|text.v1|1||0
```

每个 `capability` 行依次填写能力 ID、输入格式、输入版本、输出格式、输出版本、逗号分隔的权限列表、副作用标志。示例的 `||0` 表示权限列表为空，副作用位为零。第二个动作另起一行，ID 在包内唯一。

- [包格式](../desktop-c/src/package_format.rs)限制单包 240 KiB、最多 8 项能力，每项最多 4 个权限。应用、能力和格式 ID 各最多 32 字节，权限 ID 最多 16 字节。使用小写 ASCII 字母、数字、点、下划线和连字符，首尾必须是字母或数字。格式版本从 1 开始。
- [现有策略](../desktop-c/src/arch/ring.rs)支持 ABI 1、`text.v1` 和 `json.v1` 的版本 1。[策略检查](../desktop-c/src/package_policy.rs)按应用 ID 和能力 ID 查授权，检查格式、请求权限和副作用。只支持标志位 `0x0001`，设置它仍需对应授权。
- **应用逻辑**在[示例 ELF](../desktop-c/user/app-alpha.S)中按 Unicode 标量倒序复制 UTF-8。组合字符和部分表情可能被拆开。主机版的 `reverse` 实现相同逻辑。真实应用应验证输入，并在写入前检查输出容量。此示例要求调用方预留至少与输入等长的输出区。

### 构建并检查测试包

Windows PowerShell 7.3+，使用带 `rust-lld.exe` 的 Rust 工具链。已安装目标可跳过第一行。

```powershell
rustup target add x86_64-unknown-none
./desktop-c/examples/reverse/build.ps1
```

[脚本](../desktop-c/examples/reverse/build.ps1)汇编示例，按 [link.ld](../desktop-c/user/link.ld) 链接 x86_64 ELF，调用 [package-builder](../desktop-c/src/bin/package_builder.rs) 签名，再校验包、测试签名、示例授权和 ELF。成功时显示 `Package OK: org.example.reverse / reverse.text.v1`，产物为 `desktop-c/target/reverse-demo/org.example.reverse.aiospkg`。脚本只检查 ELF，示例中的处理仍由主机函数完成。不会写入启动盘。

开发自己的应用时，在脚本副本中换掉 `user/app-alpha.S`、清单和输出名，并更新主机示例中的 ID、授权与处理函数。构建器参数顺序为 `manifest.txt provider.elf private-key.hex key-id.hex output.aiospkg`。私钥文件是 32 字节的十六进制文本，密钥 ID 为 16 字节的十六进制文本。仓库中的测试私钥是公开的，只用于隔离测试。正式环境须另配密钥和[受信公钥](../desktop-c/src/package_signature.rs)，不要提交私钥。

## 3. 把能力描述给模型

应用清单定义程序接口。`AIOS-CAP/v1` 补充动作名称、意图提示和深链接。两者分别编码，当前打包工具不会把下面的记录自动装入清单。示例在可信适配器中创建记录，用相同的能力 ID 作为动作 ID。

```rust
use aios::aios_cap::{CapAction, CapPermission, RECORD_BYTES};

let action = CapAction::new(
    "org.example.reverse", "reverse.text.v1",
    "反转文本|倒序文字", "app://org.example.reverse/main",
    CapPermission::ReadOnly,
);
let mut wire = [0u8; RECORD_BYTES];
action.encode(&mut wire);
let decoded = CapAction::decode(&wire).expect("invalid action");
```

[编码实现](../desktop-c/src/aios_cap.rs)每个动作占 192 字节。下表偏移从 0 开始，包含两端。

| 字节 | 内容 |
|---|---|
| 0–7 | ASCII 固定标识 `AIOSCAP1` |
| 8–9 | 小端 u16 版本号 1 |
| 10、11 | 权限值，随后是编码器写零的保留字节 |
| 12–43、44–75 | 应用 ID、动作 ID，各 32 字节，不能为空 |
| 76–139 | 意图提示，64 字节，用竖线分隔具体短语 |
| 140–187 | 深链接，48 字节。跳转需要桌面另外实现 |
| 188–191 | 对前 188 字节计算 FNV-1a 32 位，按小端 u32 保存 |

字符串按 UTF-8 字节计长，未用空间补零。构造器会按字符边界截短超长字符串，解码遇到第一个零字节即停止。编码前应拒绝超长内容和内嵌 NUL，注册前检查长度、签名对应的应用身份、能力 ID、权限和同名冲突。FNV 校验只用于发现损坏。注册表同名注册会替换原处理函数。

### 给模型的工具说明

在自定义推理适配器中，只把当前任务已获授权的动作写入模型上下文。下面是示例回调所模拟的约定。应用 ID、权限和处理函数由系统管理，模型只提交动作名与参数。

```text
工具 reverse.text.v1 将一段 UTF-8 文字倒序排列，只在用户明确要求倒序时调用。
参数是要处理的原文，不要包含“反转文本”等指令词。
用户请求“把 AIOS你好 从后往前排”时，输出 [TOOL:reverse.text.v1 AIOS你好]。
用户只询问原理时直接解释。
```

[文本解析器](../desktop-c/src/agent_harness.rs)以第一个右方括号结束，首个空格分隔名称和参数。需要保留首尾空格、右方括号或结构化输入时，走显式参数通道。此语法仅用于受控演示，桌面不会从模型回复直接执行工具。

### 工具怎样返回结果

[示例的 register 函数](../desktop-c/examples/reverse/main.rs)把解码后的动作绑定到 `ToolSpec`。处理函数类型为 `fn(&str, &mut TextBuf<512>) -> ToolOutcome`，收到的是参数文本。每个动作绑定明确的处理函数，不要把参数当作要执行的命令。

| 协议权限 | 当前桌面的行为 | 接入建议 |
|---|---|---|
| `ReadOnly = 0` | 不设置修改或审批标志 | 查询实时数据时用 `volatile_read: true` |
| `Mutate = 1` | 设置 `mutates_state`，调用后更新缓存状态 | 写操作需要确认时显式设置审批并接入相应任务 |
| `Sensitive = 2` | 设置 `requires_approval`，调用处理函数前返回 `NeedsApproval` | 审批后重新验证任务、应用、参数与授权 |

`Completed` 直接回复，`Failed` 表示失败，`NeedsApproval` 暂停执行。`Observation` 在代理循环中可交给模型继续回答。使用 `execute_selected` 时由调用方接续处理。协议还定义了 `CapResponse`，含 256 字节摘要、48 字节深链接和结果状态。当前工具函数直接写入输出缓冲区。返回审批状态本身不会创建任务或自动恢复执行。

## 4. 让桌面真正调用应用

以下步骤需要修改系统源码并重新构建测试镜像。示例包的主机授权只在示例进程中有效。

1. **接入安装源。** [构建脚本](../desktop-c/scripts/build-task-bundle.ps1)、[包目录](../desktop-c/src/package_catalog.rs)和[工作台安装逻辑](../desktop-c/user/workbench.rs)目前使用两个示例槽位。在独立测试构建中替换一个示例时，同步修改包清单、安装 ID、授权和依赖该示例的测试。新增第三个槽位还要扩展目录、枚举缓冲区及数量限制。
2. **绑定应用与能力。** 在 [ring.rs](../desktop-c/src/arch/ring.rs) 中核对信任根、调用者身份、工作区和 `PACKAGE_GRANTS`。为示例声明 `org.example.reverse` 与 `reverse.text.v1` 的只读授权。使用[能力注册表](../desktop-c/src/capability_registry.rs)及[加载器](../desktop-c/src/package_loader.rs)检查实际安装包。不要让模型自行指定调用者或权限。
3. **注册工具。** [model_ui.rs](../desktop-c/user/model_ui.rs) 的 `lazy_load_domain(Apps)` 首次访问应用域时用系统调用 28 枚举包。目前按示例名生成 `alpha.notes` 或 `beta.status`，默认 `tool_dynamic_pkg` 只提示“尚未执行”。为已验证的应用和能力添加明确映射，检查注册结果，绑定专用处理函数。不要用默认分支猜测新应用。桌面注册表共 16 个槽位。
4. **选择动作。** 在 [desktop_intent.rs](../desktop-c/src/desktop_intent.rs) 添加只接受明确请求的分支，例如“反转文本 AIOS你好”。在 [local_reply.rs](../desktop-c/user/local_reply.rs) 加载应用域并检查授权，再调用 `harness().execute_selected("reverse.text.v1", "AIOS你好", out)`。实际代码传入解析后的正文。桌面使用交互模式，聊天中的 `[TOOL:...]` 只是文本。不要为了接入应用打开任意文本执行。
5. **调用程序并显示结果。** 将主机函数替换为下表的来宾调用。验证返回长度及编码，失败时说明未执行，成功才展示正文。深链接应限制到当前已授权的应用和页面。

### 来宾调用约定

参考[调用方汇编](../desktop-c/user/package-app-abi.inc)和[内核分派](../desktop-c/src/arch/ring.rs)。以下寄存器属于 AIOS x86_64 来宾。

| 一端 | 约定 |
|---|---|
| 调用方 | `int 0x80`，RAX=31。RDI 指向以 NUL 结尾的能力 ID，RSI 指向 68 字节请求，RDX/R8 为输入地址和长度，R9/R10 为输出地址和容量 |
| 请求 | 输入格式 ID 32 字节、版本 2 字节、输出格式 ID 32 字节、版本 2 字节。格式 ID 补零，版本为非零小端 u16，必须和清单匹配 |
| ELF 入口 | `_start` 接收 RDI/RSI 为输入地址和长度，RDX/RCX 为输出地址和容量。输入最多 2048 字节，输出容量 1–2048 字节 |
| 返回 | 应用设置 RDI 为实际写入字节数、RAX=32，执行 `int 0x80`。调用方检查有符号返回值，负数表示失败 |

## 5. 验收

先在主机运行以下命令，再按[桌面启动指南](AIOS-Desktop-C-quickstart.md)使用独立测试虚拟机。主机测试无法证明来宾里的安装与调用已完成。

```powershell
cargo test --locked --manifest-path desktop-c/Cargo.toml --features host-package-builder --example reverse --test agent_harness --test package_builder_cli --test package_format --test package_policy --test package_loader --test capability_registry --test package_catalog --test package_signature
```

- 输入“查看工具”和“查看应用”，核对名称。即使能列出，仍要确认实际进入应用处理函数。
- 输入“反转文本 AIOS你好”，核对结果 `好你SOIA` 和调用次数。再输入“解释什么是反转文本”，确认没有执行应用。
- 测试未授权应用、错误格式版本、停用工具、输出空间不足及拒绝审批。任何失败都不应产生写入或显示虚假的成功消息。
