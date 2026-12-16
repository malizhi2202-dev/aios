//! Host tutorial. The callback simulates model output. No guest code is executed.
use aios::{
    agent_harness::{AgentHarness, InferenceEnd, TextBuf, ToolOutcome, ToolSpec},
    aios_cap::{CapAction, CapPermission, RECORD_BYTES},
    elf::Image,
    package_format::PackageView,
    package_policy::{CapabilityGrant, PackagePolicy, SupportedSchema},
    package_signature::TrustStore,
};

const APP: &str = "org.example.reverse";
const ACTION: &str = "reverse.text.v1";
const CALL: &str = "[TOOL:reverse.text.v1 AIOS你好]";
type Harness = AgentHarness<4, 4>;

// This example trusts only the repository's public test fixture. Never deploy its key.
fn check_test_package(bytes: &[u8]) {
    let package = PackageView::parse(bytes).expect("package format");
    TrustStore::test_store().verify(&package).expect("test signature");
    let schemas = [SupportedSchema { id: "text.v1", version: 1 }];
    let grants = [CapabilityGrant {
        app_id: APP,
        capability_id: ACTION,
        permissions: &[],
        side_effect_flags: 0,
    }];
    PackagePolicy::new(1, &schemas, &grants)
        .check_package(&package)
        .expect("example policy");
    assert_eq!(package.app_id, APP);
    assert_eq!(package.capabilities().count(), 1);
    assert_eq!(package.capabilities().next().unwrap().id, ACTION);
    Image::parse(package.elf).expect("provider ELF");
    println!("Package OK: {APP} / {ACTION}");
}

// Mirrors user/app-alpha.S for valid UTF-8. This is a local function, not a syscall.
fn reverse(args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
    if args.is_empty() || args.len() > 512 || args.contains('\0') {
        out.set("Expected 1..512 bytes of UTF-8 without NUL");
        return ToolOutcome::Failed;
    }
    out.clear();
    let mut buf = [0u8; 4];
    for ch in args.chars().rev() {
        out.push_str(ch.encode_utf8(&mut buf));
    }
    ToolOutcome::Completed
}

fn register(h: &mut Harness, wire: &[u8]) -> bool {
    if wire.len() != RECORD_BYTES {
        return false;
    }
    let Some(cap) = CapAction::decode(wire) else {
        return false;
    };
    // A checksum is not authorization. Bind only this known action in our private registry.
    if cap.app_id.as_str() != APP
        || cap.action_id.as_str() != ACTION
        || cap.permission != CapPermission::ReadOnly
    {
        return false;
    }
    h.tools.register(ToolSpec {
        name: cap.action_id.as_str(),
        triggers: cap.intent_hints.as_str(),
        requires_approval: false,
        volatile_read: true,
        mutates_state: false,
        dynamic_pkg: true,
        handler: reverse,
    })
}

fn descriptor() -> [u8; RECORD_BYTES] {
    let mut wire = [0; RECORD_BYTES];
    CapAction::new(
        APP,
        ACTION,
        "反转文本|倒序文字",
        "app://org.example.reverse/main",
        CapPermission::ReadOnly,
    )
    .encode(&mut wire);
    wire
}

fn main() {
    if let Some(path) = std::env::args_os().nth(1) {
        check_test_package(&std::fs::read(path).expect("read .aiospkg"));
    }
    demo();
}

fn demo() {
    let wire = descriptor();
    let mut out = TextBuf::<512>::new();
    let mut demo = Harness::new();
    assert!(register(&mut demo, &wire));
    let report = demo.run_engine_turn("请把 AIOS你好 从后往前排", &mut out, |_, reply| {
        println!("Simulated model: {CALL}");
        reply.set(CALL);
        InferenceEnd::Eos
    });
    assert_eq!(report.tools_invoked, 1);
    assert_eq!(report.last_tool.as_str(), ACTION);
    assert_eq!(out.as_str(), "好你SOIA");
    println!("Host tool: {}", out.as_str());

    // In the desktop, an authorized route selects the tool and passes only its data.
    let mut desktop = Harness::interactive();
    assert!(register(&mut desktop, &wire));
    assert_eq!(desktop.execute_selected(ACTION, "AIOS你好", &mut out), ToolOutcome::Completed);
    assert_eq!(out.as_str(), "好你SOIA");
    println!("Selected action: {}", out.as_str());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_call_paths() {
        demo();
    }

    #[test]
    fn reject_empty_arguments() {
        let mut h = Harness::interactive();
        assert!(register(&mut h, &descriptor()));
        let mut out = TextBuf::new();
        assert_eq!(h.execute_selected(ACTION, "", &mut out), ToolOutcome::Failed);
    }
    #[test]
    fn desktop_text_cannot_authorize_a_call() {
        let mut h = Harness::interactive();
        assert!(register(&mut h, &descriptor()));
        let mut out = TextBuf::new();
        let report = h.run_engine_turn(CALL, &mut out, |_, reply| {
            reply.set(CALL);
            InferenceEnd::Eos
        });
        assert_eq!(report.tools_invoked, 0);
        assert_eq!(h.execute_selected(ACTION, "AB", &mut out), ToolOutcome::Completed);
        assert_eq!(out.as_str(), "BA");
        assert!(h.tools.set_enabled(ACTION, false));
        assert_eq!(h.execute_selected(ACTION, "AB", &mut out), ToolOutcome::Failed);
    }

    #[test]
    fn reject_invalid_or_unapproved_records() {
        let mut h = Harness::interactive();
        let mut wire = descriptor();
        assert!(!register(&mut h, &wire[..191]));
        wire[76] ^= 1;
        assert!(!register(&mut h, &wire));
        CapAction::new(APP, ACTION, "", "", CapPermission::Mutate).encode(&mut wire);
        assert!(!register(&mut h, &wire));
        CapAction::new("org.example.other", ACTION, "", "", CapPermission::ReadOnly).encode(&mut wire);
        assert!(!register(&mut h, &wire));
        assert_eq!(h.tools.active_count(), 0);
    }
}
