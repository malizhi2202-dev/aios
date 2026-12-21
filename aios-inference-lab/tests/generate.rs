use aios_inference_lab::host::gguf::GgufWriter;
use std::{
    fs,
    io::Write,
    process::{Command, Stdio},
};

// A tiny independent dense model: identity embeddings, tied head, zero
// attention/FFN residuals. Greedy generation always repeats the last ID.
#[test]
fn arbitrary_gguf_path_context_stop_and_independent_prompts() {
    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "llama");
    for (key, n) in [
        ("embedding_length", 64),
        ("block_count", 1),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 2),
        ("context_length", 32),
        ("feed_forward_length", 64),
    ] {
        w.add_u32(&format!("llama.{key}"), n);
    }
    let mut rows = vec![0.0; 64 * 64];
    for i in 0..64 {
        rows[i * 65] = 1.0;
    }
    w.add_f32_tensor("token_embd.weight", &[64, 64], &rows);
    for name in ["output_norm", "blk.0.attn_norm", "blk.0.ffn_norm"] {
        w.add_f32_tensor(&format!("{name}.weight"), &[64], &[1.0; 64]);
    }
    for name in [
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
    ] {
        w.add_f32_tensor(&format!("blk.0.{name}.weight"), &[64, 64], &[0.0; 4096]);
    }
    let file = std::env::temp_dir().join(format!(
        "aios-lab-{}-synthetic model.gguf",
        std::process::id()
    ));
    fs::File::create_new(&file)
        .unwrap()
        .write_all(&w.finish())
        .unwrap();
    let run = |input: &str| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_aios-lab"))
            .arg("generate")
            .arg(&file)
            .args(["3", "1", "7"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        child.wait_with_output().unwrap()
    };
    let valid = run("3 17\n\n31 7\n5\n");
    let long = run(&"1 ".repeat(30));
    let invalid = run("64\n");
    fs::remove_file(file).unwrap();
    let stderr = String::from_utf8(valid.stderr).unwrap();
    assert!(
        valid.status.success() && stderr.contains("arch=llama"),
        "{stderr}"
    );
    let stdout = String::from_utf8(valid.stdout).unwrap();
    assert_eq!(
        stdout.lines().collect::<Vec<_>>(),
        [
            r#"{"input":2,"stop":"limit","ids":[17, 17, 17]}"#,
            r#"{"input":2,"stop":"eos","ids":[7]}"#,
            r#"{"input":1,"stop":"limit","ids":[5, 5, 5]}"#,
        ]
    );
    assert!(
        !long.status.success() && String::from_utf8_lossy(&long.stderr).contains("exceeds context")
    );
    assert!(
        !invalid.status.success()
            && String::from_utf8_lossy(&invalid.stderr).contains("invalid token ID")
    );
}
