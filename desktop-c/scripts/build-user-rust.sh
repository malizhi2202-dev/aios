#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dist

feature_list=",${AIOS_FEATURES:-},"
has_feature() { [[ "$feature_list" == *",$1,"* ]]; }

root_parent="$(cd .. && pwd)"
toolchain_root="$root_parent/.toolchain"
if [[ -z "${CARGO_HOME:-}" && -d "$toolchain_root/cargo/bin" ]]; then
    if command -v cygpath >/dev/null 2>&1; then CARGO_HOME="$(cygpath -w "$toolchain_root/cargo")"; else CARGO_HOME="$toolchain_root/cargo"; fi
    export CARGO_HOME
fi
if [[ -z "${RUSTUP_HOME:-}" && -d "$toolchain_root/rustup" ]]; then
    if command -v cygpath >/dev/null 2>&1; then RUSTUP_HOME="$(cygpath -w "$toolchain_root/rustup")"; else RUSTUP_HOME="$toolchain_root/rustup"; fi
    export RUSTUP_HOME
fi
if [[ -z "${RUSTUP_TOOLCHAIN:-}" && -d "$toolchain_root/rustup/toolchains/stable-x86_64-pc-windows-gnu" ]]; then
    RUSTUP_TOOLCHAIN=stable-x86_64-pc-windows-gnu
    export RUSTUP_TOOLCHAIN
fi

rustc_bin="${RUSTC:-}"
if [[ -z "$rustc_bin" ]] && command -v rustc >/dev/null 2>&1; then rustc_bin="$(command -v rustc)"; fi
if [[ -z "$rustc_bin" && -x "$toolchain_root/cargo/bin/rustc.exe" ]]; then rustc_bin="$toolchain_root/cargo/bin/rustc.exe"; fi
if [[ -z "$rustc_bin" ]]; then
    echo "Rust fallback needs rustc and the x86_64-unknown-none target." >&2
    exit 1
fi

sysroot="$($rustc_bin --print sysroot)"
host="$($rustc_bin -vV | sed -n 's/^host: //p')"
if command -v cygpath >/dev/null 2>&1; then sysroot="$(cygpath -u "$sysroot")"; fi
rust_lld="$sysroot/lib/rustlib/$host/bin/rust-lld"
[[ -x "$rust_lld" ]] || rust_lld="$rust_lld.exe"
if [[ ! -x "$rust_lld" ]]; then
    echo "Rust fallback could not find rust-lld for $host." >&2
    exit 1
fi

"$rustc_bin" --edition=2021 scripts/inspect-user-elf.rs -o dist/inspect-user-elf.exe

assemble_link() {
    local name="$1" source="$2" elf="$3" layout="$4"
    shift 4
    local asm_input="dist/.${name}-llvm.s"
    local rust_asm_path
    {
        for symbol in "$@"; do printf '.set %s, 1\n' "$symbol"; done
        printf '.include "%s"\n' "$source"
    } > "$asm_input"
    rust_asm_path="$PWD/$asm_input"
    if command -v cygpath >/dev/null 2>&1; then rust_asm_path="$(cygpath -w "$rust_asm_path" | sed 's/\\/\//g')"; fi
    AIOS_USER_ASM="$rust_asm_path" "$rustc_bin" \
        --crate-name "user_${name//-/_}" --crate-type lib --target x86_64-unknown-none --emit=obj \
        scripts/assemble-user.rs -o "dist/$name.o"
    "$rust_lld" -flavor gnu -m elf_x86_64 -z max-page-size=0x1000 \
        -T user/link.ld -o "$elf" "dist/$name.o"
    dist/inspect-user-elf.exe "$elf" > "$layout"
}

workspace_defs=()
if has_feature ata-workspace-test || has_feature workspace-fault-test; then workspace_defs+=(WORKSPACE_TEST); fi
if has_feature workspace-fault-test; then workspace_defs+=(WORKSPACE_FAULT_TEST); fi
if has_feature file-workspace-test || has_feature file-fault-test; then workspace_defs+=(FILE_WORKSPACE_TEST); fi
if has_feature file-fault-test; then workspace_defs+=(FILE_FAULT_TEST); fi
package_defs=()
if has_feature package-store-test; then package_defs+=(PACKAGE_STORE_TEST); fi
task_defs=()
if has_feature task-workspace-test; then task_defs+=(TASK_WORKSPACE_TEST); fi

assemble_link user-check user/check.S dist/user-check.elf dist/user-elf-layout.log
for program in init child; do
    assemble_link "user-$program" "user/$program.S" "dist/user-$program.elf" "dist/user-$program-layout.log" \
        "${workspace_defs[@]}" "${package_defs[@]}" "${task_defs[@]}"
done
for app in alpha beta; do
    assemble_link "package-$app" "user/app-$app.S" "dist/package-$app.elf" "dist/package-$app-layout.log"
done
