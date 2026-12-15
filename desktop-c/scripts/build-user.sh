#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! { (command -v clang >/dev/null 2>&1 && command -v ld.lld >/dev/null 2>&1) || (command -v as >/dev/null 2>&1 && command -v ld >/dev/null 2>&1 && command -v readelf >/dev/null 2>&1); }; then
    exec bash scripts/build-user-rust.sh
fi
mkdir -p dist
if [[ "$(uname -s)" == MSYS* || "$(uname -s)" == MINGW* ]]; then
    if [[ -x /ucrt64/bin/clang.exe ]]; then PATH="/ucrt64/bin:$PATH"; export PATH; fi
    if ! command -v clang >/dev/null 2>&1 || ! command -v ld.lld >/dev/null 2>&1; then
        echo "MSYS build requires the bundled UCRT64 clang and ld.lld." >&2
        exit 1
    fi
    assembler=(clang --target=x86_64-unknown-linux-gnu -c)
    linker=(ld.lld -m elf_x86_64)
    feature_symbol=(-Wa,-defsym,WORKSPACE_TEST=1)
    fault_symbol=(-Wa,-defsym,WORKSPACE_FAULT_TEST=1)
    file_symbol=(-Wa,-defsym,FILE_WORKSPACE_TEST=1)
    file_fault_symbol=(-Wa,-defsym,FILE_FAULT_TEST=1)
    package_symbol=(-Wa,-defsym,PACKAGE_STORE_TEST=1)
    task_symbol=(-Wa,-defsym,TASK_WORKSPACE_TEST=1)
    m33_symbol=(-Wa,-defsym,M33_WORKBENCH=1)
else
    assembler=(as --64)
    linker=(ld -m elf_x86_64)
    feature_symbol=(--defsym WORKSPACE_TEST=1)
    fault_symbol=(--defsym WORKSPACE_FAULT_TEST=1)
    file_symbol=(--defsym FILE_WORKSPACE_TEST=1)
    file_fault_symbol=(--defsym FILE_FAULT_TEST=1)
    package_symbol=(--defsym PACKAGE_STORE_TEST=1)
    task_symbol=(--defsym TASK_WORKSPACE_TEST=1)
    m33_symbol=(--defsym M33_WORKBENCH=1)
fi
"${assembler[@]}" -o dist/user-check.o user/check.S
"${linker[@]}" -z max-page-size=0x1000 -T user/link.ld -o dist/user-check.elf dist/user-check.o
readelf -W -h -l dist/user-check.elf > dist/user-elf-layout.log
workspace=()
if [[ ",${AIOS_FEATURES:-}," == *,ata-workspace-test,* || ",${AIOS_FEATURES:-}," == *,workspace-fault-test,* ]]; then workspace+=("${feature_symbol[@]}"); fi
if [[ ",${AIOS_FEATURES:-}," == *,workspace-fault-test,* ]]; then workspace+=("${fault_symbol[@]}"); fi
if [[ ",${AIOS_FEATURES:-}," == *,file-workspace-test,* || ",${AIOS_FEATURES:-}," == *,file-fault-test,* ]]; then workspace+=("${file_symbol[@]}"); fi
if [[ ",${AIOS_FEATURES:-}," == *,file-fault-test,* ]]; then workspace+=("${file_fault_symbol[@]}"); fi
package=()
if [[ ",${AIOS_FEATURES:-}," == *,package-store-test,* || ",${AIOS_FEATURES:-}," == *,task-workspace-test,* ]]; then package+=("${package_symbol[@]}"); fi
task=()
if [[ ",${AIOS_FEATURES:-}," == *,task-workspace-test,* ]]; then task+=("${task_symbol[@]}"); fi
for prog in init child; do
    symbols=("${workspace[@]}")
    symbols+=("${package[@]}")
    symbols+=("${task[@]}")
    if [[ "$prog" == "child" && ",${AIOS_FEATURES:-}," == *,m33-workbench,* ]]; then symbols+=("${m33_symbol[@]}"); fi
    "${assembler[@]}" "${symbols[@]}" -o "dist/user-$prog.o" "user/$prog.S"
    "${linker[@]}" -z max-page-size=0x1000 -T user/link.ld -o "dist/user-$prog.elf" "dist/user-$prog.o"
    readelf -W -h -l "dist/user-$prog.elf" > "dist/user-$prog-layout.log"
done
if [[ ",${AIOS_FEATURES:-}," == *,m33-workbench,* ]]; then
    if [[ "${AIOS_M33_INPUT_SMOKE:-}" == "1" ]]; then
        "${assembler[@]}" -o dist/user-input-smoke.o user/input-smoke.S
        "${linker[@]}" -z max-page-size=0x1000 -T user/link.ld -o dist/user-input-smoke.elf dist/user-input-smoke.o
        readelf -W -h -l dist/user-input-smoke.elf > dist/user-input-smoke-layout.log
        cp dist/user-input-smoke.elf dist/user-init.elf
        cp dist/user-input-smoke-layout.log dist/user-init-layout.log
    else
        "${assembler[@]}" "${workspace[@]}" "${package[@]}" "${task[@]}" -o dist/user-display-smoke.o user/display-smoke.S
        "${linker[@]}" -z max-page-size=0x1000 -T user/link.ld -o dist/user-display-smoke.elf dist/user-display-smoke.o
        readelf -W -h -l dist/user-display-smoke.elf > dist/user-display-smoke-layout.log
        cp dist/user-display-smoke.elf dist/user-init.elf
        cp dist/user-display-smoke-layout.log dist/user-init-layout.log
    fi
fi
for app in alpha beta; do
    "${assembler[@]}" -o "dist/package-$app.o" "user/app-$app.S"
    "${linker[@]}" -z max-page-size=0x1000 -T user/link.ld -o "dist/package-$app.elf" "dist/package-$app.o"
    readelf -W -h -l "dist/package-$app.elf" > "dist/package-$app-layout.log"
done
