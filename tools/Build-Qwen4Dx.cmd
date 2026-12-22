@echo off
setlocal
pushd "%~dp0.." || exit /b 1
node aios-inference-lab/prepare.cjs || goto :fail
set "OUT=output\35-lab-dx"
if /i "%~1"=="hot" set "OUT=output\35-lab-hot"
set "SRC=aios-inference-lab\src\host\qwen4\dx12"
if /i "%~1"=="hot2" set "OUT=output\35-lab-hot2"
if /i "%~1"=="hot3" set "OUT=output\35-lab-hot3"
if /i "%~1"=="room" set "OUT=output\35-lab-room"
if /i "%~1"=="cold" set "OUT=output\35-lab-cold"
if /i "%~1"=="fence" set "OUT=output\35-lab-fence"
if /i "%~1"=="phase" set "OUT=output\35-lab-phase"
if /i "%~1"=="draft" set "OUT=output\35-lab-draft"
if /i "%~1"=="moe" set "OUT=output\35-lab-moe"
if /i "%~1"=="hits" set "OUT=output\35-lab-hits"
if /i "%~1"=="slots" set "OUT=output\35-lab-slots"
if /i "%~1"=="stage" set "OUT=output\35-lab-stage"
if /i "%~1"=="stage2" set "OUT=output\35-lab-stage2"
if /i "%~1"=="timing" set "OUT=output\35-lab-timing"
if /i "%~1"=="undo" set "OUT=output\35-lab-undo"
if /i "%~1"=="reuse" set "OUT=output\35-lab-reuse"
if /i "%~1"=="ple" set "OUT=output\35-lab-ple"
if /i "%~1"=="general" set "OUT=output\aios-lab"
if not exist "%OUT%\release" mkdir "%OUT%\release" || goto :fail
if defined VSCMD_VER goto :compile
  for /f "usebackq tokens=*" %%V in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSPATH=%%V"
  if not defined VSPATH goto :fail
  call "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" || goto :fail
:compile
if /i not "%VSCMD_ARG_TGT_ARCH%"=="x64" goto :fail
dxc.exe -T cs_6_4 -E main -O3 -Fh "%OUT%\stripe.h" -Vn kShader "%SRC%\stripe.hlsl" || goto :fail
dxc.exe -D Q8_HEAD=1 -T cs_6_4 -E main -O3 -Fh "%OUT%\head8.h" -Vn kHead8 "%SRC%\stripe.hlsl" || goto :fail
dxc.exe -D Q8_HEAD=1 -D Q8_COMPACT=1 -T cs_6_4 -E main -O3 -Fh "%OUT%\compact8.h" -Vn kCompact8 "%SRC%\stripe.hlsl" || goto :fail
dxc.exe -T cs_6_4 -E main -O3 -Gis -Fh "%OUT%\head6.h" -Vn kHead6 "%SRC%\head6.hlsl" || goto :fail
dxc.exe -D Q8_DRAFT=1 -T cs_6_4 -E main -O3 -Fh "%OUT%\draft8.h" -Vn kDraft8 "%SRC%\stripe.hlsl" || goto :fail
cl.exe /nologo /O2 /EHsc /std:c++17 /LD /MD /I"%OUT%" /Fo"%OUT%\backend.obj" "%SRC%\backend.cpp" /link d3d12.lib dxgi.lib /OUT:"%OUT%\release\aios_dx12.dll" /IMPLIB:"%OUT%\aios_dx12.lib" || goto :fail
set "RUSTFLAGS=-C target-cpu=native"
cargo build --manifest-path aios-inference-lab/Cargo.toml --offline --locked --release --target-dir "%OUT%" || goto :fail
popd
exit /b 0
:fail
echo Qwen4 DX12 build failed. Check Visual Studio x64 C++ Build Tools, Windows SDK with dxc, and Rust. 1>&2
popd
exit /b 1
