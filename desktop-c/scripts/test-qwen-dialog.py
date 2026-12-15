"""Boot the non-smoke desktop and exercise the keyboard path without a host inference process."""
import argparse, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path

base = Path(__file__).resolve().parents[1]
bin_dir = base.parent / ".toolchain/msys64/ucrt64/bin"
fw = bin_dir.parent / "share/qemu"
parser = argparse.ArgumentParser()
parser.add_argument("boot", type=Path)
parser.add_argument("--timeout", type=int, default=1500)
parser.add_argument("--desktop", action="store_true",help="Test input, help and persistent files without loading weights")
parser.add_argument("--paging",action="store_true",help="Test IME paging under --desktop")
args = parser.parse_args()
run = Path(tempfile.mkdtemp(prefix="qwen-dialog-", dir=base/"dist"))
print(run, flush=True)
shutil.copyfile(fw/"edk2-i386-vars.fd", run/"vars.fd")
service = base/"dist/ar5-qemu"/(run.name+".raw")
service.parent.mkdir(exist_ok=True)
subprocess.run([sys.executable, base/"scripts/make-ar5-fixture.py", service], check=True)
model = base/"dist/qwen-model/model-flat.vmdk"
command = [
    bin_dir/"qemu-system-x86_64.exe", "-machine", "pc,accel=tcg", "-m", "3072",
    "-drive", f"if=pflash,format=raw,readonly=on,file={fw/'edk2-x86_64-code.fd'}",
    "-drive", "if=pflash,format=raw,file=vars.fd",
    "-drive", f"if=ide,index=0,format=raw,file={service}",
    "-drive", f"if=ide,index=1,format=vmdk,snapshot=on,file={args.boot.resolve()}",
    "-drive", f"if=ide,index=2,format=raw,snapshot=on,file={model}",
    "-boot", "order=c", "-display", "none", "-monitor", "stdio", "-serial", "file:guest.log",
    "-nic", "none", "-no-reboot",
]
compact=os.getenv("AIOS_COMPACT")=="1"
if compact:
    command.extend(["-vga","none","-device","VGA,xres=1024,yres=768"])
if args.desktop:
    command[command.index("-m")+1]="256"
    i=next(i for i,v in enumerate(command) if str(v).startswith("if=ide,index=2"))
    del command[i-1:i+1]
start = time.monotonic()
def wait_for(marker):
    while time.monotonic()-start < args.timeout:
        log = (run/"guest.log").read_bytes() if (run/"guest.log").exists() else b""
        if proc.poll() is not None or any(x in log for x in (b"AIOS SELFTEST FAIL", b"QWEN unavailable" if not args.desktop else b"SELFTEST FAIL", b"QWEN stage=99")):
            raise RuntimeError(log[-300:])
        if marker.encode() in log:
            print(round(time.monotonic()-start, 2), marker, flush=True)
            return log
        time.sleep(.25)
    # Keep partial output available on slow machines, but never treat it as a pass.
    if proc.poll() is None:
        hmp("screendump timeout.ppm")
    raise TimeoutError(marker)

def hmp(line):
    proc.stdin.write((line+"\n").encode("ascii"))
    proc.stdin.flush()
    time.sleep(.12)

with (run/"monitor.log").open("wb") as out:
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=out, stderr=out, cwd=run,
                            env=dict(os.environ, QEMU_AUDIO_DRV="none"))
    try:
        log = wait_for("AIOS M33 INPUT WAIT BLOCK slot=0")
        if args.desktop:
            def keys(*seq):
                for key in seq:
                    hmp("sendkey "+{" ":"spc",".":"dot","?":"shift-slash"}.get(key,key)+" 35")
            def capture(name):
                time.sleep(.35)
                hmp("screendump "+name+".ppm")
            if args.paging:
                import hashlib
                def click(dx,dy):
                    hmp(f"mouse_move {dx} {dy}")
                    hmp("mouse_button 1")
                    hmp("mouse_button 0")
                keys(*"echo","shift-semicolon","tab",*"shi")
                capture("first")
                keys("pgdn")
                capture("second")
                if (run/"first.ppm").read_bytes()==(run/"second.ppm").read_bytes():
                    raise AssertionError("PageDown did not change the candidate bar")
                keys("3",*"shi","right","2",*"shi")
                click(-99,89) if compact else click(-42,73)
                capture("mouse-next")
                click(-162,42)
                capture("picked")
                keys("tab","ret")
                # The signed demo provider reverses Unicode characters.
                # Check the request at submission separately from the provider output.
                wait_for("UI_REQUEST_HASH sha256="+hashlib.sha256("试式试".encode()).hexdigest())
                wait_for("UI_RESULT_HASH handle=2 sha256="+hashlib.sha256("试式试".encode()).hexdigest())
                keys("ctrl-t",*"task run echo","shift-semicolon","tab",*"nihao","pgdn","pgdn")
                capture("terminal")
                keys("2","spc","tab","ret")
                wait_for("UI_REQUEST_HASH sha256="+hashlib.sha256("倪好".encode()).hexdigest())
                wait_for("UI_RESULT_HASH handle=3 sha256="+hashlib.sha256("好倪".encode()).hexdigest())
                print("PASS keyboard and pointer paging in chat and phrase paging in terminal")
                sys.exit(0)
            keys("ctrl-t","shift-h","e","l","p","ret")
            capture("help")
            keys(*"tasks","ret")
            capture("tasks")
            keys(*"gui","ret","tab",*"nihaoshijie","spc")
            capture("chinese")
            keys("esc","ctrl-spc",*"can you help me create a file?","ret")
            capture("review")
            before=(run/"guest.log").read_text(errors="replace")
            assert "workspace=11 op=18" not in before
            keys("ctrl-x","ctrl-t",*"ls","ret")
            wait_for("workspace=11 op=20 result=0")
            keys(*"gui","ret",*"please create a file named demo.txt","ret","ctrl-a")
            wait_for("workspace=11 op=18 result=1")
            capture("created")
            keys("ctrl-f")
            capture("files")
            keys("esc","ctrl-t",*"create hello.txt Hello".lower(),"ret","ctrl-a")
            wait_for("workspace=11 op=18 result=2")
            keys(*"create hello.txt overwrite","ret","ctrl-a",*"cat hello.txt","ret")
            wait_for("workspace=11 op=19 result=5")
            capture("cat")
            keys(*"ls","ret")
            log=wait_for("workspace=11 op=20 result=2")
            assert log.count(b"workspace=11 op=18 result=")==2
            capture("list")
            keys(*"gui","ret","tab",*"chuangjianwenjian","spc","ret")
            capture("zh-review")
            keys("ctrl-a")
            wait_for("workspace=11 op=18 result=3")
            keys("ctrl-f")
            capture("zh-files")
            print("PASS guest file review, cancellation, English and Chinese creates, no overwrite, read and list")
            sys.exit(0)
        if b"QWEN SHA256 PASS" not in log or b"QWEN stage=" in log:
            raise RuntimeError("Expected a verified release build without smoke prompts")
        for key in ("ctrl-spc", *"nihao", "spc", "ret"):
            hmp("sendkey "+key+" 45")
        wait_for("AIOS QWEN stage=1 count=6")
        hmp("screendump input.ppm")
        wait_for("AIOS QWEN stage=4 count=10 value=0")
        time.sleep(.5)
        hmp("screendump answer.ppm")
        time.sleep(.5)
        if (run/"answer.ppm").stat().st_size < 1000000:
            raise RuntimeError("Missing guest screenshot")
        print("PASS guest GUI 4B Chinese prompt and 10 generated tokens", flush=True)
    finally:
        if proc.poll() is None:
            hmp("quit")
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
