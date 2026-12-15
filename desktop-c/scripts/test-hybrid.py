"""Smoke-test the same Qwen GGUF and engine in CPU, split and CUDA projection modes."""
import json, subprocess,sys
from pathlib import Path
model=Path(__file__).resolve().parents[2]/'models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
def check(pct,budget=3000):
    p=subprocess.run([sys.argv[1],model,str(pct),str(budget)],input='4 只回答数字，23乘以7等于几？\n',text=True,
                     encoding='utf8',stdout=subprocess.PIPE,timeout=120,check=True)
    out=json.loads(p.stdout.splitlines()[-1])
    assert out.get('gpu_rows',0)>0 if pct else out.get('gpu_rows')==0, out
    assert out['cpu_rows']>0 if pct<100 else out['cpu_rows']==0, out
    if 0<pct<100:
        assert out['split_calls']>0 and out['overlap_checks']>0, out
    assert bytes(out['bytes']).decode()=='161', out
    assert out['resident']<=budget*1024*1024
    print(pct,budget,out['resident'],out['cpu_rows'],out['gpu_rows'],out['split_calls'],out['pending_at_cpu_start'])
    return out
split,cpu,gpu=map(check,[95,0,100])
assert split['ids']==cpu['ids']==gpu['ids']
assert split['cpu_rows']+split['gpu_rows']==cpu['cpu_rows']==gpu['gpu_rows']
limited=check(95,512)
assert limited['ids']==cpu['ids'] and limited['cpu_rows']>split['cpu_rows']
assert limited['cpu_rows']+limited['gpu_rows']==cpu['cpu_rows']
print('PASS identical token IDs and accounted projection rows')
