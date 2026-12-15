"""Offline trainer for a tiny, bounded, conditional character language model.
Only signed 8-bit tables, output alphabet and Rust decoder ship in the VM.
No user messages or external corpus are read.
"""
from pathlib import Path
import torch
from torch import nn

pairs = [
("hi|hello|hey|good morning|hello aios|hi there|hello there|hey there|greetings", "Hello! How can I help?"),
("你好|您好|你好啊|nihao|ni hao|早上好|你好aios", "你好！需要什么帮助？"),
("who are you|your name|what is your name|what are you|are you aios|who is this", "I am the AIOS desktop assistant."),
("你是谁|你叫什么|你是谁呀|nishishui|ni shi shui", "我是 AIOS 桌面助手。"),
("help|what can you do|can you help me|show help|what can i ask|how can you help", "Ask about tasks, typing or the terminal."),
("帮助|你能做什么|工作台|帮我|bangzhu|ninengzuoshenme", "我可以介绍任务、输入和终端。"),
("how do i open a terminal|terminal|open terminal|shell|how do i open the shell|open shell|terminal shortcut|where is the terminal|how to use shell", "Press Ctrl+T to open the shell."),
("终端|打开终端|怎么打开终端|zhongduan|dakaizhongduan", "按 Ctrl+T 打开终端。"),
("how to type chinese|pinyin|switch language|chinese|how do i type chinese|chinese input|type chinese|change language", "Ctrl+Space toggles Pinyin."),
("中文|输入中文|怎么输入中文|拼音|zhongwen|pinyinshuru", "按 Ctrl+空格切换拼音。"),
("how to approve|approve|approval|approve a task|how do i approve a task|how to approve a request", "Review the task, then press Ctrl+A."),
("审批|同意|怎么审批|shenpi", "先查看任务，再按 Ctrl+A 审批。"),
("cancel|cancel task|how do i cancel|stop a task|how to cancel a task|how do i cancel a task", "Select a task and press Ctrl+X."),
("取消|取消任务|怎么取消|quxiao", "选择任务，再按 Ctrl+X 取消。"),
("tasks|task|new task|how to run a task|example|echo example|show me a task|give an example", "Try echo:hello in the chat box."),
("任务|查询任务|回显|renwu|例子", "可以试试输入 echo:hello。"),
("thank you|thanks|thanks a lot|thank you so much|ok thanks", "You are welcome!"),
("谢谢|谢谢你|xiexie", "不客气！"),
("bye|goodbye|see you|see you later", "See you soon!"),
("再见|zaijian", "再见！"),
("where do you run|are you offline|local model|model|are you local|are you online|are you a model", "I run inside this guest, offline."),
("模型|本地模型|你在哪|moxing", "我在来宾内运行。"),
("how do i go back|back|return to desktop|gui|close shell|exit terminal|leave terminal", "Type gui in the shell to return."),
("weather|time|what is the time|news|what is the weather|random|abc|xyz|i am tired|tell me a joke|what do you know|music|how are you|other|something else|calculate|time now|today|are you ok|write code", "I only know a few AIOS topics."),
("天气|新闻|你好吗|今天|时间|打开网页|网页|查询", "我只了解一些工作台操作。"),
]
follow=[
("terminal","how","Press Ctrl+T to open the shell."),
("open shell","how","Press Ctrl+T to open the shell."),
("chinese","how","Ctrl+Space toggles Pinyin."),
("pinyin","how","Ctrl+Space toggles Pinyin."),
("approve","how","Review the task, then press Ctrl+A."),
("cancel","how","Select a task and press Ctrl+X."),
("终端","怎么做","按 Ctrl+T 打开终端。"),
("拼音","怎么做","按 Ctrl+空格切换拼音。"),
]
torch.manual_seed(14)
torch.set_num_threads(3)
root=Path(__file__).resolve().parents[1]/"user"
alphabet="\0"+"".join(sorted(set("".join(y for _,y in pairs))))
V=len(alphabet)
N=384
D=48
P=48
def features(x):
    v=torch.zeros(N)
    last=0
    for c in x.lower():
        if c in " !?。？！.,":continue
        code=ord(c)
        v[code%128]+=1
        v[128+(last*31+code)%256]+=1
        last=code
    return v/max(1,v.sum().item())*4
rows=[("",x,y) for phrases,y in pairs for x in phrases.split("|")]+follow*3
inputs=[]; targets=[]; prev=[]; pos=[]
for old,x,y in rows:
    context=features(x)+features(old)*0.5
    for i,c in enumerate(y+"\0"):
        inputs.append(context)
        prev.append(0 if i==0 else alphabet.index(y[i-1]))
        pos.append(i)
        targets.append(alphabet.index(c))
inputs=torch.stack(inputs)
targets=torch.tensor(targets)
prev=torch.tensor(prev)
pos=torch.tensor(pos)
# Additive context/last-token/position embeddings, clipped hidden state, tied-size readout.
weights=nn.Parameter(torch.randn(N+V+P+V,D)*.065)
opt=torch.optim.AdamW([weights],lr=.034)
for epoch in range(451):
    if epoch==300:opt.param_groups[0]['lr']=.008
    w=weights.clamp(-1.98,1.98)
    if epoch>180:w=w+((w*64).round()/64-w).detach()
    z=(inputs@w[:N]+w[N+prev]+w[N+V+pos]).clamp(-1,1)
    logits=z@w[-V:].T
    loss=nn.functional.cross_entropy(logits,targets)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if epoch%100==0:print(epoch,loss.item(),(logits.argmax(1)!=targets).sum().item(),flush=True)
assert (logits.argmax(1)==targets).all()
data=bytes((weights.detach()*64).round().clamp(-127,127).to(torch.uint8).flatten().tolist())
print("alphabet",V,"bytes",len(data))
(root/"dialog.i8").write_bytes(data)
(root/"dialog_alphabet.rs").write_text('pub const ALPHABET:&str="\\0'+alphabet[1:]+'";\npub const V:usize='+str(V)+';\n',encoding="utf8")
