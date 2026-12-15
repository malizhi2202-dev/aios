"""Build the offline GB2312 syllable index with Windows ICU. No network or user input."""
import ctypes as c
import collections
import unicodedata
from pathlib import Path

icu = c.CDLL("icu.dll")
icu.utrans_openU.restype = c.c_void_p
status = c.c_int()
tr = c.c_void_p(icu.utrans_openU(c.c_wchar_p("Han-Latin"), -1, 0, None, 0, None, c.byref(status)))
if not tr or status.value > 0:
    raise RuntimeError("ICU Han-Latin unavailable")

def spell(ch):
    buf = c.create_unicode_buffer(ch, 40)
    length = c.c_int(1)
    end = c.c_int(1)
    icu.utrans_transUChars(tr, buf, c.byref(length), len(buf), 0, c.byref(end), c.byref(status))
    if status.value > 0:
        raise RuntimeError(status.value)
    s = unicodedata.normalize("NFD",buf.value).replace("u\u0308","v")
    return "".join(i for i in s if i.isascii() and i.isalpha()).lower()

# Common choices first. Less common homophones remain accessible with +/-.
primary = "的我你他她是好啊个在了有一不就人都和要这也很到说去给来做能新建文件帮请下吗名字中输入打开保存看可以需要什么为什么时上大世界里今天气用系统怎么工作任务测试电脑模型发消息问答翻译谢谢笔记本对话查找内容创建写读你好是谁"
groups = collections.defaultdict(list)
for ch in dict.fromkeys(primary + "".join(bytes((hi,lo)).decode("gb2312","ignore")
                       for hi in range(0xb0,0xf8) for lo in range(0xa1,0xff))):
    key=spell(ch)
    if key:
        groups[key].append(ch)
icu.utrans_close(tr)
for k,v in {"shi":"是时事十使市式试世师", "hao":"好号浩豪毫","ni":"你拟尼泥妮","wo":"我握窝卧沃",
            "jian":"建见件间简键","de":"的得德","wen":"问文闻温稳","zhong":"中种重",
            "xing":"行性型形星","hang":"行航杭","chang":"长常场厂唱","zhang":"张长章涨",
            "le":"了乐","yue":"月越约乐阅","lv":"绿旅率律吕","nv":"女","ma":"吗妈马嘛码"}.items():
    groups[k]=list(dict.fromkeys(v+"".join(groups[k])))
if len(groups)<380 or sum(map(len,groups.values()))<6700:
    raise RuntimeError("incomplete Han-Latin data")
out=Path(__file__).resolve().parents[1]/"src/input/pinyin-characters.txt"
out.write_bytes("".join(k+" "+"".join(groups[k])+"\n" for k in sorted(groups)).encode())
print(len(groups),sum(map(len,groups.values())),out.stat().st_size)
