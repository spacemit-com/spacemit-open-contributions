"""Separate application check. Rebuild on the exact voice dictionary or reuse heldout.txt."""
import ctypes as c
import json
from pathlib import Path
import sys
import unicodedata
import string

TEXT = [
    "电量不足", "网络已连接", "设备已就绪", "前方有障碍物",
    "电机温度过高", "请检查摄像头", "正在返回充电站", "目标已到达",
    "请稍后再试", "灯光已关闭", "距离终点还有五米", "室内温度二十六度",
    "语音识别完成", "今天的天气很好", "请向左转", "服务启动失败",
    "请关闭电源后再更换传感器", "发现新设备", "文件已保存", "定时任务已停止",
]


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    lib = c.CDLL('libespeak-ng.so.1')
    if lib.espeak_Initialize(2,0,None,0x8000) <= 0:
        raise RuntimeError("cannot initialize eSpeak NG")
    if lib.espeak_SetVoiceByName(b'cmn-Latn-pinyin') != 0:
        raise RuntimeError("missing cmn-Latn-pinyin voice")
    fn = lib.espeak_TextToPhonemes
    fn.argtypes = [c.POINTER(c.c_char_p), c.c_int, c.c_int]
    fn.restype = c.c_char_p
    table = cfg["phoneme_id_map"]
    for key, text in zip(string.ascii_lowercase, TEXT):
        ptr = c.c_char_p(text.encode())
        seq = []
        while ptr.value:
            seq.append(fn(c.byref(ptr),1,2).decode().strip())
        ids = [*table["^"], *table["_"]]
        for char in unicodedata.normalize("NFD", ", ".join(seq))+".":
            if char in table:
                ids.extend(table[char])
                ids.extend(table["_"])
        ids.extend(table["$"])
        print(key,1.0,len(ids),*ids)


if __name__ == "__main__":
    main()
