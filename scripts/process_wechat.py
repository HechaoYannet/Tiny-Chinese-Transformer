"""微信 CSV → 训练用 TXT 片段"""
import csv
import re
import shutil
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_DIR = PROJECT_ROOT / "TrainingData" / "李欣泽(wxid_wrs6r00r057m22)"
OUTPUT_DIR = PROJECT_ROOT / "TrainingData"

# 发件人匿名映射
ANON_MAP = {}
_anon_counter = [0]

def anon_name(name):
    if name not in ANON_MAP:
        ANON_MAP[name] = f"人{chr(65 + _anon_counter[0])}"  # 人A, 人B, ...
        _anon_counter[0] += 1
    return ANON_MAP[name]

def clean_text(text):
    """清洗消息内容。"""
    text = text.strip()
    # 跳过纯表情/纯符号
    if re.match(r'^\[.+\]$', text) and len(text) < 20:
        return ""
    # 去隐私
    text = re.sub(r'1[3-9]\d{9}', '[手机]', text)
    text = re.sub(r'https?://\S+', '[链接]', text)
    return text

# 读 CSV
all_texts = defaultdict(list)
with open(CSV_DIR / "李欣泽.csv", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row.get("类型") != "文本":
            continue
        sender = row.get("发送人", "?")
        content = clean_text(row.get("内容", ""))
        if not content:
            continue
        time = row.get("时间", "")
        day = time[:10] if time else "unknown"
        anon_sender = anon_name(sender)
        all_texts[day].append(f"{anon_sender}: {content}")

# 按天输出文件
output_dir = OUTPUT_DIR
output_dir.mkdir(exist_ok=True)
total_chars = 0
file_count = 0

for day, lines in sorted(all_texts.items()):
    text = "\n".join(lines)
    if len(text) < 200:  # 跳过太短的对话日
        continue
    filename = f"wechat_day_{day}.txt"
    filepath = output_dir / filename
    filepath.write_text(text, encoding="utf-8")
    total_chars += len(text)
    file_count += 1

# 删除 CSV 目录（默认关闭，保护源文件）
# shutil.rmtree(CSV_DIR, ignore_errors=True)

print(f"完成: {file_count} 个文件, {total_chars} 字符")
print(f"联系人匿名映射: {ANON_MAP}")
