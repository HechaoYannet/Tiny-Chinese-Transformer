"""群聊 CSV → 训练用 TXT"""
import csv, re, shutil
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "TrainingData" / "hyt叉手大喊不要—东22(45660022601@chatroom)" / "hyt叉手大喊不要—东22.csv"
OUTPUT_DIR = PROJECT_ROOT / "TrainingData"

# 判断是否为中文实名（2-3字、常见姓氏模式）
def is_real_name(name):
    if not name or len(name) > 4:
        return False
    # 纯中文，2-3字
    if re.match(r'^[一-鿿]{2,3}$', name):
        return True
    # 英文+中文混合 或 纯英文 → 昵称
    return False

# 读 CSV，构建发送人映射
senders = set()
messages = []
with open(CSV_PATH, encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row.get('类型') != '文本':
            continue
        sender = row.get('发送人', '').strip()
        content = row.get('内容', '').strip()
        if not sender or not content:
            continue
        if len(content) < 1:
            continue
        time_str = row.get('时间', '')
        day = time_str[:10] if time_str else 'unknown'
        senders.add(sender)
        messages.append((day, sender, content))

# 匿名映射：实名 → 同学NNN，昵称保留
anon = {}
counter = 1
for s in sorted(senders):
    if is_real_name(s):
        anon[s] = f'同学{counter}'
        counter += 1
    else:
        anon[s] = s  # 昵称保留

# 按天分组输出
grouped = defaultdict(list)
for day, sender, content in messages:
    # 清洗内容
    content = re.sub(r'1[3-9]\d{9}', '[手机]', content)
    content = re.sub(r'https?://\S+', '[链接]', content)
    anon_sender = anon.get(sender, sender)
    grouped[day].append(f'{anon_sender}: {content}')

output_dir = OUTPUT_DIR
output_dir.mkdir(exist_ok=True)
total_files = 0
total_chars = 0

for day, lines in sorted(grouped.items()):
    text = '\n'.join(lines)
    if len(text) < 300:
        continue
    fname = f'groupchat_{day}.txt'
    (output_dir / fname).write_text(text, encoding='utf-8')
    total_files += 1
    total_chars += len(text)

# 清理（默认关闭，保护源文件）
# shutil.rmtree(CSV_PATH.parent, ignore_errors=True)

print(f'完成: {total_files} 文件, {total_chars} 字符')
print(f'发送人: {len(senders)} → {counter - 1} 个实名已匿名')
