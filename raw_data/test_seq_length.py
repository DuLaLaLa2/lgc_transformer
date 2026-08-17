from pathlib import Path

file_path = Path("/root/autodl-tmp/myproject_3D-SRPE/raw_data/RNA-495_Train.txt")

with open(file_path, "r", encoding="utf-8") as f:
    lines = [line.strip() for line in f if line.strip()]

lengths = []
ids = []

i = 0
while i < len(lines):
    if lines[i].startswith(">"):
        seq_id = lines[i][1:].split()[0]
        seq = lines[i + 1].strip()
        ids.append(seq_id)
        lengths.append(len(seq))
        i += 1
    i += 1

print("num sequences:", len(lengths))
print("max length:", max(lengths))
print("num > 1022:", sum(x > 1022 for x in lengths))

long_seqs = [(sid, l) for sid, l in zip(ids, lengths) if l > 1022]
print("long sequences:")
for sid, l in long_seqs:
    print(sid, l)