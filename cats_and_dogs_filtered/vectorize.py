from pathlib import Path

dogs_dir = Path(__file__).resolve().parent.parent / "Dataset" / "train" / "dogs"
count = 0
for entry in dogs_dir.iterdir():
    print(entry.name)
    count = count + 1

print(count)
