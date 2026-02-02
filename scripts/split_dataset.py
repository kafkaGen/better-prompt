import json
import random


def split_dataset() -> None:
    with open("data/gaia/validation_enriched.json") as f:
        data = json.load(f)

    train_size = 0.65

    level_1_data = [x for x in data if x["Level"] == "1"]
    level_2_data = [x for x in data if x["Level"] == "2"]

    random.shuffle(level_1_data)
    random.shuffle(level_2_data)

    split_1 = int(len(level_1_data) * train_size)
    split_2 = int(len(level_2_data) * train_size)

    train_data = level_1_data[:split_1] + level_2_data[:split_2]
    val_data = level_1_data[split_1:] + level_2_data[split_2:]

    random.shuffle(train_data)
    random.shuffle(val_data)

    train_data = train_data[-35:]
    val_data = val_data[-35:]

    print(f"Train data: {len(train_data)}")
    print(f"Val data: {len(val_data)}")

    with open("data/gaia/train.json", "w") as f:
        json.dump(train_data, f, indent=4, ensure_ascii=False)

    with open("data/gaia/val.json", "w") as f:
        json.dump(val_data, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    random.seed(42)
    split_dataset()
