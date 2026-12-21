import json


def read_manifest(path):
    """One JSON object per line: {"audio", "text", "duration"?, "gender"?, "age"?, "dialect"?}."""
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items
