import json
import os
import tempfile

def load_json_db(path):
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except:
        return []


def save_json_db(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8",
                                     dir=os.path.dirname(path) or ".") as tmp:
        json.dump(data, tmp, indent=2, ensure_ascii=False)
        tmp_path = tmp.name

    if os.path.exists(path):
        try:
            os.replace(path, path + ".bak")
        except:
            pass

    os.replace(tmp_path, path)
