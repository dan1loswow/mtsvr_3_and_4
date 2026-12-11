"""Загрузка JSON и проверка основных параметров."""
import json
from pathlib import Path

MODELS = ("lambert", "blinn_phong", "oren_nayar")


def load_config(path):
    config_path = Path(path).resolve()
    data = json.loads(config_path.read_text(encoding="utf-8"))
    for key in ("input", "output", "light", "camera", "rendering"):
        if not isinstance(data.get(key), dict):
            raise ValueError(f"В конфигурации необходим раздел '{key}'")
    model = data.get("reflection_model", {}).get("type", "lambert")
    if model not in MODELS:
        raise ValueError(f"reflection_model.type должен быть одним из {MODELS}")
    data["reflection_model"]["type"] = model
    data["_base_dir"] = str(config_path.parent)
    return data
