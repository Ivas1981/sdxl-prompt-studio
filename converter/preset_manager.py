import json
import re
from pathlib import Path


PRESETS_FILE = Path(__file__).parent.parent / "presets.json"

if PRESETS_FILE.exists():
    with open(PRESETS_FILE, "r", encoding="utf-8") as f:
        PRESETS = json.load(f)
else:
    PRESETS = []


class PresetManager:
    def __init__(self, presets: list = None):
        self.presets = presets or PRESETS
    
    def match_preset(self, model_info: dict) -> dict:
        import re
        arch = (model_info.get("architecture") or "").lower()
        model_id = (model_info.get("id") or "").lower()
        model_name = (
            model_info.get("display_name") or model_info.get("name") or model_id
        ).lower()

        params_str = model_info.get("params_string", "")
        params_b = self._parse_params_b(params_str, model_id)

        def _fits(preset: dict) -> bool:
            min_b = preset.get("min_params_b", 0)
            return params_b >= min_b

        def _excluded(preset: dict) -> bool:
            return any(
                p.lower() in name
                for p in preset.get("exclude_patterns", [])
                for name in (model_name, model_id)
            )

        # Pass 1: exact architecture match. An architecture match identifies the
        # model family, so a substring coincidence in pass 2 must not override it.
        arch_matched = False
        for preset in self.presets:
            patterns = [p.lower() for p in preset.get("match_patterns", [])]
            if arch and arch in patterns:
                arch_matched = True
                if not _excluded(preset) and _fits(preset):
                    return preset

        if arch_matched:
            return self.get_generic_preset()

        # Pass 2: name / id substring match, only when the family is unknown.
        for preset in self.presets:
            patterns = [p.lower() for p in preset.get("match_patterns", [])]
            matches = any(p in model_name or p in model_id for p in patterns)
            if matches and not _excluded(preset) and _fits(preset):
                return preset

        return self.get_generic_preset()

    def get_generic_preset(self) -> dict:
        """Fallback preset for models with no matching preset."""
        for preset in self.presets:
            if preset.get("id") == "generic":
                return preset
        return self.presets[-1] if self.presets else {}

    @staticmethod
    def _parse_params_b(params_str: str, model_id: str) -> float:
        """Best-effort parameter count in billions from a params string or model id."""
        import re

        for source in (params_str, model_id):
            if not source:
                continue
            match = re.search(r"(\d+(?:\.\d+)?)\s*[bt]", source, re.IGNORECASE)
            if match:
                val = float(match.group(1))
                return val * 1000 if "t" in match.group(0).lower() else val
        return 7.0