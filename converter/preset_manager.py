import json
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
        arch = (model_info.get("architecture") or "").lower()
        model_id = (model_info.get("id") or "").lower()
        model_name = (
            model_info.get("display_name") or model_info.get("name") or model_id
        ).lower()

        params_str = model_info.get("params_string", "")
        params_b = self._parse_params_b(params_str, model_id, model_name)

        def _fits(preset: dict) -> bool:
            # Unknown parameter count (0.0) is not evidence that the model is
            # too small; known sizes must still meet the preset floor.
            if params_b <= 0:
                return True
            min_b = preset.get("min_params_b", 0)
            return params_b >= min_b

        def _excluded(preset: dict) -> bool:
            import re

            for pattern in preset.get("exclude_patterns", []):
                # Word boundaries: `vl` must not exclude an unrelated model
                # whose name merely contains those letters.
                regex = rf"(?<![a-z0-9]){re.escape(pattern.lower())}(?![a-z0-9])"
                if any(
                    re.search(regex, name)
                    for name in (model_name, model_id)
                ):
                    return True
            return False

        # Pass 1: exact architecture match. An architecture match identifies the
        # model family, so a substring coincidence in pass 2 must not override it.
        # Order of presets.json is significant: the first matching preset with
        # enough params wins (reasoning/thinking variants precede base ones,
        # specific families precede generic, generic is last).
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
    def _parse_params_b(params_str: str, model_id: str, model_name: str = "") -> float:
        """Best-effort parameter count in billions; 0.0 when unknown.

        The old 7.0 fallback let an unlabelled model pass the 7B filter of a
        family preset by accident.
        """
        import re

        for source in (params_str, model_id, model_name):
            if not source:
                continue
            match = re.search(r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*([bt])(?![a-z0-9])", source, re.IGNORECASE)
            if match:
                val = float(match.group(1))
                return val * 1000 if match.group(2).lower() == "t" else val
        return 0.0