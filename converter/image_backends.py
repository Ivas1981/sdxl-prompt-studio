"""Image generation integrations: Forge/A1111 txt2img and ComfyUI /prompt.

The editor stores prompts with the literal `{prompt}` placeholder (the subject
is supplied at render time). `substitute_subject` replaces it before sending
the prompt to an image backend. The backend functions return the saved PNG path.
"""

import base64
import json
import re
import time
from pathlib import Path
from typing import Optional

import httpx


def substitute_subject(positive: str, subject: str) -> str:
    """Replace every `{prompt}` placeholder with the concrete subject text."""
    subject = (subject or "").strip()
    text = positive or ""
    if not subject:
        return text
    return re.sub(r"\{\s*prompt\s*\}", subject, text, flags=re.IGNORECASE)


def _write_image_bytes(raw: bytes, output_dir: str | Path, filename: Optional[str]) -> str:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    name = filename or f"image_{int(time.time() * 1000)}.png"
    if not name.lower().endswith(".png"):
        name += ".png"
    path = directory / Path(name).name
    path.write_bytes(raw)
    return str(path)


def generate_automatic1111(
    base_url: str,
    prompt: str,
    negative_prompt: str = "",
    *,
    subject: str = "",
    width: int = 832,
    height: int = 1216,
    steps: int = 25,
    cfg_scale: float = 6.0,
    sampler: str = "DPM++ 2M Karras",
    seed: int = -1,
    timeout: float = 180.0,
    output_dir: str | Path = "outputs/images",
    filename: Optional[str] = None,
) -> str:
    """Call a Forge/Automatic1111 `/sdapi/v1/txt2img` endpoint and save the PNG."""
    url = base_url.rstrip("/") + "/sdapi/v1/txt2img"
    payload = {
        "prompt": substitute_subject(prompt, subject),
        "negative_prompt": negative_prompt or "",
        "width": int(width),
        "height": int(height),
        "steps": int(steps),
        "cfg_scale": float(cfg_scale),
        "sampler_name": sampler,
        "seed": int(seed),
    }
    response = httpx.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    images = data.get("images") if isinstance(data, dict) else None
    if not images:
        raise RuntimeError("Forge/A1111 returned no images")
    encoded = images[0]
    if isinstance(encoded, str) and encoded.startswith("data:"):
        encoded = encoded.split(",", 1)[-1]
    raw = base64.b64decode(encoded)
    return _write_image_bytes(raw, output_dir, filename)


def _fill_workflow(value, prompt: str, negative: str, seed: Optional[int], subject: str):
    if isinstance(value, dict):
        return {
            k: _fill_workflow(v, prompt, negative, seed, subject)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_fill_workflow(v, prompt, negative, seed, subject) for v in value]
    if isinstance(value, str):
        text = substitute_subject(value, subject)
        text = text.replace("{{PROMPT}}", prompt).replace("{{NEGATIVE}}", negative)
        if seed is not None:
            text = text.replace("{{SEED}}", str(seed))
        return text
    return value


def _workflow_has_prompt_placeholder(workflow: dict) -> bool:
    return "{{PROMPT}}" in json.dumps(workflow, ensure_ascii=False)


def generate_comfyui(
    base_url: str,
    workflow: dict,
    prompt: str,
    negative_prompt: str = "",
    *,
    subject: str = "",
    seed: Optional[int] = None,
    timeout: float = 180.0,
    poll_interval: float = 0.5,
    output_dir: str | Path = "outputs/images",
    filename: Optional[str] = None,
) -> str:
    """Submit a ComfyUI workflow (API format) and download the first output image.

    The workflow JSON must contain `{{PROMPT}}` and optionally `{{NEGATIVE}}` /
    `{{SEED}}` placeholders in its node string values. A workflow without
    `{{PROMPT}}` is rejected rather than submitted with the wrong prompt.
    """
    if not _workflow_has_prompt_placeholder(workflow):
        raise ValueError("ComfyUI workflow must contain {{PROMPT}} placeholder")
    base = base_url.rstrip("/")
    filled = _fill_workflow(workflow, prompt, negative_prompt or "", seed, subject)
    response = httpx.post(
        base + "/prompt",
        json={"prompt": filled, "client_id": "sdxl-prompt-studio"},
        timeout=timeout,
    )
    response.raise_for_status()
    prompt_id = response.json().get("prompt_id")
    if not prompt_id:
        raise RuntimeError("ComfyUI did not return prompt_id")

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        history = httpx.get(f"{base}/history/{prompt_id}", timeout=min(timeout, 30.0))
        history.raise_for_status()
        data = history.json()
        entry = data.get(prompt_id) if isinstance(data, dict) else None
        if isinstance(entry, dict):
            outputs = entry.get("outputs") or {}
            for node in outputs.values():
                images = node.get("images") if isinstance(node, dict) else None
                if images:
                    info = images[0]
                    params = {
                        "filename": info.get("filename", ""),
                        "subfolder": info.get("subfolder", ""),
                        "type": info.get("type", "output"),
                    }
                    image_resp = httpx.get(
                        f"{base}/view", params=params, timeout=min(timeout, 60.0)
                    )
                    image_resp.raise_for_status()
                    return _write_image_bytes(image_resp.content, output_dir, filename)
            status = entry.get("status") or {}
            if status.get("status_str") == "error":
                raise RuntimeError("ComfyUI workflow failed")
        time.sleep(poll_interval)
    raise TimeoutError(f"ComfyUI did not finish within {timeout} seconds")
