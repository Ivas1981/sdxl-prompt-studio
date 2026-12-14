import re
import time
import asyncio
from typing import Optional, Any, Callable
import httpx
from openai import OpenAI
from openai.types.chat import ChatCompletion
from loguru import logger

from . import activity
from .schema import JSON_SCHEMA
from .preset_manager import PresetManager

MAX_RETRIES = 3
FALLBACK_RETRY_DELAY = 1
STATUS_TIMEOUT = 3.0
NATIVE_CACHE_TTL = 2.0


class LMStudioClient:
    def __init__(
        self,
        base_url: str = "http://localhost:1234",
        api_key: str = "lm-studio",
        timeout: int = 600
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        
        openai_kwargs = {
            "base_url": f"{self.base_url}/v1",
            "api_key": api_key if api_key else "lm-studio",
            "timeout": timeout
        }
        
        self.client = OpenAI(**openai_kwargs)
        self.preset_manager = PresetManager()
        self._supports_structured_output = True
        self._model_loaded = False
        # One pooled HTTP client instead of a fresh connection per native call.
        self._http = httpx.Client(timeout=timeout)
        # Short TTL cache for the native /api/v1/models endpoint: status/model
        # polling used to hit LM Studio on every UI render and every helper call.
        self._native_cache: dict = {"ts": 0.0, "models": None}
        self._native_cache_ttl = NATIVE_CACHE_TTL

    def _invalidate_native_cache(self) -> None:
        self._native_cache = {"ts": 0.0, "models": None}

    def close(self) -> None:
        try:
            self._http.close()
        except Exception:
            pass
    
    def test_connection(self) -> bool:
        """Fast health check.

        The OpenAI client is configured with a long timeout and default
        retries for generation. Using it here made every UI status check wait
        through 3 connection attempts when the server was offline. A short
        direct HTTP probe is enough to answer "is the API reachable?".
        """
        try:
            response = self._http.get(
                f"{self.base_url}/v1/models",
                headers=self._native_headers(),
                timeout=STATUS_TIMEOUT,
            )
            return response.status_code == 200
        except Exception:
            return False
    
    def get_models(self) -> list[dict]:
        """Available LLMs, enriched with native LM Studio metadata.

        Embedding models are excluded: they cannot generate completions and
        break preset matching / chat.
        """
        result = []
        try:
            models = self.client.models.list()
            native_map = {
                m.get("id"): m for m in self._get_all_native_models()
            }

            for m in models.data:
                d = m.model_dump() if hasattr(m, 'model_dump') else m.__dict__
                model_id = d.get("id", "")

                native = native_map.get(model_id)
                if native:
                    d.update(native)

                if d.get("type") in {"embedding", "embeddings"}:
                    continue

                result.append(d)
        except Exception:
            result = []

        # Some LM Studio/OpenAI-compatible setups return an empty /v1/models
        # while the native endpoint still knows the LLMs. Use it as a fallback so
        # the Settings tab is not left without a model list.
        if not result:
            try:
                result = [
                    m
                    for m in self._get_all_native_models()
                    if m.get("type") not in {"embedding", "embeddings"}
                ]
            except Exception:
                result = []
        return result
    
    def _native_headers(self) -> dict:
        headers = {}
        if self.client.api_key:
            headers["Authorization"] = f"Bearer {self.client.api_key}"
        return headers

    def _get_all_native_models(
        self, timeout: float = 10.0, strict: bool = False
    ) -> list[dict]:
        """All native model entries with a normalised `id` field.

        LM Studio's native API identifies models by `key`, while the OpenAI
        compatible endpoint uses `id` — normalise so both merge cleanly.
        `strict=True` is used by the status endpoint so an HTTP failure is not
        indistinguishable from a valid empty model list.
        """
        now = time.monotonic()
        if (
            not strict
            and self._native_cache.get("models") is not None
            and now - self._native_cache.get("ts", 0.0) < self._native_cache_ttl
        ):
            return [dict(model) for model in self._native_cache["models"]]
        try:
            response = self._http.get(
                f"{self.base_url}/api/v1/models",
                headers=self._native_headers(),
                timeout=timeout,
            )
            if response.status_code != 200:
                if strict:
                    raise RuntimeError(f"LM Studio HTTP {response.status_code}")
                return []
            data = response.json()
            models = data.get("models", data) if isinstance(data, dict) else data
            normalised = []
            for model in models:
                if not isinstance(model, dict):
                    continue
                if not model.get("id") and model.get("key"):
                    model = {**model, "id": model["key"]}
                normalised.append(model)
            self._native_cache = {"ts": time.monotonic(), "models": normalised}
            return [dict(model) for model in normalised]
        except Exception:
            if strict:
                raise
            return []
    
    def _loaded_from_native(self, models: list[dict]) -> list[dict]:
        loaded = []
        for model in models:
            instances = model.get("loaded_instances") or []
            if not instances:
                continue
            model_id = model.get("id") or model.get("key") or ""
            for inst in instances:
                if isinstance(inst, dict):
                    instance_id = inst.get("id") or inst.get("instance_id") or model_id
                    config = inst.get("config", {}) or {}
                    offload = config.get("offload_kv_cache_to_gpu", False)
                    context_length = config.get("context_length")
                else:
                    instance_id = inst
                    offload = False
                    context_length = None
                loaded.append({
                    "id": model_id,
                    "instance_id": instance_id,
                    "context_length": context_length,
                    "offload_kv_cache_to_gpu": bool(offload),
                })
        return loaded

    def get_loaded_models(self) -> list[dict]:
        """Return currently loaded model instances.

        Each entry carries the instance id and whatever the LM Studio native
        API exposes about its load config. The only reliable signal of GPU
        acceleration LM Studio reports here is `offload_kv_cache_to_gpu`: it is
        True when the model was loaded with KV cache (and so the heavy layers)
        offloaded to a GPU, False when it runs on CPU.
        """
        return self._loaded_from_native(self._get_all_native_models())

    def get_model_backend(self, model_name: str) -> str:
        """'GPU' if the loaded instance offloads KV cache to a GPU, else 'CPU'.

        LM Studio does not expose the actual compute device, so this reports the
        load configuration (KV cache offloaded to GPU) of the running instance —
        the practical signal for whether the model is GPU-accelerated.
        """
        if not model_name:
            return "CPU"
        for inst in self.get_loaded_models():
            if inst["id"] == model_name:
                return "GPU" if inst.get("offload_kv_cache_to_gpu") else "CPU"
        return "CPU"

    def get_model_context_length(self, model_name: str) -> Optional[int]:
        """max_context_length reported by LM Studio for a model."""
        for model in self._get_all_native_models():
            mid = model.get("id") or model.get("key")
            if mid == model_name:
                return model.get("max_context_length")
        return None
    
    def get_current_model(self) -> Optional[str]:
        try:
            loaded = self.get_loaded_models()
            return loaded[0]["id"] if loaded else None
        except Exception:
            return None
    
    def is_model_loaded(self, model_name: str) -> bool:
        return any(m["id"] == model_name for m in self.get_loaded_models())
    
    def unload_model(self, instance_id: str) -> bool:
        try:
            headers = {"Content-Type": "application/json", **self._native_headers()}
            response = self._http.post(
                f"{self.base_url}/api/v1/models/unload",
                json={"instance_id": instance_id},
                headers=headers,
                timeout=self.timeout
            )
            self._invalidate_native_cache()
            return response.status_code == 200
        except Exception as e:
            logger.warning(f"unload_model({instance_id}) failed: {e}")
            return False
    
    def unload_all_models(self, keep: Optional[str] = None) -> int:
        """Unload every loaded model except `keep`.

        Models owned by an active run are never evicted: unloading them would
        kill the converter/generator/editor/chat job mid-request.
        """
        protected = activity.active_models()
        unloaded = 0
        for inst in self.get_loaded_models():
            if keep and inst["id"] == keep:
                continue
            if inst["id"] in protected:
                logger.warning(f"Keeping model {inst['id']}: {activity.describe()}")
                continue
            if self.unload_model(inst["instance_id"]):
                unloaded += 1
                logger.info(f"Unloaded model instance: {inst['instance_id']}")
        return unloaded
    
    def ensure_model_loaded(self, model_name: str, preset: dict) -> bool:
        protected = activity.active_models()
        if protected and model_name not in protected:
            logger.warning(
                f"Refusing to switch to {model_name}: {activity.describe()} "
                f"(model {', '.join(sorted(protected))})"
            )
            return False
        loaded = self.get_loaded_models()
        desired_context = (preset or {}).get("load_params", {}).get("context_length")
        same = [m for m in loaded if m["id"] == model_name]
        if same:
            current_context = same[0].get("context_length")
            if (
                not desired_context
                or current_context is None
                or current_context == desired_context
            ):
                # LM Studio can hold several instances of the SAME model; the
                # extras only waste memory and confused the "loaded model"
                # status display.
                extra = same[1:]
                for inst in extra:
                    self.unload_model(inst["instance_id"])
                if extra:
                    logger.info(f"Unloaded {len(extra)} extra instance(s) of {model_name}")
                return True
            # The user changed Context Length in Settings; the old instance
            # would otherwise keep running with the previous context.
            logger.info(
                f"Reloading {model_name}: context {current_context} -> {desired_context}"
            )
            self.unload_model(same[0]["instance_id"])
            self._invalidate_native_cache()
            loaded = [m for m in self.get_loaded_models() if m["id"] != model_name]
        for inst in loaded:
            if inst["id"] != model_name and inst["id"] not in protected:
                self.unload_model(inst["instance_id"])
        self._invalidate_native_cache()
        return self.load_model(model_name, preset)
    
    def get_server_status(self) -> dict:
        """Status of the LM Studio API server for UI display."""
        status = {
            "online": False,
            "url": self.base_url,
            "loaded_model": None,
            "loaded_instances": 0,
            "error": None
        }
        try:
            # One native request is enough for both reachability and the
            # loaded-instance list. The old implementation additionally made
            # an OpenAI /v1/models call, doubling status latency.
            native = self._get_all_native_models(
                timeout=STATUS_TIMEOUT, strict=True
            )
            loaded = self._loaded_from_native(native)
            status["online"] = True
            status["loaded_instances"] = len(loaded)
            status["loaded_model"] = loaded[0]["id"] if loaded else None
        except Exception as e:
            # Older LM Studio builds may expose /v1 but not /api/v1/models.
            # Keep the server usable and report online with no loaded info.
            if self.test_connection():
                status["online"] = True
            else:
                status["error"] = str(e)
        return status
    
    def load_model(self, model_name: str, preset: dict) -> bool:
        try:
            load_params = preset.get("load_params", {}) if preset else {}
            body = {
                "model": model_name,
                "context_length": load_params.get("context_length", 4096),
                "flash_attention": load_params.get("flash_attention", False),
                "offload_kv_cache_to_gpu": load_params.get("offload_kv_cache_to_gpu", True),
                "echo_load_config": True
            }
            
            response = self._http.post(
                f"{self.base_url}/api/v1/models/load",
                json=body,
                headers={"Content-Type": "application/json", **self._native_headers()},
                timeout=self.timeout
            )
            self._invalidate_native_cache()
            if response.status_code != 200:
                logger.warning(f"load_model({model_name}) status {response.status_code}: {response.text[:200]}")
            return response.status_code == 200
        except Exception as e:
            logger.warning(f"load_model({model_name}) failed: {e}")
            return False
    
    async def chat_completion(
        self,
        model: str,
        system_prompt: str,
        user_message: str,
        structured: bool = True,
        preset: Optional[dict] = None
    ) -> Optional[str]:
        sampling = (preset or {}).get("sampling_params", {})
        reasoning = (preset or {}).get("reasoning", "off")
        supports_structured = (preset or {}).get("supports_structured_output", True) if preset else True
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]
        
        kwargs = self._chat_kwargs(
            model=model,
            messages=messages,
            sampling=sampling,
            reasoning=reasoning
        )
        
        use_structured = structured and supports_structured
        if use_structured:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "sdxl_scene_output",
                    "strict": True,
                    "schema": JSON_SCHEMA
                }
            }
        
        for attempt in range(MAX_RETRIES):
            try:
                response = await self._async_chat_completion(**kwargs)
                content = self._extract_content(response, raw=not use_structured)
                if content:
                    return content
                logger.warning(f"chat_completion attempt {attempt + 1}: empty content")
            except Exception as e:
                msg = str(e)
                if (
                    "exceed_context_size_error" in msg
                    or "exceeds the available context" in msg
                ):
                    logger.error(f"Context overflow, not retrying: {msg}")
                    return None
                logger.warning(f"chat_completion attempt {attempt + 1} failed: {e}")

            if use_structured:
                use_structured = False
                kwargs.pop("response_format", None)

            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(FALLBACK_RETRY_DELAY * (2 ** attempt))
                continue
            return None
        
        return None
    
    async def _async_chat_completion(self, **kwargs) -> ChatCompletion:
        loop = asyncio.get_running_loop()
        
        def sync_call():
            return self.client.chat.completions.create(**kwargs)
        
        return await loop.run_in_executor(None, sync_call)
    
    def _chat_kwargs(
        self,
        model: str,
        messages: list,
        sampling: dict,
        extra_body: Optional[dict] = None,
        reasoning: Optional[str] = None,
        stream: bool = False
    ) -> dict:
        body: dict[str, Any] = dict(extra_body or {})
        
        if "top_k" in sampling:
            body["top_k"] = sampling["top_k"]
        if "min_p" in sampling:
            body["min_p"] = sampling["min_p"]
        if "repeat_penalty" in sampling:
            body["repeat_penalty"] = sampling["repeat_penalty"]
        if reasoning and reasoning != "off":
            body["reasoning"] = reasoning
        
        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": sampling.get("temperature", 0.7),
            "top_p": sampling.get("top_p", 0.9),
            "max_tokens": sampling.get("max_tokens", 1024),
            "presence_penalty": sampling.get("presence_penalty", 0.5),
            "stream": stream,
        }
        
        if body:
            kwargs["extra_body"] = body
        return kwargs
    
    def stream_chat_completion(
        self,
        model: str,
        messages: list,
        sampling: Optional[dict] = None,
        reasoning: str = "off",
        should_stop: Optional[Callable[[], bool]] = None,
        stats: Optional[dict] = None
    ):
        """Stream a chat completion. Yields content chunks; writes metrics into `stats`."""
        if stats is None:
            stats = {}
        
        stats.update({
            "tokens": 0,
            "reasoning_tokens": 0,
            "tokens_per_second": 0.0,
            "elapsed": 0.0,
            "stopped": False,
            "error": None,
            "chars": 0,
        })
        
        sampling = sampling or {}
        start = time.time()
        
        try:
            stream = self.client.chat.completions.create(
                **self._chat_kwargs(
                    model=model,
                    messages=messages,
                    sampling=sampling,
                    reasoning=reasoning,
                    stream=True
                )
            )
            
            for chunk in stream:
                if should_stop and should_stop():
                    stats["stopped"] = True
                    break
                
                if not chunk.choices:
                    continue
                
                delta = chunk.choices[0].delta
                
                reasoning_text = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
                if reasoning_text:
                    stats["reasoning_tokens"] += len(reasoning_text.split())
                    continue
                
                content = delta.content or ""
                if content:
                    # The streaming API does not expose a reliable per-chunk
                    # token count. Chunks are not tokens, so use a stable
                    # approximation for the UI instead of a wrong exact number.
                    stats["chars"] += len(content)
                    yield content
        except Exception as e:
            logger.warning(f"stream_chat_completion failed: {e}")
            stats["error"] = str(e)
        finally:
            # Finalize metrics even when the consumer breaks early (Stop) or
            # closes the generator: the old post-loop code was skipped then.
            stats["elapsed"] = time.time() - start
            stats["tokens"] = max(0, round(stats.get("chars", 0) / 4))
            if stats["elapsed"] > 0:
                stats["tokens_per_second"] = stats["tokens"] / stats["elapsed"]
    
    def _extract_content(self, response, raw: bool = False) -> Optional[str]:
        try:
            content = response.choices[0].message.content
            if not content:
                return None
            if raw:
                return self._strip_fences(content)
            return self._sanitize_json(content)
        except Exception:
            return None

    @staticmethod
    def _strip_fences(text: str) -> str:
        """Remove accidental markdown fences from a non-JSON reply."""
        text = text.strip()
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        return text.strip()
    
    def _sanitize_json(self, text: str) -> Optional[str]:
        r"""Extract a JSON object/array from a model response.

        Must NOT use a non-greedy `\{.*\}` regex: prompt strings legitimately
        contain `{prompt}`, which would truncate the response at the first `}`.
        """
        if not text:
            return None

        text = text.strip()
        text = re.sub(r"^```json\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"^```\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

        candidate = self._balanced_json(text)
        if candidate:
            return candidate

        return None

    @staticmethod
    def _balanced_json(text: str) -> Optional[str]:
        """Return the outermost balanced {...} or [...] block, ignoring string bodies."""
        start = None
        depth = 0
        in_string = False
        escaped = False

        for i, ch in enumerate(text):
            if start is None:
                if ch in "{[":
                    start = i
                    depth = 1
                continue

            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue

            if ch == '"':
                in_string = True
            elif ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]

        return None

