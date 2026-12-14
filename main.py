#!/usr/bin/env python3
import argparse
import asyncio
from loguru import logger
import sys

from converter.loaders import load_json_file, load_txt_files
from converter.llm_client import LMStudioClient
from converter.preset_manager import PresetManager
from converter.pipeline import process_scenes
from converter.writer import (
    get_output_path,
    read_output,
    reset_output,
    resume_index_from_progress,
)
from config_manager import load_config
from converter.generator_runner import GeneratorConfig
from converter.profiles import PROFILES

logger.remove()
logger.add(sys.stderr, level="INFO")


async def async_generate(args, client):

    from converter.generator_runner import (
        get_state as get_generator_state,
        start_generation,
    )

    themes = [t.strip() for t in (args.theme or "").split(",") if t.strip()]
    model = args.model or ""
    preset = {}
    if model:
        model_info = {"id": model}
        try:
            for candidate in client.get_models():
                if candidate.get("id") == model:
                    model_info = candidate
                    break
        except Exception:
            pass
        preset = PresetManager().match_preset(model_info)
    config = GeneratorConfig(
        themes=themes,
        count=args.count,
        profile=args.profile,
        output_name=args.output,
        comment=args.comment,
        continue_file=args.resume,
        temperature=(
            args.generation_temperature
            if args.generation_temperature is not None
            else 0.2
        ),
        preset=preset,
        model=model,
    )

    logger.info(
        f"Генерация {config.count} сцен, профиль {config.profile}, "
        f"темы: {themes if themes else 'модель выбирает'}"
    )

    if not start_generation(config, client):
        logger.error("Генерация уже выполняется")
        return

    while True:
        state = get_generator_state()
        if state.done:
            break
        await asyncio.sleep(2)

    state = get_generator_state()
    logger.info(
        f"Готово: {state.generated} сцен, пропущено дубликатов: {state.skipped_duplicates}, "
        f"с нарушениями: {state.failed_checks}"
    )


async def async_main(args, client: LMStudioClient):
    if args.generate:
        await async_generate(args, client)
        return

    model = args.model
    if not model:
        models = client.get_models()
        if not models:
            logger.error("Не удалось получить список моделей")
            return
        model = models[0].get("id")
        logger.info(f"Модель не указана, использую: {model}")

    preset_patcher = PresetManager()
    model_info = {"id": model}
    try:
        for candidate in client.get_models():
            if candidate.get("id") == model:
                model_info = candidate
                break
    except Exception:
        pass
    preset = preset_patcher.match_preset(model_info)

    if not client.ensure_model_loaded(model, preset):
        logger.error(f"Не удалось загрузить модель {model}")
        return

    if args.input.endswith(".json"):
        scenes = load_json_file(args.input)
    else:
        scenes = load_txt_files(args.input)

    logger.info(f"Загружено {len(scenes)} сцен")
    logger.info(f"Пресет: {preset.get('name')}")

    output_stem = get_output_path(args.output).stem
    resume_index = (
        resume_index_from_progress(scenes, output_name=output_stem)
        if args.resume
        else 0
    )
    if resume_index:
        existing_count = len(read_output(get_output_path(output_stem), strict=False))
        if existing_count < resume_index:
            logger.warning(
                f"Resume index {resume_index} is beyond the {existing_count} scenes "
                "in the output file; restarting the run"
            )
            resume_index = 0
        else:
            logger.info(f"Продолжаю со сцены {resume_index}")

    if resume_index <= 0:
        # The pipeline appends incrementally; the old CLI wrote the same
        # results a second time on resume. One writer, one file.
        reset_output(output_stem)

    from converter.writer import calculate_input_hash

    await process_scenes(
        scenes=scenes,
        output_name=output_stem,
        comment=args.comment,
        profile=args.profile,
        client=client,
        model=model,
        preset=preset,
        resume_index=resume_index,
        input_hash=calculate_input_hash(scenes),
        max_concurrency=max(
            1,
            int(
                args.concurrency
                if getattr(args, "concurrency", None) is not None
                else load_config().max_concurrency
            ),
        ),
    )

    logger.info(f"Результат сохранен в {get_output_path(output_stem)}")


def _resolve_output(generate: bool, output) -> str:
    """Explicit -o always wins; only the DEFAULT differs per mode.

    The old code overrode a passed `-o result.json` together with the default
    one, because argparse cannot tell them apart — hence default=None here.
    """
    if output:
        return output
    return "generated.json" if generate else "result.json"


def main():
    config = load_config()

    parser = argparse.ArgumentParser(
        description="SDXL Prompt Studio"
    )
    parser.add_argument("--input", "-i", help="Input file or directory (конвертер)")
    parser.add_argument("--output", "-o", default=None, help="Output JSON file name")
    parser.add_argument("--url", default=config.lmstudio_url, help="LM Studio URL")
    parser.add_argument("--api-key", default=config.api_key, help="API Key")
    parser.add_argument("--model", "-m", default=config.model, help="Model name")
    profile_ids = [profile["id"] for profile in PROFILES]
    parser.add_argument(
        "--profile",
        "-p",
        default=config.profile if config.profile in profile_ids else "photoreal",
        choices=profile_ids,
        help="Rendering profile",
    )
    parser.add_argument("--comment", "-c", default="", help="Comment for LLM")
    parser.add_argument("--resume", "-r", action="store_true", help="Continue from progress")

    generator = parser.add_argument_group("Генератор сцен")
    generator.add_argument("--generate", "-g", action="store_true", help="Generate scenes instead of converting")
    generator.add_argument("--count", type=int, default=10, help="How many scenes to generate (1-1000)")
    generator.add_argument("--theme", "-t", default="", help="Comma separated themes; empty = model chooses")
    generator.add_argument(
        "--generation-temperature",
        type=float,
        default=None,
        help="Temperature for generation (default: 0.2)",
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Parallel LLM requests in the converter's two-phase pipeline (default: config.max_concurrency, 1 = sequential)",
    )

    args = parser.parse_args()
    args.output = _resolve_output(args.generate, args.output)

    if args.generate and args.input:
        logger.warning("--input игнорируется при --generate: запускается генерация сцен")

    if args.generate and args.count < 1:
        parser.error("--count must be >= 1")

    if not args.generate and not args.input:
        parser.error("--input is required unless --generate is used")

    client = LMStudioClient(base_url=args.url, api_key=args.api_key)

    if not client.test_connection():
        logger.error("Не удалось подключиться к LM Studio")
        return

    try:
        asyncio.run(async_main(args, client))
    except KeyboardInterrupt:
        logger.warning("Остановлено пользователем (Ctrl+C)")
        _stop_generator_and_wait()


def _stop_generator_and_wait(timeout: float = 30.0) -> None:
    """Stop the background generator/converter worker and wait for it."""
    from converter import generator_runner

    generator_runner.request_stop()
    future = getattr(generator_runner, "_future", None)
    if future is None:
        return
    try:
        future.result(timeout=timeout)
    except Exception:
        pass


if __name__ == "__main__":
    main()