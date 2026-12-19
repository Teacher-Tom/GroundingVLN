"""Run a single grounded decision on RGB observations without Habitat."""

import argparse
import json
import signal
from dataclasses import asdict
from pathlib import Path

from PIL import Image, ImageDraw

from groundingvln.common.cache import DecompositionCache, add_cache_options, for_policy
from groundingvln.common.grounding import parse_grounding_tags
from groundingvln.common.prompts import NAV_SFT_SYSTEM_PROMPT, build_nav_sft_user_prompt
from groundingvln.policy.client import encode_image, generate
from groundingvln.policy.parsing import (
    _format_decomposed_subtasks_for_prompt,
    parse_json_object_with_audit,
)
from groundingvln.services import add_model_options, model_server


def panorama(paths):
    """Keep panel coordinates in left, front, right order."""
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    if len(images) == 1:
        return images[0]
    if len(images) != 3 or len({img.height for img in images}) != 1:
        raise ValueError("Supply a panorama or three panels of equal height")
    out = Image.new("RGB", (sum(i.width for i in images), images[0].height))
    left = 0
    for img in images:
        out.paste(img, (left, 0))
        left += img.width
    return out


def overlay(image, tags):
    result = image.copy()
    draw = ImageDraw.Draw(result)
    colors = {"obj": "#00e995", "prev_obj": "#51bbff", "target": "#ff6633"}
    for tag in tags:
        x, y = tag.point_2d
        x = round(x * (image.width - 1) / 1000)
        y = round(y * (image.height - 1) / 1000)
        color = colors[tag.kind]
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color, outline="black", width=2)
        draw.text((x + 8, y - 8), tag.label, fill=color, stroke_width=2, stroke_fill="black")
    return result


def read_history(path):
    """Load earlier user prompts, model responses and panoramas in chronological order."""
    if not path:
        return []
    turns = json.loads(path.read_text(encoding="utf-8"))
    return [
        (turn["prompt"], turn["response"], encode_image(panorama([path.parent / turn["image"]])))
        for turn in turns
    ]


def infer(url, args, image, decomposition):
    prompt = build_nav_sft_user_prompt(
        args.instruction,
        decomposed_subtasks_block=_format_decomposed_subtasks_for_prompt(decomposition),
    )
    response = generate(
        url,
        args.model_name,
        prompt,
        [encode_image(image)],
        history=read_history(args.history),
        system_prompt=NAV_SFT_SYSTEM_PROMPT,
        seed=args.seed,
    )
    save_decision(args, image, response, decomposition)


def save_decision(args, image, response, decomposition=None):
    decision, audit = parse_json_object_with_audit(
        response, allow_backtrack=True, require_cot_contract=True
    )
    body = response.partition("<think>")[2].partition("</think>")[0]
    tags, tag_error = parse_grounding_tags(body)
    output = dict(
        instruction=args.instruction,
        decomposition=decomposition,
        response=response,
        decision=decision,
        tags=[asdict(t) for t in tags],
        tag_error=tag_error,
        parse_audit=audit,
    )
    (args.output / "decision.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    overlay(image, tags).save(args.output / "grounding.png")
    if decision is None or tag_error is not None:
        raise ValueError("Invalid model output. Inspect decision.json")
    print(json.dumps(decision, ensure_ascii=False, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    backend = add_model_options(parser)
    backend.add_argument("--response", type=Path, help="Replay a plain-text response offline")
    images = parser.add_mutually_exclusive_group(required=True)
    images.add_argument("--image", type=Path, help="A stitched panorama")
    images.add_argument("--views", nargs=3, type=Path, metavar=("LEFT", "FRONT", "RIGHT"))
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--history", type=Path, help="Earlier turns as a JSON list")
    add_cache_options(parser)
    parser.add_argument(
        "--executor",
        choices=("rtabmap", "spf"),
        default="rtabmap",
        help="Select the same landmark cues as a closed-loop executor",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    image = panorama(args.views or [args.image])
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError("Use a new or empty output directory")
    if args.response:
        save_decision(args, image, args.response.read_text(encoding="utf-8"))
        return
    decomposition = None
    if not args.no_decompose:
        target = DecompositionCache(args.decomposition_cache).read(args.instruction)
        decomposition = for_policy(args.instruction, target, args.executor)
    with model_server(args) as url:
        infer(url, args, image, decomposition)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
