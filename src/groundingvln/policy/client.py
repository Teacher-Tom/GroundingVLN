"""OpenAI-compatible chat transport shared by standalone and embodied inference."""

import base64
import io
import json
from urllib import error, request


def encode_image(image):
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _picture(data):
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def _user(prompt, images):
    items = [_picture(image) for image in images]
    return {"role": "user", "content": items + [{"type": "text", "text": prompt}]}


def generate(
    base_url,
    model,
    prompt,
    images,
    history=(),
    *,
    system_prompt,
    thinking=True,
    max_tokens=2048,
    seed=0,
):
    """Submit interleaved visual memory and the current observation to vLLM."""
    messages = [{"role": "system", "content": system_prompt}]
    for earlier, answer, frame in history:
        messages.extend([_user(earlier, [frame]), {"role": "assistant", "content": answer}])
    messages.append(_user(prompt, images))
    payload = {
        "messages": messages,
        "model": model,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": seed,
        "max_completion_tokens": max_tokens,
        "add_generation_prompt": True,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if not thinking:
        payload["bad_words"] = ["<think>", "</think>"]
    url = base_url.rstrip("/") + "/chat/completions"
    # Drop only the oldest context when a visual prompt exceeds the server budget.
    while True:
        req = request.Request(
            url, json.dumps(payload).encode(), {"Content-Type": "application/json"}
        )
        try:
            with request.urlopen(req, timeout=600) as response:
                result = json.load(response)
            break
        except error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            if exc.code == 400 and any(
                k in detail.lower()
                for k in ("context length", "context window", "maximum model length")
            ):
                if len(messages) > 2:
                    del messages[1:3]
                    continue
                if len(messages[-1]["content"]) > 2:
                    del messages[-1]["content"][0]
                    continue
            raise RuntimeError(f"Model request failed (HTTP {exc.code}): {detail[:512]}") from exc
    msg = result["choices"][0]["message"]
    content = msg.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("The model returned no decision text")
    reasoning = msg.get("reasoning") or msg.get("reasoning_content")
    if thinking and not content.lstrip().startswith("<think>"):
        prefix = f"{reasoning}\n</think>\n" if reasoning else ""
        content = "<think>\n" + prefix + content.lstrip()
    return content
