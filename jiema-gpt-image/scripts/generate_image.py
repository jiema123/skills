#!/usr/bin/env python3
"""Generate images with the Jiema GPT Image OpenAI-compatible API.

Environment:
  JIEMA_GPT_IMAGE_API_KEY   Required unless --api-key is provided.
  JIEMA_GPT_IMAGE_BASE_URL  Optional. Default: https://gpt.justnow.uk/v1

Example:
  python3 generate_image.py \
    --prompt "一张现代科技风格的 AI 写作工具宣传图" \
    --output-dir ./images \
    --filename image.png \
    --size 1024x1024
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any


DEFAULT_BASE_URL = "https://gpt.justnow.uk/v1"
DEFAULT_MODEL = "gpt-image-2"


def slugify(text: str, max_len: int = 40) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "-", text)
    text = re.sub(r"-+", "-", text).strip("-")
    return (text[:max_len].strip("-") or "image")


def http_json(url: str, api_key: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {err[:2000]}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Request failed: {e}") from e

    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Response is not JSON: {raw[:2000]}") from e


def download_url(url: str, path: pathlib.Path, timeout: int) -> None:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        path.write_bytes(resp.read())


def output_path(base_dir: pathlib.Path, filename: str, index: int, total: int) -> pathlib.Path:
    p = base_dir / filename
    if total <= 1:
        return p
    stem = p.stem
    suffix = p.suffix or ".png"
    return p.with_name(f"{stem}-{index + 1}{suffix}")


def main() -> int:
    parser = argparse.ArgumentParser(description="使用 Jiema GPT Image API 生成图片")
    parser.add_argument("--prompt", required=True, help="生图提示词")
    parser.add_argument("--output-dir", default=".", help="图片保存目录")
    parser.add_argument("--filename", default=None, help="输出文件名，例如 image.png")
    parser.add_argument("--size", default="1024x1024", help="图片尺寸，例如 1024x1024")
    parser.add_argument("--n", type=int, default=1, help="生成图片数量")
    parser.add_argument("--model", default=os.environ.get("JIEMA_GPT_IMAGE_MODEL", DEFAULT_MODEL))
    parser.add_argument("--base-url", default=os.environ.get("JIEMA_GPT_IMAGE_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--api-key", default=os.environ.get("JIEMA_GPT_IMAGE_API_KEY"))
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--save-response", action="store_true", help="在图片旁保存原始 JSON 响应")
    args = parser.parse_args()

    if not args.api_key:
        print(
            "错误：缺少 API key。请设置 JIEMA_GPT_IMAGE_API_KEY 或传入 --api-key。"
            "如果是第一次使用，请到 https://gpt.justnow.uk 注册并获取 API key。",
            file=sys.stderr,
        )
        return 2

    out_dir = pathlib.Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    filename = args.filename
    if not filename:
        filename = f"{slugify(args.prompt[:50])}-{time.strftime('%Y%m%d-%H%M%S')}.png"
    if not pathlib.Path(filename).suffix:
        filename += ".png"

    base_url = args.base_url.rstrip("/")
    url = f"{base_url}/images/generations"
    payload = {
        "model": args.model,
        "prompt": args.prompt,
        "size": args.size,
        "n": args.n,
    }

    response = http_json(url, args.api_key, payload, args.timeout)

    if args.save_response:
        # May contain large b64_json data. Do not share if sensitive.
        (out_dir / "gpt-image-response.json").write_text(
            json.dumps(response, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    data = response.get("data")
    if not isinstance(data, list) or not data:
        raise RuntimeError(f"Unexpected response: {json.dumps(response, ensure_ascii=False)[:2000]}")

    saved: list[str] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            continue
        path = output_path(out_dir, filename, i, len(data))
        if "b64_json" in item:
            path.write_bytes(base64.b64decode(item["b64_json"]))
        elif "url" in item:
            download_url(item["url"], path, args.timeout)
        else:
            raise RuntimeError(f"No b64_json or url in data[{i}]: {item}")
        saved.append(str(path))

    print(json.dumps({"ok": True, "files": saved}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
