"""Generate social drafts from trending news and send them to Telegram for approval."""

import base64
import json
import os
import sys
from urllib.parse import quote

import requests
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from pydantic import BaseModel
from tavily import TavilyClient

load_dotenv()

REQUIRED_ENV = (
    "TAVILY_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
)
OLLAMA_DEFAULT_MODEL = "llama3.1:latest"
OLLAMA_DEFAULT_BASE = "http://localhost:11434"
REQUEST_TIMEOUT = 120
IMAGE_TIMEOUT = 300
SD_DEFAULT_STEPS = 28
SD_DEFAULT_CFG = 7.5
SD_DEFAULT_SAMPLER = "DPM++ 2M Karras"
SD_STYLE_SUFFIX = (
    "vibrant colors, rich contrast, cinematic lighting, sharp focus, "
    "highly detailed, professional editorial photo, eye-catching"
)
SD_NEGATIVE_PROMPT = (
    "dull, desaturated, washed out, flat lighting, muddy colors, gray, boring, "
    "blurry, low quality, bad composition, overexposed, underexposed, watermark"
)


class SocialPost(BaseModel):
    hook: str
    caption: str
    hashtags: str
    image_prompt: str


def require_env() -> dict[str, str]:
    missing = [key for key in REQUIRED_ENV if not os.getenv(key)]
    if missing:
        raise EnvironmentError(f"Missing required .env keys: {', '.join(missing)}")
    return {key: os.environ[key] for key in REQUIRED_ENV}


def ollama_settings() -> tuple[str, str, str | None]:
    model = os.getenv("OLLAMA_MODEL", OLLAMA_DEFAULT_MODEL)
    base_url = os.getenv("OLLAMA_BASE_URL", OLLAMA_DEFAULT_BASE).rstrip("/")
    image_model = os.getenv("OLLAMA_IMAGE_MODEL") or None
    return model, base_url, image_model


def fetch_top_news(tavily_key: str) -> str:
    client = TavilyClient(api_key=tavily_key)
    response = client.search(query="trending news today", max_results=5)
    lines = []
    for item in response.get("results", []):
        title = item.get("title", "").strip()
        snippet = item.get("content", "").strip()
        if title:
            lines.append(f"- {title}: {snippet}")
    if not lines:
        raise RuntimeError("Tavily returned no news results")
    return "\n".join(lines)


def generate_post(news_context: str, model: str, base_url: str) -> SocialPost:
    llm = ChatOllama(model=model, base_url=base_url)
    chain = llm.with_structured_output(SocialPost)
    prompt = (
        "Create an engaging social media post from these trending stories.\n\n"
        f"{news_context}\n\n"
        "Return hook, caption, hashtags, and a vivid cinematic image_prompt "
        "with strong colors, dramatic lighting, and a clear focal subject."
    )
    return chain.invoke(prompt)


def image_provider() -> str:
    return os.getenv("IMAGE_PROVIDER", "pollinations").lower()


def generate_image_pollinations(prompt: str) -> bytes:
    # ponytail: third-party free tier; swap to sdwebui/ollama for self-hosted
    url = (
        "https://image.pollinations.ai/prompt/"
        f"{quote(prompt)}?width=1024&height=1024&nologo=true"
    )
    response = requests.get(url, timeout=IMAGE_TIMEOUT)
    response.raise_for_status()
    return response.content


def enhance_image_prompt(prompt: str) -> str:
    prompt = prompt.strip().rstrip(".")
    if SD_STYLE_SUFFIX.split(",")[0] not in prompt.lower():
        prompt = f"{prompt}, {SD_STYLE_SUFFIX}"
    return prompt


def sdwebui_settings() -> dict:
    return {
        "steps": int(os.getenv("SD_STEPS", SD_DEFAULT_STEPS)),
        "cfg_scale": float(os.getenv("SD_CFG_SCALE", SD_DEFAULT_CFG)),
        "sampler_name": os.getenv("SD_SAMPLER", SD_DEFAULT_SAMPLER),
        "negative_prompt": os.getenv("SD_NEGATIVE_PROMPT", SD_NEGATIVE_PROMPT),
    }


def generate_image_sdwebui(prompt: str, base_url: str) -> bytes:
    settings = sdwebui_settings()
    response = requests.post(
        f"{base_url}/sdapi/v1/txt2img",
        json={
            "prompt": enhance_image_prompt(prompt),
            "negative_prompt": settings["negative_prompt"],
            "width": 1024,
            "height": 1024,
            "steps": settings["steps"],
            "cfg_scale": settings["cfg_scale"],
            "sampler_name": settings["sampler_name"],
        },
        timeout=IMAGE_TIMEOUT,
    )
    response.raise_for_status()
    encoded = response.json()["images"][0]
    return base64.b64decode(encoded)


def generate_image_ollama(prompt: str, model: str, base_url: str) -> bytes | None:
    response = requests.post(
        f"{base_url}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=IMAGE_TIMEOUT,
    )
    response.raise_for_status()
    data = response.json()

    if raw := data.get("image"):
        return base64.b64decode(raw)
    for item in data.get("images") or []:
        return base64.b64decode(item)
    return None


def generate_image(prompt: str, base_url: str, ollama_image_model: str | None) -> bytes | None:
    provider = image_provider()
    if provider == "none":
        return None
    if provider == "pollinations":
        return generate_image_pollinations(prompt)
    if provider == "sdwebui":
        sd_url = os.getenv("SD_WEBUI_URL", "http://127.0.0.1:7860").rstrip("/")
        return generate_image_sdwebui(prompt, sd_url)
    if provider == "ollama":
        if not ollama_image_model:
            raise RuntimeError("IMAGE_PROVIDER=ollama requires OLLAMA_IMAGE_MODEL")
        return generate_image_ollama(prompt, ollama_image_model, base_url)
    raise RuntimeError(f"Unknown IMAGE_PROVIDER: {provider}")


def format_caption(post: SocialPost) -> str:
    return f"{post.hook}\n\n{post.caption}\n\n{post.hashtags}"


def send_draft_to_telegram(
    caption: str,
    bot_token: str,
    chat_id: str,
    image_bytes: bytes | None = None,
) -> None:
    keyboard = {
        "inline_keyboard": [
            [
                {"text": "✅ Approve", "callback_data": "approve"},
                {"text": "❌ Reject", "callback_data": "reject"},
            ]
        ]
    }
    reply_markup = json.dumps(keyboard)

    if image_bytes:
        response = requests.post(
            f"https://api.telegram.org/bot{bot_token}/sendPhoto",
            data={
                "chat_id": chat_id,
                "caption": caption,
                "reply_markup": reply_markup,
            },
            files={"photo": ("draft.png", image_bytes, "image/png")},
            timeout=REQUEST_TIMEOUT,
        )
    else:
        response = requests.post(
            f"https://api.telegram.org/bot{bot_token}/sendMessage",
            json={
                "chat_id": chat_id,
                "text": caption,
                "reply_markup": keyboard,
            },
            timeout=REQUEST_TIMEOUT,
        )
    response.raise_for_status()


def run() -> None:
    env = require_env()
    model, base_url, image_model = ollama_settings()

    news = fetch_top_news(env["TAVILY_API_KEY"])
    post = generate_post(news, model, base_url)
    caption = format_caption(post)

    image_bytes = None
    try:
        image_bytes = generate_image(post.image_prompt, base_url, image_model)
    except (requests.RequestException, RuntimeError, KeyError) as exc:
        print(f"Image generation failed ({exc}); sending text-only draft.")

    send_draft_to_telegram(
        caption,
        env["TELEGRAM_BOT_TOKEN"],
        env["TELEGRAM_CHAT_ID"],
        image_bytes=image_bytes,
    )
    mode = "photo + caption" if image_bytes else "text only"
    print(f"Draft sent to Telegram for approval ({mode}).")


def _self_check() -> None:
    post = SocialPost(
        hook="Breaking",
        caption="Sample body",
        hashtags="#news #today",
        image_prompt="A newspaper on a desk",
    )
    caption = format_caption(post)
    assert post.hook in caption and post.hashtags in caption
    model, base_url, image_model = ollama_settings()
    assert model == OLLAMA_DEFAULT_MODEL
    assert base_url == OLLAMA_DEFAULT_BASE
    assert image_model is None
    assert image_provider() == "pollinations"
    enhanced = enhance_image_prompt("sunset over city skyline")
    assert "vibrant colors" in enhanced
    settings = sdwebui_settings()
    assert settings["steps"] == SD_DEFAULT_STEPS
    assert settings["cfg_scale"] == SD_DEFAULT_CFG


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        _self_check()
        print("content_agent self-check passed")
    else:
        run()
