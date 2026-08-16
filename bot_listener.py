"""Handle Telegram approve/reject callbacks for content drafts."""

import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CallbackQueryHandler, ContextTypes

load_dotenv()

REQUIRED_ENV = ("TELEGRAM_BOT_TOKEN",)
REQUEST_TIMEOUT = 120
APPROVED_DIR = Path("approved")


def require_env() -> dict[str, str]:
    missing = [key for key in REQUIRED_ENV if not os.getenv(key)]
    if missing:
        raise EnvironmentError(f"Missing required .env keys: {', '.join(missing)}")
    return {key: os.environ[key] for key in REQUIRED_ENV}


def save_approved_locally(caption: str, image_bytes: bytes | None = None) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    folder = APPROVED_DIR / stamp
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "caption.txt").write_text(caption or "", encoding="utf-8")
    if image_bytes:
        (folder / "image.png").write_bytes(image_bytes)
    return folder


async def download_message_image(message, context: ContextTypes.DEFAULT_TYPE) -> bytes | None:
    if not message or not message.photo:
        return None
    photo = message.photo[-1]
    telegram_file = await context.bot.get_file(photo.file_id)
    return bytes(await telegram_file.download_as_bytearray())


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not query or not query.data:
        return

    await query.answer()
    if query.data == "approve":
        await handle_approve(query, context)
    elif query.data == "reject":
        await handle_reject(query, context)


async def handle_approve(query, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = query.message
    caption = (message.caption or message.text) if message else ""
    image_bytes = await download_message_image(message, context)
    webhook_url = os.getenv("SOCIAL_POST_WEBHOOK_URL")

    if webhook_url:
        payload = {"caption": caption, "chat_id": str(query.message.chat_id)}
        files = None
        if image_bytes:
            files = {"image": ("approved.png", image_bytes, "image/png")}
        try:
            response = requests.post(
                webhook_url,
                data=payload,
                files=files,
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            await context.bot.send_message(
                chat_id=query.message.chat_id,
                text=f"Posting failed: {exc}",
            )
            return
        await context.bot.send_message(
            chat_id=query.message.chat_id,
            text="Approved and posted successfully.",
        )
        return

    folder = save_approved_locally(caption, image_bytes)
    await query.message.edit_reply_markup(reply_markup=None)
    await context.bot.send_message(
        chat_id=query.message.chat_id,
        text=(
            f"Approved and saved locally:\n{folder}\n\n"
            "Set SOCIAL_POST_WEBHOOK_URL in .env to auto-post elsewhere."
        ),
    )


async def handle_reject(query, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = query.message
    if not message:
        return

    try:
        await message.delete()
    except Exception:
        await message.edit_reply_markup(reply_markup=None)
        await context.bot.send_message(
            chat_id=message.chat_id,
            text="Draft rejected.",
        )


def run() -> None:
    env = require_env()
    app = Application.builder().token(env["TELEGRAM_BOT_TOKEN"]).build()
    app.add_handler(CallbackQueryHandler(handle_callback))
    print("Bot listener running. Press Ctrl+C to stop.")
    app.run_polling()


def _self_check() -> None:
    token = os.environ.pop("TELEGRAM_BOT_TOKEN", None)
    try:
        require_env()
        raise AssertionError("require_env should fail when TELEGRAM_BOT_TOKEN is missing")
    except EnvironmentError:
        pass
    finally:
        if token is not None:
            os.environ["TELEGRAM_BOT_TOKEN"] = token

    with tempfile.TemporaryDirectory() as tmp:
        global APPROVED_DIR
        APPROVED_DIR = Path(tmp) / "approved"
        folder = save_approved_locally("hello", b"png-bytes")
        assert (folder / "caption.txt").read_text(encoding="utf-8") == "hello"
        assert (folder / "image.png").read_bytes() == b"png-bytes"


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        _self_check()
        print("bot_listener self-check passed")
    else:
        run()
