"""CLI entry point for running UnCaps (`python -m uncaps`)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import sys

import discord

from .bot import UnCapsBot
from .config import ConfigError, Settings
from .logging_config import configure_logging

logger = logging.getLogger("uncaps.main")


async def _run() -> int:
    settings = Settings()
    configure_logging(
        level=settings.log_level,
        log_format=settings.log_format,
        secrets=settings.secret_values(),
    )

    try:
        providers = settings.validate_runtime()
    except ConfigError as exc:
        logger.error("%s", exc)
        return 2

    bot = UnCapsBot(settings, providers)
    loop = asyncio.get_running_loop()
    shutdown_tasks: set[asyncio.Task[None]] = set()

    def _request_shutdown(sig_name: str) -> None:
        logger.info("Received %s; shutting down gracefully...", sig_name)
        if not bot.is_closed():
            task = asyncio.create_task(bot.close())
            shutdown_tasks.add(task)
            task.add_done_callback(shutdown_tasks.discard)

    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, _request_shutdown, sig.name)

    try:
        await bot.start(settings.discord_token.get_secret_value())
    except discord.LoginFailure:
        logger.error("Invalid DISCORD_TOKEN. Double-check your token in .env.")
        return 2
    except discord.PrivilegedIntentsRequired:
        logger.error(
            "One or more privileged intents are not enabled! Go to the Discord Developer Portal -> "
            "Your App -> Bot -> Privileged Gateway Intents -> enable Message Content, "
            "Server Members, and Presence intents (or set ENABLE_MEMBER_PRESENCE_INTENTS=false in .env)."
        )
        return 2
    finally:
        if not bot.is_closed():
            await bot.close()

    return 0


def main() -> None:
    try:
        exit_code = asyncio.run(_run())
    except KeyboardInterrupt:
        exit_code = 0
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
