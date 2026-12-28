"""Discord bot client, message routing, and slash commands for UnCaps."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import discord
from discord import app_commands
from discord.ext import commands

from .config import ProviderConfig, Settings
from .formatting import sanitize_username, split_message, strip_bot_mention
from .memory import ConversationMemory
from .providers import AIClient, AllProvidersFailedError
from .rate_limit import SlidingWindowRateLimiter

logger = logging.getLogger("uncaps.bot")

_NO_MENTIONS = discord.AllowedMentions.none()
_MAX_QUOTED_CHARS = 600


def _format_uptime(seconds: float) -> str:
    total = max(0, int(seconds))
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    parts: list[str] = []
    if days:
        parts.append(f"{days}d")
    if hours or parts:
        parts.append(f"{hours}h")
    if minutes or parts:
        parts.append(f"{minutes}m")
    parts.append(f"{secs}s")
    return " ".join(parts)


class UnCapsBot(commands.Bot):
    """Production-ready Discord AI chatbot powered by an OpenAI-compatible fallback chain."""

    def __init__(
        self,
        settings: Settings,
        providers: list[ProviderConfig],
        *,
        ai_client: AIClient | None = None,
    ) -> None:
        intents = discord.Intents(
            guilds=True,
            messages=True,
            message_content=True,
            dm_messages=True,
        )
        super().__init__(
            command_prefix=commands.when_mentioned,
            intents=intents,
            help_command=None,
            allowed_mentions=_NO_MENTIONS,
        )
        self.settings = settings
        self._providers = providers
        self.ai_client = ai_client
        self.memory = ConversationMemory(
            max_messages=settings.memory_max_messages,
            max_chars=settings.memory_max_chars,
            ttl_seconds=settings.memory_ttl_seconds,
            max_conversations=settings.memory_max_conversations,
        )
        self.rate_limiter = SlidingWindowRateLimiter(
            max_requests=settings.user_rate_limit_max_requests,
            window_seconds=settings.user_rate_limit_window_seconds,
        )
        self._concurrency = asyncio.Semaphore(settings.max_concurrent_requests)
        self._started_at = time.monotonic()
        self._register_commands()

    async def setup_hook(self) -> None:
        if self.ai_client is None:
            self.ai_client = AIClient(
                self._providers,
                temperature=self.settings.ai_temperature,
                max_tokens=self.settings.ai_max_tokens,
                timeout_seconds=self.settings.ai_timeout_seconds,
                max_retries=self.settings.ai_max_retries,
                cooldown_seconds=self.settings.provider_cooldown_seconds,
            )

        provider_summary = ", ".join(f"{p.name}:{p.model}" for p in self.ai_client.providers)
        logger.info("Initialized AI provider chain: %s", provider_summary)

        self.tree.on_error = self._on_app_command_error

        try:
            if self.settings.discord_guild_id is not None:
                guild_obj = discord.Object(id=self.settings.discord_guild_id)
                self.tree.copy_global_to(guild=guild_obj)
                synced = await self.tree.sync(guild=guild_obj)
                logger.info(
                    "Synced %d slash command(s) to guild %s",
                    len(synced),
                    self.settings.discord_guild_id,
                )
            else:
                synced = await self.tree.sync()
                logger.info("Synced %d global slash command(s)", len(synced))
        except discord.HTTPException:
            logger.exception("Failed to sync slash commands")

    async def close(self) -> None:
        if self.ai_client is not None:
            await self.ai_client.close()
        await super().close()

    async def on_ready(self) -> None:
        assert self.user is not None
        logger.info(
            "UnCaps is online as %s (id=%s) across %d guild(s)",
            self.user,
            self.user.id,
            len(self.guilds),
        )
        await self.change_presence(
            activity=discord.Activity(
                type=discord.ActivityType.listening,
                name="@UnCaps or /ask",
            )
        )

    def _is_location_allowed(self, guild_id: int | None, channel_id: int) -> bool:
        if guild_id is None:
            return self.settings.allow_dms
        if self.settings.allowed_guild_ids and guild_id not in self.settings.allowed_guild_ids:
            return False
        return not (
            self.settings.allowed_channel_ids
            and channel_id not in self.settings.allowed_channel_ids
        )

    def _should_respond_to_message(self, message: discord.Message) -> bool:
        if self.user is None:
            return False
        if message.author.bot or message.webhook_id is not None:
            return False
        if message.type not in (discord.MessageType.default, discord.MessageType.reply):
            return False

        guild_id = message.guild.id if message.guild is not None else None
        if not self._is_location_allowed(guild_id, message.channel.id):
            return False

        # Always respond to DMs when DMs are allowed.
        if guild_id is None:
            return True

        # Respond when directly mentioned.
        if self.user in message.mentions:
            return True

        # Respond when directly replying to one of our own messages.
        if message.reference and isinstance(message.reference.resolved, discord.Message):
            return message.reference.resolved.author.id == self.user.id

        return False

    def _build_user_prompt(
        self,
        *,
        author_name: str,
        prompt: str,
        is_guild: bool,
        quoted_context: str | None = None,
    ) -> str:
        text = prompt.strip()
        if quoted_context:
            quoted = quoted_context.strip()[:_MAX_QUOTED_CHARS]
            text = f"(Replying to: {quoted})\n{text}"
        if is_guild:
            return f"[{sanitize_username(author_name)}]: {text}"
        return text

    async def _generate_reply(
        self,
        *,
        conversation_id: int,
        user_id: int,
        author_name: str,
        prompt: str,
        is_guild: bool,
        quoted_context: str | None = None,
    ) -> tuple[str | None, str | None]:
        """Run rate limit, concurrency guard, AI call, and memory update.

        Returns (reply_text, error_message).
        """
        if not prompt.strip():
            return None, "Send me a question or message after mentioning me, or try `/ask`."

        if len(prompt) > self.settings.max_input_chars:
            return None, (
                f"That message is too long ({len(prompt)} chars). "
                f"Please keep it under {self.settings.max_input_chars} characters."
            )

        allowed, retry_after = self.rate_limiter.check(user_id)
        if not allowed:
            return None, (
                f"Easy there — you're sending messages too fast. "
                f"Try again in **{int(retry_after) + 1}s**."
            )

        if self.ai_client is None:
            return None, "AI client is not initialized yet. Please try again in a moment."

        user_entry = self._build_user_prompt(
            author_name=author_name,
            prompt=prompt,
            is_guild=is_guild,
            quoted_context=quoted_context,
        )
        history = self.memory.get_history(conversation_id)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.settings.system_prompt},
            *history,
            {"role": "user", "content": user_entry},
        ]

        try:
            async with self._concurrency:
                result = await self.ai_client.generate(messages)
        except AllProvidersFailedError as exc:
            logger.error("All AI providers failed for conversation %s: %s", conversation_id, exc)
            if exc.retry_after is not None and exc.retry_after > 0:
                return None, (
                    f"I'm temporarily out of AI capacity right now. "
                    f"Please try again in about **{int(exc.retry_after) + 1}s**."
                )
            return None, "I couldn't reach any AI provider right now. Please try again shortly."

        self.memory.add_exchange(conversation_id, user_entry, result.content)
        return result.content, None

    async def on_message(self, message: discord.Message) -> None:
        if not self._should_respond_to_message(message):
            return
        assert self.user is not None

        cleaned = strip_bot_mention(message.content, self.user.id)
        quoted_context: str | None = None
        if (
            message.reference
            and isinstance(message.reference.resolved, discord.Message)
            and message.reference.resolved.author.id != self.user.id
            and message.reference.resolved.content
        ):
            ref_msg = message.reference.resolved
            ref_author = sanitize_username(ref_msg.author.display_name)
            quoted_context = f"{ref_author}: {ref_msg.content}"

        if not cleaned:
            await message.reply(
                "Hey! Ask me anything after mentioning me, or use `/ask`.",
                mention_author=False,
                allowed_mentions=_NO_MENTIONS,
            )
            return

        async with message.channel.typing():
            reply, error = await self._generate_reply(
                conversation_id=message.channel.id,
                user_id=message.author.id,
                author_name=message.author.display_name,
                prompt=cleaned,
                is_guild=message.guild is not None,
                quoted_context=quoted_context,
            )

        output = error if error is not None else (reply or "(empty response)")
        chunks = split_message(output)
        for idx, chunk in enumerate(chunks):
            try:
                if idx == 0:
                    await message.reply(
                        chunk,
                        mention_author=False,
                        allowed_mentions=_NO_MENTIONS,
                    )
                else:
                    await message.channel.send(chunk, allowed_mentions=_NO_MENTIONS)
            except discord.HTTPException:
                logger.warning("Failed to send message chunk to channel %s", message.channel.id)
                break

    async def on_error(self, event_method: str, /, *args: Any, **kwargs: Any) -> None:
        logger.exception("Unhandled error in Discord event '%s'", event_method)

    async def _on_app_command_error(
        self,
        interaction: discord.Interaction,
        error: app_commands.AppCommandError,
    ) -> None:
        logger.exception("Slash command error in '/%s'", interaction.command, exc_info=error)
        msg = "Something went wrong while handling that command."
        try:
            if interaction.response.is_done():
                await interaction.followup.send(msg, ephemeral=True, allowed_mentions=_NO_MENTIONS)
            else:
                await interaction.response.send_message(
                    msg, ephemeral=True, allowed_mentions=_NO_MENTIONS
                )
        except discord.HTTPException:
            pass

    def _register_commands(self) -> None:
        @self.tree.command(name="ask", description="Ask UnCaps a question.")
        @app_commands.describe(
            prompt="Your message or question for UnCaps",
            private="Reply only visible to you",
        )
        async def ask_cmd(
            interaction: discord.Interaction,
            prompt: str,
            private: bool = False,
        ) -> None:
            guild_id = interaction.guild_id
            channel_id = interaction.channel_id or interaction.user.id
            if not self._is_location_allowed(guild_id, channel_id):
                await interaction.response.send_message(
                    "UnCaps isn't enabled in this channel.",
                    ephemeral=True,
                    allowed_mentions=_NO_MENTIONS,
                )
                return

            await interaction.response.defer(ephemeral=private, thinking=True)

            reply, error = await self._generate_reply(
                conversation_id=channel_id,
                user_id=interaction.user.id,
                author_name=interaction.user.display_name,
                prompt=prompt,
                is_guild=guild_id is not None,
            )
            output = error if error is not None else (reply or "(empty response)")
            chunks = split_message(output)

            await interaction.followup.send(
                chunks[0],
                ephemeral=private,
                allowed_mentions=_NO_MENTIONS,
            )
            for chunk in chunks[1:]:
                await interaction.followup.send(
                    chunk,
                    ephemeral=private,
                    allowed_mentions=_NO_MENTIONS,
                )

        @self.tree.command(
            name="reset",
            description="Clear UnCaps's conversation memory for this channel or DM.",
        )
        async def reset_cmd(interaction: discord.Interaction) -> None:
            channel_id = interaction.channel_id or interaction.user.id
            existed = self.memory.reset(channel_id)
            text = (
                "Conversation memory cleared. Fresh start!"
                if existed
                else "There's no saved conversation memory here yet."
            )
            await interaction.response.send_message(
                text, ephemeral=True, allowed_mentions=_NO_MENTIONS
            )

        @self.tree.command(
            name="status",
            description="Check UnCaps uptime, memory usage, and AI provider health.",
        )
        async def status_cmd(interaction: discord.Interaction) -> None:
            uptime = _format_uptime(time.monotonic() - self._started_at)
            lines = [
                f"**Uptime:** `{uptime}`",
                f"**Gateway latency:** `{round(self.latency * 1000)} ms`",
                f"**Active conversations:** `{self.memory.active_conversations}`",
            ]
            if self.ai_client is not None:
                lines.append("**AI providers (priority order):**")
                for name, model, state in self.ai_client.health_snapshot():
                    lines.append(f"- `{name}` (`{model}`) — {state}")
            await interaction.response.send_message(
                "\n".join(lines),
                ephemeral=True,
                allowed_mentions=_NO_MENTIONS,
            )

        @self.tree.command(name="ping", description="Check UnCaps Discord latency.")
        async def ping_cmd(interaction: discord.Interaction) -> None:
            await interaction.response.send_message(
                f"Pong! Gateway latency: **{round(self.latency * 1000)} ms**",
                ephemeral=True,
                allowed_mentions=_NO_MENTIONS,
            )
