"""Agent API schemas with provider config validation."""

from collections.abc import Sequence
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from loguru import logger
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    ValidationError,
    ValidationInfo,
    computed_field,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from turncall.api.v1.schemas import outbound_url
from turncall.api.v1.schemas.knowledge import LinkKnowledgeBaseRequest
from turncall.api.v1.schemas.procedures import (
    PROCEDURES_DESCRIPTION,
    ProcedureSchema,
    procedures_refusal_at_api,
)
from turncall.domain.cancellable_tools import cancellable_refusal
from turncall.domain.config_secrets import sanitize_config as _sanitize_config
from turncall.domain.enums import ToolExecutionMode
from turncall.domain.ipa import normalize_pronunciations
from turncall.domain.models import (
    BUILTIN_TOOL_NAMES,
    DEFAULT_MAX_LOADED_SKILLS,
    MAX_LOADED_SKILLS_RANGE,
    SKILL_NAME_MAX,
    SKILL_NAME_PATTERN,
    WAIT_REASSURANCE_INTERVAL_RANGE,
    RetentionConfig,
    resolve_delegation,
)
from turncall.domain.providers import (
    AVATAR_PROVIDERS,
    LLM_PROVIDERS,
    S2S_PROVIDERS,
    STT_PROVIDERS,
    TTS_PROVIDERS,
)
from turncall.orchestrator import (
    deepgram_llm_config,
    eleven_realtime,
    grok_voice,
    wait_reassurance,
    xai_config,
)
from turncall.orchestrator.deepgram_flux import (
    MIXED_FLUX_GROUP,
    flux_turns_refusal,
    mixes_flux,
)
from turncall.services.skills import LOAD_SKILL


def _refuse_nested_failover(entries: list[Any]) -> None:
    if any(entry.failover for entry in entries):
        msg = "a failover entry cannot nest its own failover list"
        raise ValueError(msg)


class STTConfigSchema(BaseModel):
    provider: str = "deepgram"
    # Empty = the chosen provider's own default. Not `nova-3-general`: that is
    # Deepgram's model, and stamping it into every agent's config_blob sent it
    # to OpenAI, ElevenLabs and Cartesia too, each of which 400s on it.
    model: str = ""
    language: str | None = "en"
    keyterms: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)
    # Backup STTs for a voice call (#223), each a whole STT config of its own.
    failover: list["STTConfigSchema"] = Field(default_factory=list, max_length=5)
    flux_turns: Literal["flux", "smart_turn"] = Field(
        default="flux",
        description="Deepgram Flux (flux-*) only: who ends the caller's turn. "
        "`flux` (the default) leaves it to Flux; `smart_turn` has Smart Turn "
        "decide while Flux transcribes, and needs smart_turn_detection: true "
        "and no eager_eot_threshold.",
    )

    @model_validator(mode="after")
    def validate_failover_flat(self) -> "STTConfigSchema":
        _refuse_nested_failover(self.failover)
        return self

    @model_validator(mode="after")
    def validate_provider(self) -> "STTConfigSchema":
        supported = set(STT_PROVIDERS)
        if self.provider not in supported:
            msg = f"Unsupported STT provider: {self.provider}. Supported: {supported}"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def normalize_keyterms(self) -> "STTConfigSchema":
        """Drop blanks and duplicates, keeping the order given.

        A blank keyterm is a repeated query parameter with no content on the
        providers that send them as such. Deduplicating matters because
        Cartesia caps a connection at 100 terms and spends the budget in the
        order it receives them.
        """
        seen: set[str] = set()
        cleaned: list[str] = []
        for term in self.keyterms:
            stripped = term.strip()
            if stripped and stripped not in seen:
                seen.add(stripped)
                cleaned.append(stripped)
        self.keyterms = cleaned
        return self


class LLMConfigSchema(BaseModel):
    provider: str = "openai"
    # Empty = the provider's house model. Not `gpt-4o-mini`: that is OpenAI's,
    # and as the default of a provider-agnostic field it reached Anthropic,
    # Bedrock, Ollama and OpenRouter too. Providers with no house model are
    # rejected below rather than guessed at.
    model: str = ""
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=128000)
    base_url: str | None = Field(default=None, max_length=2048)
    api_key: str | None = Field(default=None, max_length=512)
    fallback_models: list[str] = Field(default_factory=list)
    # Reasoning effort — reasoning models only (o-series/gpt-5, Grok), OpenAI-family
    # and xai.
    reasoning_effort: str | None = Field(
        default=None, pattern="^(minimal|low|medium|high)$"
    )
    # Voice: warm the LLM client as the caller's first turn starts. One paid
    # one-token request per call; OpenAI-compatible providers only.
    warm_up: bool = False
    extra: dict[str, Any] = Field(default_factory=dict)
    # Backup LLMs for a voice call (#222), each a whole LLM config of its own.
    failover: list["LLMConfigSchema"] = Field(default_factory=list, max_length=5)

    @model_validator(mode="after")
    def validate_failover_flat(self) -> "LLMConfigSchema":
        _refuse_nested_failover(self.failover)
        return self

    @model_validator(mode="after")
    def validate_provider(self) -> "LLMConfigSchema":
        supported = set(LLM_PROVIDERS)
        if self.provider not in supported:
            msg = f"Unsupported LLM provider: {self.provider}. Supported: {supported}"
            raise ValueError(msg)
        if self.provider == "bedrock" and self.base_url:
            # Rejected rather than ignored: Bedrock is reached through boto3,
            # not a URL, so a base_url here would silently do nothing.
            msg = (
                "base_url is not supported for the bedrock provider "
                "(see adr/0016). Set config.aws.region instead."
            )
            raise ValueError(msg)
        if self.provider == "google" and self.base_url:
            # Same reason: the route calls Google's own endpoint, and one
            # elsewhere would be sent the project's key for it.
            msg = "base_url is not supported for the google provider"
            raise ValueError(msg)
        if self.provider == "xai" and (problem := xai_config.llm_refusal(self)):
            # The build applies the same rule to a call-init inline agent.
            raise ValueError(problem)
        if self.provider == "deepgram" and (
            problem := deepgram_llm_config.llm_refusal(self)
        ):
            raise ValueError(problem)
        return self

    @model_validator(mode="after")
    def validate_byom_fields(self) -> "LLMConfigSchema":
        if self.provider == "custom_openai" and not self.base_url:
            msg = "base_url is required for custom_openai provider"
            raise ValueError(msg)
        if self.base_url and not self.base_url.startswith(("http://", "https://")):
            msg = "base_url must start with http:// or https://"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_model_present_where_required(self) -> "LLMConfigSchema":
        """Reject an unnamed model where there is nothing sensible to default.

        A Bedrock id's availability is region-specific (adr/0016), an Ollama
        model is whatever is pulled onto that host, a BYOM endpoint decides
        for itself, and OpenRouter exists to route between vendors. Caught at
        create time rather than at the first call, where it would be a dead
        conversation instead of a 422.
        """
        from turncall.services.llm_models import model_is_required

        if model_is_required(self.provider) and not self.model:
            msg = f"model is required for provider '{self.provider}'"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_fallback_models(self) -> "LLMConfigSchema":
        if self.fallback_models and self.provider != "openrouter":
            msg = "fallback_models requires provider 'openrouter'"
            raise ValueError(msg)
        return self


class TTSConfigSchema(BaseModel):
    provider: str = "deepgram"
    model: str = "aura-2-helena-en"
    voice: str = "aura-2-helena-en"
    speed: float = Field(default=1.0, ge=0.25, le=4.0)
    # Word -> IPA. The outbound mirror of `stt.keyterms`: one per-agent
    # vocabulary hint, four provider dialects, cleaned up at this same
    # boundary. One IPA spelling works everywhere because each provider's
    # markup is generated from it in the pipeline factory.
    pronunciations: dict[str, str] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)
    # Backup TTSs for a voice call (#223), each a whole TTS config of its own.
    failover: list["TTSConfigSchema"] = Field(default_factory=list, max_length=5)

    @model_validator(mode="after")
    def validate_failover_flat(self) -> "TTSConfigSchema":
        _refuse_nested_failover(self.failover)
        return self

    @model_validator(mode="after")
    def clean_pronunciations(self) -> "TTSConfigSchema":
        """Drop blanks, canonicalize the notation, reject what is not IPA.

        Pipecat never rejects — it would tokenize `met-FOR-min` happily, insert
        it into the markup and change nothing audible. See domain/ipa.py.
        """
        self.pronunciations = normalize_pronunciations(self.pronunciations)
        return self

    @model_validator(mode="after")
    def validate_provider(self) -> "TTSConfigSchema":
        supported = set(TTS_PROVIDERS)
        if self.provider not in supported:
            msg = f"Unsupported TTS provider: {self.provider}. Supported: {supported}"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_xai_speed(self) -> "TTSConfigSchema":
        # The build applies the same rule to a call-init inline agent.
        if self.provider == "xai" and (problem := xai_config.tts_refusal(self)):
            raise ValueError(problem)
        return self

    @model_validator(mode="after")
    def validate_voice(self) -> "TTSConfigSchema":
        openai_voices = {"alloy", "echo", "fable", "onyx", "nova", "shimmer"}
        if self.provider == "openai" and self.voice not in openai_voices:
            msg = f"Invalid OpenAI voice: {self.voice}. Options: {openai_voices}"
            raise ValueError(msg)
        return self


class ToolDefinitionSchema(BaseModel):
    name: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-z_][a-z0-9_]*$")
    description: str = Field(..., min_length=1, max_length=1024)
    parameters_schema: dict[str, Any] = Field(default_factory=dict)
    execution_mode: str = Field(default="sync", pattern=r"^(sync|async)$")
    # The model may cancel the call while it runs, through `cancel_<name>`
    # (#504). Async only; voice only, ignored on text.
    cancellable: bool = False
    webhook_url: str | None = None
    # When set, tool webhook POSTs are HMAC-signed (X-TurnCall-Signature,
    # same v1= scheme as event webhooks) so the receiver can verify origin.
    webhook_secret: str | None = Field(default=None, min_length=16, max_length=256)
    timeout_seconds: int = Field(default=10, ge=1, le=300)
    max_retries: int = Field(default=1, ge=0, le=5)

    @field_validator("webhook_url")
    @classmethod
    def https_webhook_url(cls, value: str | None, info: ValidationInfo) -> str | None:
        return outbound_url(value, info, "webhook_url")

    @model_validator(mode="after")
    def validate_webhook_required_for_non_builtin(self) -> "ToolDefinitionSchema":
        if self.name not in BUILTIN_TOOL_NAMES and not self.webhook_url:
            msg = f"Non-built-in tool '{self.name}' requires a webhook_url"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def cancellable_only_when_async(self) -> "ToolDefinitionSchema":
        problem = cancellable_refusal(
            cancellable=self.cancellable,
            execution_mode=ToolExecutionMode(self.execution_mode),
        )
        if problem is not None:
            raise ValueError(problem)
        return self


class SkillRefSchema(BaseModel):
    """A skill the agent may load mid-call (#424), by name. The call runs the
    skill's live published version, resolved when the call starts — or, with
    `version_id` (#426), exactly that version."""

    model_config = ConfigDict(extra="forbid")

    skill: str = Field(
        ...,
        min_length=1,
        max_length=SKILL_NAME_MAX,
        pattern=SKILL_NAME_PATTERN,
        description="The name of one of the project's skills",
    )
    version_id: UUID | None = Field(
        default=None,
        description=(
            "Pin one version of the skill, by its id: the agent runs that "
            "version, published or archived, whatever is published later. "
            "Omitted or null, the agent follows the live published version"
        ),
    )

    @model_serializer(mode="wrap")
    def _as_stored(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # config_blob is JSONB and model_dump() is python-mode, so the id is a
        # string; an unpinned entry is stored as it always was, `{"skill"}`.
        data: dict[str, Any] = handler(self)
        if self.version_id is None:
            data.pop("version_id", None)
        else:
            data["version_id"] = str(self.version_id)
        return data


class GuardrailsSchema(BaseModel):
    max_tool_calls_per_turn: int = Field(default=5, ge=1, le=20)
    prohibited_topics: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class SuccessEvaluationSchema(BaseModel):
    """Defines how to evaluate call success."""

    enabled: bool = False
    rubric: str = Field(
        default="",
        max_length=4000,
        description="Criteria for the LLM to judge success",
    )
    scale: str = Field(
        default="pass_fail",
        pattern=r"^(pass_fail|likert|numeric)$",
        description="pass_fail | likert (1-5) | numeric (0-100)",
    )


class AnalysisSchema(BaseModel):
    """Post-call analysis configuration. Results ship inline in `call.ended`."""

    enabled: bool = True
    summary_enabled: bool = True
    summary_prompt: str | None = Field(
        default=None,
        max_length=4000,
        description="Custom prompt for summary generation",
    )
    success_evaluation: SuccessEvaluationSchema = Field(
        default_factory=SuccessEvaluationSchema
    )
    sentiment_enabled: bool = False
    structured_extraction_schema: dict[str, Any] | None = Field(
        default=None,
        description="JSON Schema for structured data extraction from transcript",
    )
    scoring_rubric: dict[str, Any] | None = Field(
        default=None,
        description="Custom scoring rubric with named criteria",
    )
    # Strings, not UUID type: config is stored via model_dump() into JSONB,
    # which can't serialize UUID objects. Validated below.
    takeaway_ids: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="Takeaways (reusable structured outputs) to extract after "
        "each call; results keyed by takeaway name in analysis.takeaways",
    )

    @model_validator(mode="after")
    def validate_takeaway_ids(self) -> "AnalysisSchema":
        for t in self.takeaway_ids:
            try:
                UUID(t)
            except ValueError as exc:
                msg = f"takeaway_ids entries must be UUIDs, got {t!r}"
                raise ValueError(msg) from exc
        return self

    model: str | None = Field(
        default=None,
        max_length=100,
        description="LLM model override for analysis (default: agent's LLM model)",
    )
    extra: dict[str, Any] = Field(default_factory=dict)


class ServerUrlConfigSchema(BaseModel):
    """Server URL for server events."""

    url: str | None = Field(default=None, max_length=2048)
    secret: str | None = Field(default=None, max_length=128)
    timeout_seconds: float = Field(default=5.0, ge=1.0, le=30.0)
    events: list[str] = Field(default_factory=lambda: ["*"])

    @field_validator("url")
    @classmethod
    def https_url(cls, value: str | None, info: ValidationInfo) -> str | None:
        return outbound_url(value, info, "server_url.url")


class VoicemailBackoffSchema(BaseModel):
    max_retries: int = Field(default=3, ge=0, le=10)
    start_at_seconds: float = Field(default=5.0, ge=1.0, le=30.0)
    frequency_seconds: float = Field(default=3.0, ge=1.0, le=15.0)


class VoicemailDetectionSchema(BaseModel):
    """Voicemail detection for outbound calls."""

    enabled: bool = False
    voicemail_message: str | None = Field(
        default=None, max_length=2000, description="TTS message to leave on voicemail"
    )
    backoff_plan: VoicemailBackoffSchema = Field(
        default_factory=VoicemailBackoffSchema,
        description="Retry plan: re-classify periodically until confident",
    )
    beep_max_await_seconds: float = Field(
        default=5.0,
        ge=1.0,
        le=30.0,
        description="Max time to wait for beep after voicemail detected",
    )
    voicemail_expected_duration_seconds: float = Field(
        default=15.0, ge=5.0, le=60.0, description="Expected voicemail greeting length"
    )
    custom_system_prompt: str | None = Field(
        default=None, max_length=4000, description="Custom classifier prompt"
    )


class DelegationConfigSchema(BaseModel):
    """gpt-live-1's delegate: the model it hands tool and reasoning work to —
    the agent's own `llm` (`client`, #244) or an OpenAI-hosted one
    (`responses`, #243)."""

    model_config = ConfigDict(extra="forbid")

    mode: str = Field(default="responses", pattern=r"^(client|responses)$")
    model: str | None = Field(default=None, min_length=1, max_length=256)
    reasoning_effort: str | None = Field(
        default=None, pattern=r"^(none|minimal|low|medium|high|xhigh|max)$"
    )
    service_tier: str | None = Field(
        default=None, pattern=r"^(auto|default|flex|priority)$"
    )
    instructions: str | None = Field(default=None, min_length=1, max_length=128000)
    timeout_seconds: float = Field(default=30.0, ge=1.0, le=300.0)

    @model_validator(mode="after")
    def validate_model_present(self) -> "DelegationConfigSchema":
        if self.mode == "responses" and not self.model:
            msg = (
                "s2s.delegation in responses mode needs a model: it names the "
                "OpenAI-hosted model gpt-live-1 delegates to"
            )
            raise ValueError(msg)
        hosted_only = [
            f
            for f in ("model", "reasoning_effort", "service_tier")
            if getattr(self, f) is not None
        ]
        if self.mode == "client" and hosted_only:
            msg = (
                f"s2s.delegation in client mode takes no {', '.join(hosted_only)}: "
                "the delegate is the agent's own llm, configured there"
            )
            raise ValueError(msg)
        return self


class S2SConfigSchema(BaseModel):
    """Speech-to-speech model configuration."""

    provider: str = "openai"
    model: str = "gpt-realtime-2.1"
    voice: str = "alloy"
    turn_detection: str = Field(
        default="server_vad", pattern=r"^(server_vad|pipecat_vad)$"
    )
    # OpenAI-Realtime-compatible gateway/endpoint (wss://). openai provider only.
    base_url: str | None = Field(default=None, max_length=2048)
    # None = provider default. temperature is google and elevenlabs only (OpenAI Realtime GA
    # has no temperature control); max_tokens maps to max_output_tokens on openai.
    # Grok Voice (xai) has neither, so either is a 422 there (#387).
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=128000)
    extra: dict[str, Any] = Field(default_factory=dict)
    delegation: DelegationConfigSchema | None = None

    @model_validator(mode="after")
    def validate_provider(self) -> "S2SConfigSchema":
        supported = set(S2S_PROVIDERS)
        if self.provider not in supported:
            msg = f"Unsupported S2S provider: {self.provider}. Supported: {supported}"
            raise ValueError(msg)
        if self.provider == "openai_live" and self.turn_detection == "pipecat_vad":
            msg = (
                "gpt-live-1 is full duplex and handles interruption itself, so "
                "client-side turn detection would fight it; remove "
                "s2s.turn_detection or leave it at 'server_vad'"
            )
            raise ValueError(msg)
        if self.delegation is not None and self.provider != "openai_live":
            msg = (
                f"s2s.delegation is not supported for provider '{self.provider}': "
                "only openai_live delegates — the other S2S providers call "
                "tools themselves"
            )
            raise ValueError(msg)
        if self.provider == "aws" and self.base_url:
            msg = (
                "base_url is not supported for the aws S2S provider "
                "(see adr/0016). Set config.aws.region instead."
            )
            raise ValueError(msg)
        # Ahead of the generic base_url and temperature validators, so an xai
        # agent hears the way out (gateway mode) rather than a URL-shape rule.
        if self.provider == "xai" and (problem := grok_voice.refusal(self)):
            raise ValueError(problem)
        if self.provider == "elevenlabs" and (problem := eleven_realtime.refusal(self)):
            raise ValueError(problem)
        if problem := eleven_realtime.gateway_refusal(self):
            raise ValueError(problem)
        return self

    @model_validator(mode="after")
    def validate_temperature_support(self) -> "S2SConfigSchema":
        if self.provider == "openai" and self.temperature is not None:
            msg = (
                "The OpenAI Realtime GA API does not support temperature; "
                "remove s2s.temperature or use provider 'google'"
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_base_url(self) -> "S2SConfigSchema":
        if self.base_url is None:
            return self
        # Realtime is a WebSocket protocol; the gateway URL must be ws(s)://.
        if not self.base_url.startswith(("ws://", "wss://")):
            msg = "S2S base_url must start with ws:// or wss://"
            raise ValueError(msg)
        # Only the openai (OpenAI-Realtime) provider speaks this endpoint;
        # Gemini Live uses its own SDK transport.
        if self.provider != "openai":
            msg = "S2S base_url is only supported for the openai provider"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_voice(self) -> "S2SConfigSchema":
        openai_voices = {
            "alloy",
            "ash",
            "ballad",
            "coral",
            "echo",
            "sage",
            "shimmer",
            "verse",
        }
        # A gateway base_url routes to non-OpenAI models (e.g. Grok) with their
        # own voice sets, which we can't enumerate — let the gateway validate.
        if (
            self.provider == "openai"
            and self.base_url is None
            and self.voice not in openai_voices
        ):
            msg = (
                f"Invalid OpenAI Realtime voice: {self.voice}. Options: {openai_voices}"
            )
            raise ValueError(msg)
        # Gemini Live's native-audio voice set grows with each model (30+ and
        # counting), so we don't allowlist it — Gemini validates on connect.
        return self


class MCPServerSchema(BaseModel):
    """MCP server connection configuration."""

    name: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-z_][a-z0-9_-]*$")
    transport: str = Field(default="http", pattern=r"^(http|sse|stdio)$")
    url: str | None = Field(
        default=None,
        max_length=2048,
        description="Server URL (required for http/sse transport)",
    )
    headers: dict[str, str] = Field(
        default_factory=dict,
        description="Custom headers sent with requests (e.g. Authorization)",
    )
    command: str | None = Field(
        default=None,
        max_length=256,
        description="Executable command (required for stdio transport)",
    )
    args: list[str] = Field(
        default_factory=list,
        description="Command arguments (stdio transport)",
    )
    env: dict[str, str] = Field(
        default_factory=dict,
        description="Environment variables for subprocess (stdio transport)",
    )
    timeout_seconds: int = Field(
        default=10,
        ge=1,
        le=60,
        description="Connection timeout",
    )
    tool_filter: list[str] | None = Field(
        default=None,
        description="Only expose these tools (None = all tools)",
    )

    @field_validator("url")
    @classmethod
    def https_url(cls, value: str | None, info: ValidationInfo) -> str | None:
        # Also the scheme check: anything but http(s) is refused here.
        return outbound_url(value, info, "url")

    @model_validator(mode="after")
    def validate_transport_fields(self) -> "MCPServerSchema":
        if self.transport in ("http", "sse") and not self.url:
            msg = f"url is required for {self.transport} transport"
            raise ValueError(msg)
        if self.transport == "stdio" and not self.command:
            msg = "command is required for stdio transport"
            raise ValueError(msg)
        return self


class AvatarConfigSchema(BaseModel):
    """Video avatar config (WebRTC only, cascade or S2S). HeyGen or Tavus."""

    enabled: bool = False
    provider: str = Field(
        default="heygen", pattern=rf"^({'|'.join(AVATAR_PROVIDERS)})$"
    )
    # HeyGen (LiveAvatar)
    avatar_id: str | None = Field(default=None, max_length=256)
    is_sandbox: bool = True
    # Tavus
    replica_id: str | None = Field(default=None, max_length=256)
    persona_id: str = Field(default="pipecat-stream", max_length=256)


class AmbienceConfigSchema(BaseModel):
    """A room the agent sounds like it is in (ADR-0021). Absent means off.

    No `enabled` flag: the sound id's absence already says off, and two ways
    to say it are two things that can disagree.
    """

    model_config = ConfigDict(extra="forbid")

    sound: UUID = Field(description="An ambience sound in this project")
    # 0.3, not pipecat's 0.4: an 8 kHz companded line carries background energy
    # more intrusively than a 16 kHz browser call. No ceiling below 1.0: the
    # PSTN echo check (#171) found no spurious interruptions at 0.3.
    volume: float = Field(default=0.3, ge=0.0, le=1.0)

    @field_serializer("sound")
    def _sound_as_str(self, sound: UUID) -> str:
        # config_blob is JSONB and model_dump() is python-mode.
        return str(sound)


class NoiseSuppressionSchema(BaseModel):
    """RNNoise on the caller's audio before it is heard (#573). Off by default."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=False,
        strict=True,
        description="Clean background noise out of the caller's audio",
    )


class WaitReassuranceSchema(BaseModel):
    """What the agent may say while the caller waits on its work (#505).

    User waiting is the silence after the agent's turn while an async tool
    it started is still running. After `interval_secs` of it the model is
    asked whether to reassure the caller — one short line in its own words,
    such as "still pulling that up" — or to stay silent. Never a step toward
    hanging up on the caller as `customer_silent`.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False, description="Off unless turned on")
    interval_secs: float = Field(
        default=10.0,
        ge=WAIT_REASSURANCE_INTERVAL_RANGE[0],
        le=WAIT_REASSURANCE_INTERVAL_RANGE[1],
        description=(
            "Seconds of quiet, while the caller waits on the agent's work, "
            "before the model is asked whether to reassure them; again after "
            "each reassurance, or each choice to stay silent"
        ),
    )


class InlineKnowledgeBaseSchema(LinkKnowledgeBaseRequest):
    """An inline agent's knowledge base (#260): the link endpoint's fields,
    validated the same way, with unknown keys refused like the rest of the
    config."""

    model_config = ConfigDict(extra="forbid")


class AWSCredentialSetSchema(BaseModel):
    """The shape of an AWS credential set — one schema for both places it lives.

    An agent's `aws` block (below) and an `aws` project credential (ADR-0020)
    validate the same fields the same way; only the agent block is gated by
    AWS_AGENT_CREDENTIALS_ENABLED.
    """

    region: str | None = Field(default=None, max_length=64)
    access_key_id: str | None = Field(default=None, max_length=128)
    secret_access_key: str | None = Field(default=None, max_length=512)
    session_token: str | None = Field(default=None, max_length=4096)
    role_arn: str | None = Field(default=None, max_length=2048)
    external_id: str | None = Field(default=None, max_length=1224)
    profile: str | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def validate_key_pair(self) -> "AWSCredentialSetSchema":
        if bool(self.access_key_id) != bool(self.secret_access_key):
            msg = (
                "aws.access_key_id and aws.secret_access_key must be set "
                "together, or neither"
            )
            raise ValueError(msg)
        return self


class AWSConfigSchema(AWSCredentialSetSchema):
    """AWS credentials/region shared by the bedrock LLM and aws S2S providers.

    One block per agent so both providers authenticate as the same principal.
    See adr/0016.
    """

    @model_validator(mode="after")
    def validate_credentials(self) -> "AWSConfigSchema":
        if self.access_key_id:
            # Rejected here, at create, rather than at call time — an agent that
            # looks healthy in the API and fails with a customer on the line is
            # the worse failure. See adr/0016. Agent config only: a project
            # credential is encrypted and outside this surface (ADR-0020).
            from turncall.config.settings import get_settings

            if not get_settings().aws.agent_credentials_enabled:
                msg = (
                    "Per-agent static AWS keys are disabled. Set "
                    "AWS_AGENT_CREDENTIALS_ENABLED=true to allow them, use "
                    "aws.role_arn, which stores no durable secret, or store "
                    "the keys as the project's aws credential "
                    "(PUT /v1/credentials/aws), which is encrypted."
                )
                raise ValueError(msg)
        return self


class RetentionSchema(RetentionConfig):
    """This agent's override of its project's retention (#316, ADR-0024),
    field by field. Applies to the calls of every version of the agent: the
    janitor reads it from the live version (the newest, if none is live).
    Changing what applies (at create, update, publish, rollback or delete)
    needs an admin key, as the project's does. Ignored on an inline agent,
    whose calls take the project's."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class AgentConfigSchema(BaseModel):
    # Reject unknown fields instead of silently dropping them — a typo'd or
    # schema-lagging config section (e.g. a mis-nested "avatar") used to vanish
    # at ingest with no error. Every domain-settable field is declared below.
    model_config = ConfigDict(extra="forbid")

    pipeline_mode: str = Field(default="cascade", pattern=r"^(cascade|s2s)$")
    system_prompt: str = Field(default="", max_length=128000)
    first_message: str | None = Field(default=None, max_length=2000)
    stt: STTConfigSchema = Field(default_factory=STTConfigSchema)
    llm: LLMConfigSchema = Field(default_factory=LLMConfigSchema)
    tts: TTSConfigSchema = Field(default_factory=TTSConfigSchema)
    language: str = Field(default="en", max_length=10)
    expressive_conversation: bool = Field(
        default=False,
        description=(
            "Pipecat's expressive conversation: the LLM writes expression tags "
            "(delivery, sounds, pauses) that the voice performs. Cascade voice "
            "calls only; ignored on S2S and on SMS, Chat and WhatsApp text. "
            "A voice that cannot perform the tags speaks only the words, and "
            "the agent response warns about it"
        ),
    )
    tools: list[ToolDefinitionSchema] = Field(default_factory=list)
    mcp_servers: list[MCPServerSchema] = Field(default_factory=list)
    guardrails: GuardrailsSchema = Field(default_factory=GuardrailsSchema)
    analysis: AnalysisSchema = Field(default_factory=AnalysisSchema)
    silence_timeout_ms: int = Field(default=800, ge=200, le=5000)
    user_idle_timeout_ms: int = Field(
        default=10000,
        ge=0,
        le=300000,
        description=(
            "Silence after the agent stops speaking before the idle guard "
            "reacts: first it speaks idle_message, then it ends the call. "
            "0 disables. Not silence_timeout_ms, which is the VAD stop window "
            "inside a turn."
        ),
    )
    idle_message: str = Field(
        default="Are you still there?",
        max_length=500,
        description="Spoken on the first idle timeout. Cascade speaks it "
        "verbatim; S2S has no TTS stage, so the model is asked to check in.",
    )
    wait_reassurance: WaitReassuranceSchema = Field(
        default_factory=WaitReassuranceSchema,
        description=(
            "What the agent may say while the caller waits on an async tool. "
            "Cascade, and an openai_live agent's client delegate"
        ),
    )
    interruption_enabled: bool = True
    greeting_interruptible: bool = Field(
        default=True,
        description="False: the caller is not heard until the agent's first "
        "reply has finished playing, so a noise as the call connects cannot cut "
        "the greeting off — and anything said over it is lost. Cascade only.",
    )
    smart_turn_detection: bool = Field(
        default=True,
        description="Use ML-based turn detection (SmartTurnV3). Not used with a "
        "Deepgram Flux STT model, which detects the end of the turn itself, "
        "unless its stt.flux_turns is smart_turn.",
    )
    smart_turn_stop_secs: float = Field(
        default=1.0,
        ge=0.5,
        le=10.0,
        description="Max silence before forcing end-of-turn",
    )
    max_call_duration_seconds: int = Field(default=3600, ge=60, le=14400)
    voicemail_detection: VoicemailDetectionSchema = Field(
        default_factory=lambda: VoicemailDetectionSchema()
    )
    s2s: S2SConfigSchema = Field(default_factory=S2SConfigSchema)
    aws: AWSConfigSchema = Field(default_factory=AWSConfigSchema)
    avatar: AvatarConfigSchema = Field(default_factory=AvatarConfigSchema)
    ambience: AmbienceConfigSchema | None = None
    noise_suppression: NoiseSuppressionSchema = Field(
        default_factory=NoiseSuppressionSchema,
        description="RNNoise on the caller's audio, every voice transport",
    )
    retention: RetentionSchema = Field(default_factory=RetentionSchema)
    # Inline agents only — an eval `inline` target here; call-init's `agent`
    # reaches the domain model directly. A stored agent's KBs are its links, so
    # the agent endpoints refuse this, and it is never dumped into a config_blob.
    knowledge_bases: list[InlineKnowledgeBaseSchema] = Field(
        default_factory=list, exclude=True
    )
    skills: list[SkillRefSchema] = Field(
        default_factory=list,
        description=(
            "Skills the model may load mid-call with load_skill, each by name. "
            "Cascade voice only; the call runs each skill's live published "
            "version, or the version an entry pins with version_id"
        ),
    )
    max_loaded_skills: int = Field(
        default=DEFAULT_MAX_LOADED_SKILLS,
        ge=MAX_LOADED_SKILLS_RANGE[0],
        le=MAX_LOADED_SKILLS_RANGE[1],
        description=(
            "How many skills a call may hold loaded at once. Loading one more "
            "unloads the one loaded longest ago, in the same switch"
        ),
    )
    procedures: list[ProcedureSchema] = Field(
        default_factory=list, description=PROCEDURES_DESCRIPTION
    )
    transport: str = Field(default="twilio", pattern=r"^(twilio|webrtc|both)$")
    server_url: ServerUrlConfigSchema = Field(default_factory=ServerUrlConfigSchema)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_unique_tool_names(self) -> "AgentConfigSchema":
        names = [t.name for t in self.tools]
        if len(names) != len(set(names)):
            msg = "Tool names must be unique within an agent"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def refuse_load_skill_in_tools(self) -> "AgentConfigSchema":
        # Offered by the platform to an agent with skills (#424), built from
        # them; listed by hand it would be a load_skill with nothing to load.
        if any(t.name == LOAD_SKILL for t in self.tools):
            msg = (
                f"tools: '{LOAD_SKILL}' is offered automatically to an agent "
                "with skills; list skills in `skills` instead"
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_procedures(self) -> "AgentConfigSchema":
        problem = procedures_refusal_at_api(
            self.procedures,
            tool_names=[t.name for t in self.tools],
            has_mcp_servers=bool(self.mcp_servers),
        )
        if problem:
            raise ValueError(problem)
        return self

    @model_validator(mode="after")
    def validate_flux_turns(self) -> "AgentConfigSchema":
        # Agent-level since #503: `flux_turns: smart_turn` reads the agent's
        # `smart_turn_detection`. Off S2S, as acceptance has it.
        if self.pipeline_mode == "s2s":
            return self
        if refused := flux_turns_refusal(
            self.stt, smart_turn_detection=self.smart_turn_detection
        ):
            raise ValueError(refused[1])
        if mixes_flux(self.stt):
            raise ValueError(MIXED_FLUX_GROUP)
        return self

    @model_validator(mode="after")
    def validate_s2s_constraints(self) -> "AgentConfigSchema":
        if self.pipeline_mode == "s2s" and self.voicemail_detection.enabled:
            msg = "Voicemail detection is not supported in S2S pipeline mode"
            raise ValueError(msg)
        if self.pipeline_mode == "s2s" and (self.stt.failover or self.tts.failover):
            msg = (
                "stt.failover and tts.failover are not supported in S2S pipeline "
                "mode: a realtime model hears and speaks for itself, so there is "
                "no STT or TTS stage to fail over"
            )
            raise ValueError(msg)
        if self.pipeline_mode == "s2s" and self.llm.failover:
            # A client delegate is an ordinary LLM, so it can fail over (#246).
            # A tool-mode KB brings a delegate too (#254); only an inline one
            # is visible here — a stored agent's are links (#260).
            has_tools = bool(self.tools or self.mcp_servers) or any(
                kb.mode == "tool" for kb in self.knowledge_bases
            )
            delegation = resolve_delegation(self.s2s, has_tools=has_tools)
            if delegation is None or delegation.mode != "client":
                msg = (
                    "llm.failover is not supported in S2S pipeline mode outside "
                    "an openai_live client delegate: the conversation lives "
                    "inside the realtime session, so no other provider could "
                    "carry it on"
                )
                raise ValueError(msg)
        has_tools = bool(self.tools or self.mcp_servers) or any(
            kb.mode == "tool" for kb in self.knowledge_bases
        )
        if problem := wait_reassurance.refusal(self, has_tools=has_tools):
            raise ValueError(problem)
        if (
            self.pipeline_mode == "s2s"
            and self.s2s.provider == "openai_live"
            and any(t.name == "handoff_to_agent" for t in self.tools)
        ):
            msg = (
                "handoff_to_agent is not supported on openai_live: a handoff "
                "would swap the delegate's tools but not gpt-live-1's session, "
                "leaving the previous agent's voice and prompt in place"
            )
            raise ValueError(msg)
        if (
            self.pipeline_mode == "s2s"
            and self.s2s.provider == "elevenlabs"
            and (
                problem := eleven_realtime.duration_refusal(
                    self.max_call_duration_seconds
                )
            )
        ):
            raise ValueError(problem)
        return self


# --- Request/Response ---


class AgentResponse(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    id: UUID
    project_id: UUID
    name: str
    environment: str
    version: int
    state: str
    config: dict[str, Any]
    created_at: datetime
    published_at: datetime | None
    # Modes of the agent's linked KBs, which are not in its config: read for
    # the warnings below (#254), never returned.
    kb_modes: tuple[str, ...] = Field(default=(), exclude=True)

    # Derived, not stored (#148), the shape #95 set for eval scenarios: two
    # things an author needs told that cannot be refusals — a "pronunciation"
    # that is the spelling typed back (legal IPA notation, so the validator
    # cannot see it) and a voice that will not read the markup (#147 said this
    # in a build-time log, mid-call, to whoever reads server logs). Computed on
    # every read, so an agent whose model changed under its pronunciations says
    # so too.
    @computed_field  # type: ignore[prop-decorator]
    @property
    def warnings(self) -> list[dict[str, Any]]:
        from turncall.domain.models import AgentConfig
        from turncall.orchestrator.config_warnings import config_warnings

        try:
            parsed = AgentConfig.model_validate(self.config)
        except ValidationError as exc:
            # A stored config this cannot parse has a louder problem than any
            # warning, and an advisory check must never cost the caller their
            # agent read. Not silent: `coding-style.md`.
            logger.debug("agent_warning_check_skipped: {error}", error=str(exc))
            return []
        return config_warnings(parsed, self.kb_modes)

    @classmethod
    def from_row(cls, row: Any, kb_modes: Sequence[str] = ()) -> "AgentResponse":
        config = row.config_blob
        config = _sanitize_config(config)
        return cls(
            kb_modes=tuple(kb_modes),
            id=row.id,
            project_id=row.project_id,
            name=row.name,
            environment=row.environment,
            version=row.version,
            state=row.state,
            config=config,
            created_at=row.created_at,
            published_at=row.published_at,
        )
