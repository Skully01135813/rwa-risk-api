"""Strict data contracts for the voice intelligence layer."""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from ai_intelligence.models import AssistantResponse


# ---------------------------------------------------------
# Application safety limits
# ---------------------------------------------------------

MAX_AUDIO_INPUT_BYTES = 10 * 1024 * 1024
MAX_AUDIO_OUTPUT_BYTES = 20 * 1024 * 1024

MAX_TRANSCRIPTION_LENGTH = 4000
MAX_SPEECH_TEXT_LENGTH = 8000
MAX_PORTFOLIO_REFERENCE_LENGTH = 256
MAX_ERROR_MESSAGE_LENGTH = 1000


# ---------------------------------------------------------
# Supported audio formats
# ---------------------------------------------------------

AudioInputFormat = Literal[
    "wav",
    "mp3",
    "webm",
    "m4a",
    "ogg",
    "flac",
]

AudioOutputFormat = Literal[
    "wav",
    "mp3",
]


# ---------------------------------------------------------
# Base validation model
# ---------------------------------------------------------

class VoiceContractModel(BaseModel):
    """Common validation rules for voice contracts."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        revalidate_instances="always",
        frozen=True,
    )


# ---------------------------------------------------------
# Audio input
# ---------------------------------------------------------

class AudioInput(VoiceContractModel):
    """An audio recording submitted for transcription."""

    audio_bytes: bytes = Field(
        min_length=1,
        max_length=MAX_AUDIO_INPUT_BYTES,
        repr=False,
    )

    audio_format: AudioInputFormat

    @property
    def size_bytes(self) -> int:
        return len(self.audio_bytes)


# ---------------------------------------------------------
# Transcription request
# ---------------------------------------------------------

class TranscriptionRequest(VoiceContractModel):
    """Request to convert recorded speech into text."""

    audio: AudioInput

    language: Literal["en"] = "en"


# ---------------------------------------------------------
# Transcription response
# ---------------------------------------------------------

class TranscriptionResponse(VoiceContractModel):
    """Validated text returned by a speech provider."""

    text: str = Field(
        min_length=1,
        max_length=MAX_TRANSCRIPTION_LENGTH,
    )

    language: Literal["en"] = "en"

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(
                "Transcription must not be blank."
            )

        return value.strip()


# ---------------------------------------------------------
# Speech synthesis request
# ---------------------------------------------------------

class SpeechRequest(VoiceContractModel):
    """Validated text submitted for speech synthesis."""

    text: str = Field(
        min_length=1,
        max_length=MAX_SPEECH_TEXT_LENGTH,
    )

    audio_format: AudioOutputFormat = "wav"

    language: Literal["en"] = "en"

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(
                "Speech text must not be blank."
            )

        return value.strip()


# ---------------------------------------------------------
# Speech synthesis response
# ---------------------------------------------------------

class SpeechResponse(VoiceContractModel):
    """Generated audio returned by a speech provider."""

    audio_bytes: bytes = Field(
        min_length=1,
        max_length=MAX_AUDIO_OUTPUT_BYTES,
        repr=False,
    )

    audio_format: AudioOutputFormat

    @property
    def size_bytes(self) -> int:
        return len(self.audio_bytes)

    @property
    def content_type(self) -> str:
        if self.audio_format == "wav":
            return "audio/wav"

        return "audio/mpeg"


# ---------------------------------------------------------
# Controlled voice error
# ---------------------------------------------------------

class VoiceError(VoiceContractModel):
    """Sanitized error information for voice operations."""

    code: str = Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Z][A-Z0-9_]*$",
    )

    message: str = Field(
        min_length=1,
        max_length=MAX_ERROR_MESSAGE_LENGTH,
    )

    retryable: bool = False

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(
                "Voice error message must not be blank."
            )

        return value.strip()


# ---------------------------------------------------------
# Voice query request
# ---------------------------------------------------------

class VoiceQueryRequest(VoiceContractModel):
    """A spoken financial question with portfolio context."""

    audio: AudioInput

    portfolio_reference: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_PORTFOLIO_REFERENCE_LENGTH,
    )

    language: Literal["en"] = "en"

    output_audio_format: AudioOutputFormat = "wav"

    @field_validator("portfolio_reference")
    @classmethod
    def validate_portfolio_reference(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        if not value.strip():
            raise ValueError(
                "Portfolio reference must not be blank."
            )

        return value.strip()


# ---------------------------------------------------------
# Voice query response
# ---------------------------------------------------------

VoiceQueryStatus = Literal[
    "SUCCESS",
    "CLARIFICATION_REQUIRED",
    "TRANSCRIPTION_ERROR",
    "ASSISTANT_ERROR",
    "SPEECH_ERROR",
    "VALIDATION_ERROR",
]


class VoiceQueryResponse(VoiceContractModel):
    """Combined voice and validated financial response."""

    status: VoiceQueryStatus

    transcription: TranscriptionResponse | None = None

    assistant_response: AssistantResponse | None = None

    speech_text: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_SPEECH_TEXT_LENGTH,
    )

    speech: SpeechResponse | None = None

    clarification_required: bool = False

    human_review_required: bool = False

    error: VoiceError | None = None

    @field_validator("speech_text")
    @classmethod
    def validate_speech_text(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        if not value.strip():
            raise ValueError(
                "Speech text must not be blank."
            )

        return value.strip()

    @model_validator(mode="after")
    def validate_response_consistency(self):
        """Enforce consistency across the voice workflow."""

        if self.speech is not None:
            if self.speech_text is None:
                raise ValueError(
                    "Generated audio requires speech text."
                )

        if self.assistant_response is not None:
            if self.transcription is None:
                raise ValueError(
                    "Assistant response requires transcription."
                )

            if (
                self.assistant_response.human_review_required
                and not self.human_review_required
            ):
                raise ValueError(
                    "Financial human review cannot be suppressed."
                )

            if (
                self.assistant_response.clarification_required
                != self.clarification_required
            ):
                raise ValueError(
                    "Clarification requirements must be preserved."
                )

        if self.status == "SUCCESS":
            if self.transcription is None:
                raise ValueError(
                    "Successful voice query requires transcription."
                )

            if self.assistant_response is None:
                raise ValueError(
                    "Successful voice query requires assistant response."
                )

            if self.assistant_response.status != "SUCCESS":
                raise ValueError(
                    "Successful voice query requires successful "
                    "financial intelligence."
                )

            if self.speech_text is None or self.speech is None:
                raise ValueError(
                    "Successful voice query requires speech output."
                )

            if self.error is not None:
                raise ValueError(
                    "Successful voice query cannot contain an error."
                )

            if self.clarification_required:
                raise ValueError(
                    "Successful voice query cannot require clarification."
                )

        elif self.status == "CLARIFICATION_REQUIRED":
            if not self.clarification_required:
                raise ValueError(
                    "Clarification status requires clarification flag."
                )

            if self.transcription is None:
                raise ValueError(
                    "Clarification requires transcription."
                )

            if self.assistant_response is None:
                raise ValueError(
                    "Clarification requires assistant response."
                )

            if (
                self.assistant_response.status
                != "CLARIFICATION_REQUIRED"
            ):
                raise ValueError(
                    "Assistant must require clarification."
                )

            if self.error is not None:
                raise ValueError(
                    "Clarification cannot contain a voice error."
                )

        else:
            if self.error is None:
                raise ValueError(
                    "Failed voice query requires an error."
                )

            if not self.human_review_required:
                raise ValueError(
                    "Failed voice query requires human review."
                )

            if self.speech is not None:
                raise ValueError(
                    "Failed voice query cannot contain generated audio."
                )

            if self.status == "TRANSCRIPTION_ERROR":
                if (
                    self.transcription is not None
                    or self.assistant_response is not None
                    or self.speech_text is not None
                ):
                    raise ValueError(
                        "Transcription failure cannot contain "
                        "downstream results."
                    )

            elif self.status == "ASSISTANT_ERROR":
                if self.transcription is None:
                    raise ValueError(
                        "Assistant failure requires transcription."
                    )

                if self.assistant_response is not None:
                    if self.assistant_response.status in (
                        "SUCCESS",
                        "CLARIFICATION_REQUIRED",
                    ):
                        raise ValueError(
                            "Assistant error requires a failed "
                            "assistant response."
                        )

                if self.speech_text is not None:
                    raise ValueError(
                        "Assistant failure cannot contain speech text."
                    )

            elif self.status == "SPEECH_ERROR":
                if (
                    self.transcription is None
                    or self.assistant_response is None
                    or self.speech_text is None
                ):
                    raise ValueError(
                        "Speech failure requires completed "
                        "upstream results."
                    )

                if self.assistant_response.status not in (
                    "SUCCESS",
                    "CLARIFICATION_REQUIRED",
                ):
                    raise ValueError(
                        "Speech failure requires a usable "
                        "assistant response."
                    )

        return self