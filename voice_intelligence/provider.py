"""Provider-independent interfaces for voice intelligence."""

from abc import ABC, abstractmethod

from voice_intelligence.models import (
    TranscriptionRequest,
    TranscriptionResponse,
    SpeechRequest,
    SpeechResponse,
    VoiceError,
)


class VoiceProviderError(Exception):
    """Controlled error raised by a voice provider."""

    def __init__(
        self,
        code: str,
        message: str,
        retryable: bool = False,
    ) -> None:

        self.error = VoiceError(
            code=code,
            message=message,
            retryable=retryable,
        )

        super().__init__(self.error.message)

    @property
    def code(self) -> str:
        """Return the standardized error code."""

        return self.error.code

    @property
    def message(self) -> str:
        """Return the controlled error message."""

        return self.error.message

    @property
    def retryable(self) -> bool:
        """Indicate whether retrying may be appropriate."""

        return self.error.retryable

    def to_voice_error(self) -> VoiceError:
        """Return a validated voice error contract."""

        return VoiceError.model_validate(self.error)


class VoiceProvider(ABC):
    """Abstract interface for speech processing providers.

    Implementations must:

    - Accept validated voice request models.
    - Return validated voice response models.
    - Raise controlled VoiceProviderError exceptions.
    - Preserve the requested language and output format.
    - Avoid exposing credentials or sensitive provider errors.
    - Avoid unnecessary storage of audio or transcripts.
    - Release resources safely when closed.

    Speech providers must not calculate financial values,
    modify financial assessments, or execute transactions.
    """

    @abstractmethod
    def transcribe(
        self,
        request: TranscriptionRequest,
    ) -> TranscriptionResponse:
        """Convert supplied audio into validated text.

        Implementations must not activate microphones
        or capture audio independently.

        The supplied audio is the only audio input.
        """

        raise NotImplementedError

    @abstractmethod
    def synthesize(
        self,
        request: SpeechRequest,
    ) -> SpeechResponse:
        """Convert supplied text into speech audio.

        Implementations must not intentionally rewrite,
        summarize, or modify the supplied financial text.

        The requested output audio format must be
        preserved in the returned response.
        """

        raise NotImplementedError

    def close(self) -> None:
        """Release resources owned by the provider.

        Providers without external resources may use
        this default no-operation implementation.

        Implementations should make repeated calls safe.
        """

        return None

    def __enter__(self) -> "VoiceProvider":
        """Support context-managed provider usage."""

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> bool:
        """Release resources without suppressing errors."""

        self.close()

        return False