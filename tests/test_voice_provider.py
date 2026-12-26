"""Automated contract tests for voice provider interfaces."""

import unittest

from pydantic import ValidationError

from voice_intelligence.models import (
    AudioInput,
    TranscriptionRequest,
    TranscriptionResponse,
    SpeechRequest,
    SpeechResponse,
    VoiceError,
)

from voice_intelligence.provider import (
    VoiceProvider,
    VoiceProviderError,
)


class ExampleVoiceProvider(VoiceProvider):
    """Deterministic provider used only for contract testing."""

    def __init__(self):
        self.closed = False
        self.close_calls = 0
        self.transcription_calls = 0
        self.speech_calls = 0

    def transcribe(
        self,
        request: TranscriptionRequest,
    ) -> TranscriptionResponse:

        if self.closed:
            raise VoiceProviderError(
                code="PROVIDER_CLOSED",
                message="Voice provider is closed.",
            )

        self.transcription_calls += 1

        return TranscriptionResponse(
            text="How is my portfolio today?",
            language=request.language,
        )

    def synthesize(
        self,
        request: SpeechRequest,
    ) -> SpeechResponse:

        if self.closed:
            raise VoiceProviderError(
                code="PROVIDER_CLOSED",
                message="Voice provider is closed.",
            )

        self.speech_calls += 1

        return SpeechResponse(
            audio_bytes=b"simulated-speech-audio",
            audio_format=request.audio_format,
        )

    def close(self) -> None:
        self.close_calls += 1
        self.closed = True


class TranscriptionOnlyProvider(VoiceProvider):

    def transcribe(self, request):
        return TranscriptionResponse(
            text="Example transcription."
        )


class SpeechOnlyProvider(VoiceProvider):

    def synthesize(self, request):
        return SpeechResponse(
            audio_bytes=b"simulated-audio",
            audio_format=request.audio_format,
        )


class DefaultCleanupProvider(VoiceProvider):

    def transcribe(self, request):
        return TranscriptionResponse(
            text="Example transcription."
        )

    def synthesize(self, request):
        return SpeechResponse(
            audio_bytes=b"simulated-audio",
            audio_format=request.audio_format,
        )


def make_transcription_request():
    return TranscriptionRequest(
        audio=AudioInput(
            audio_bytes=b"simulated-input-audio",
            audio_format="wav",
        ),
        language="en",
    )


def make_speech_request(audio_format="wav"):
    return SpeechRequest(
        text="Human review is required.",
        audio_format=audio_format,
        language="en",
    )


class TestVoiceProviderError(unittest.TestCase):

    def test_error_is_exception(self):
        error = VoiceProviderError(
            code="PROVIDER_ERROR",
            message="Voice provider failed.",
        )

        self.assertIsInstance(error, Exception)

    def test_error_code_preserved(self):
        error = VoiceProviderError(
            code="TRANSCRIPTION_FAILED",
            message="Transcription failed.",
        )

        self.assertEqual(
            error.code,
            "TRANSCRIPTION_FAILED",
        )

    def test_error_message_preserved(self):
        error = VoiceProviderError(
            code="PROVIDER_ERROR",
            message="Voice provider failed.",
        )

        self.assertEqual(
            error.message,
            "Voice provider failed.",
        )

    def test_exception_string_matches_message(self):
        error = VoiceProviderError(
            code="PROVIDER_ERROR",
            message="Voice provider failed.",
        )

        self.assertEqual(
            str(error),
            "Voice provider failed.",
        )

    def test_retryable_defaults_to_false(self):
        error = VoiceProviderError(
            code="PROVIDER_ERROR",
            message="Voice provider failed.",
        )

        self.assertFalse(error.retryable)

    def test_retryable_true_preserved(self):
        error = VoiceProviderError(
            code="PROVIDER_TIMEOUT",
            message="Voice provider timed out.",
            retryable=True,
        )

        self.assertTrue(error.retryable)

    def test_retryable_false_preserved(self):
        error = VoiceProviderError(
            code="PROVIDER_ERROR",
            message="Voice provider failed.",
            retryable=False,
        )

        self.assertFalse(error.retryable)

    def test_error_contract_type(self):
        error = VoiceProviderError(
            code="PROVIDER_ERROR",
            message="Voice provider failed.",
        )

        self.assertIsInstance(
            error.error,
            VoiceError,
        )

    def test_to_voice_error_returns_validated_model(self):
        error = VoiceProviderError(
            code="PROVIDER_TIMEOUT",
            message="Voice provider timed out.",
            retryable=True,
        )

        result = error.to_voice_error()

        self.assertIsInstance(result, VoiceError)

        self.assertEqual(
            result.code,
            "PROVIDER_TIMEOUT",
        )

        self.assertEqual(
            result.message,
            "Voice provider timed out.",
        )

        self.assertTrue(result.retryable)

    def test_error_message_whitespace_trimmed(self):
        error = VoiceProviderError(
            code="PROVIDER_ERROR",
            message="  Voice provider failed.  ",
        )

        self.assertEqual(
            error.message,
            "Voice provider failed.",
        )

    def test_empty_error_code_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceProviderError(
                code="",
                message="Voice provider failed.",
            )

    def test_lowercase_error_code_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceProviderError(
                code="provider_error",
                message="Voice provider failed.",
            )

    def test_invalid_error_code_characters_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceProviderError(
                code="PROVIDER-ERROR",
                message="Voice provider failed.",
            )

    def test_blank_error_message_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceProviderError(
                code="PROVIDER_ERROR",
                message="   ",
            )

    def test_empty_error_message_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceProviderError(
                code="PROVIDER_ERROR",
                message="",
            )

    def test_oversized_error_message_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceProviderError(
                code="PROVIDER_ERROR",
                message="x" * 1001,
            )

    def test_oversized_error_code_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceProviderError(
                code="A" * 129,
                message="Voice provider failed.",
            )

    def test_invalid_retryable_type_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceProviderError(
                code="PROVIDER_ERROR",
                message="Voice provider failed.",
                retryable="true",
            )

    def test_provider_error_can_be_raised_and_caught(self):
        with self.assertRaises(VoiceProviderError) as context:
            raise VoiceProviderError(
                code="SPEECH_FAILED",
                message="Speech generation failed.",
            )

        self.assertEqual(
            context.exception.code,
            "SPEECH_FAILED",
        )


class TestVoiceProviderInterface(unittest.TestCase):

    def test_abstract_provider_cannot_be_instantiated(self):
        with self.assertRaises(TypeError):
            VoiceProvider()

    def test_transcription_only_provider_rejected(self):
        with self.assertRaises(TypeError):
            TranscriptionOnlyProvider()

    def test_speech_only_provider_rejected(self):
        with self.assertRaises(TypeError):
            SpeechOnlyProvider()

    def test_complete_provider_can_be_instantiated(self):
        provider = ExampleVoiceProvider()

        self.assertIsInstance(
            provider,
            VoiceProvider,
        )

    def test_transcription_returns_validated_response(self):
        provider = ExampleVoiceProvider()

        result = provider.transcribe(
            make_transcription_request()
        )

        self.assertIsInstance(
            result,
            TranscriptionResponse,
        )

    def test_transcription_text_preserved(self):
        provider = ExampleVoiceProvider()

        result = provider.transcribe(
            make_transcription_request()
        )

        self.assertEqual(
            result.text,
            "How is my portfolio today?",
        )

    def test_transcription_language_preserved(self):
        provider = ExampleVoiceProvider()

        request = make_transcription_request()
        result = provider.transcribe(request)

        self.assertEqual(
            result.language,
            request.language,
        )

    def test_transcription_call_count(self):
        provider = ExampleVoiceProvider()

        provider.transcribe(
            make_transcription_request()
        )

        self.assertEqual(
            provider.transcription_calls,
            1,
        )

        self.assertEqual(provider.speech_calls, 0)

    def test_speech_returns_validated_response(self):
        provider = ExampleVoiceProvider()

        result = provider.synthesize(
            make_speech_request()
        )

        self.assertIsInstance(
            result,
            SpeechResponse,
        )

    def test_speech_audio_preserved(self):
        provider = ExampleVoiceProvider()

        result = provider.synthesize(
            make_speech_request()
        )

        self.assertEqual(
            result.audio_bytes,
            b"simulated-speech-audio",
        )

    def test_wav_output_format_preserved(self):
        provider = ExampleVoiceProvider()

        result = provider.synthesize(
            make_speech_request("wav")
        )

        self.assertEqual(result.audio_format, "wav")
        self.assertEqual(result.content_type, "audio/wav")

    def test_mp3_output_format_preserved(self):
        provider = ExampleVoiceProvider()

        result = provider.synthesize(
            make_speech_request("mp3")
        )

        self.assertEqual(result.audio_format, "mp3")
        self.assertEqual(result.content_type, "audio/mpeg")

    def test_speech_call_count(self):
        provider = ExampleVoiceProvider()

        provider.synthesize(
            make_speech_request()
        )

        self.assertEqual(provider.speech_calls, 1)

        self.assertEqual(
            provider.transcription_calls,
            0,
        )

    def test_transcription_after_close_rejected(self):
        provider = ExampleVoiceProvider()
        provider.close()

        with self.assertRaises(VoiceProviderError) as context:
            provider.transcribe(
                make_transcription_request()
            )

        self.assertEqual(
            context.exception.code,
            "PROVIDER_CLOSED",
        )

    def test_speech_after_close_rejected(self):
        provider = ExampleVoiceProvider()
        provider.close()

        with self.assertRaises(VoiceProviderError) as context:
            provider.synthesize(
                make_speech_request()
            )

        self.assertEqual(
            context.exception.code,
            "PROVIDER_CLOSED",
        )


class TestVoiceProviderResourceManagement(unittest.TestCase):

    def test_default_close_returns_none(self):
        provider = DefaultCleanupProvider()

        self.assertIsNone(provider.close())

    def test_default_close_can_be_repeated(self):
        provider = DefaultCleanupProvider()

        provider.close()
        provider.close()

    def test_explicit_close_releases_test_provider(self):
        provider = ExampleVoiceProvider()

        self.assertFalse(provider.closed)

        provider.close()

        self.assertTrue(provider.closed)
        self.assertEqual(provider.close_calls, 1)

    def test_repeated_close_is_safe(self):
        provider = ExampleVoiceProvider()

        provider.close()
        provider.close()

        self.assertTrue(provider.closed)
        self.assertEqual(provider.close_calls, 2)

    def test_context_manager_returns_provider(self):
        provider = ExampleVoiceProvider()

        with provider as active_provider:
            self.assertIs(
                active_provider,
                provider,
            )

    def test_provider_remains_open_inside_context(self):
        provider = ExampleVoiceProvider()

        with provider:
            self.assertFalse(provider.closed)

    def test_context_manager_closes_provider(self):
        provider = ExampleVoiceProvider()

        with provider:
            pass

        self.assertTrue(provider.closed)
        self.assertEqual(provider.close_calls, 1)

    def test_context_manager_supports_transcription(self):
        provider = ExampleVoiceProvider()

        with provider as active_provider:
            result = active_provider.transcribe(
                make_transcription_request()
            )

        self.assertEqual(
            result.text,
            "How is my portfolio today?",
        )

        self.assertTrue(provider.closed)

    def test_context_manager_supports_speech(self):
        provider = ExampleVoiceProvider()

        with provider as active_provider:
            result = active_provider.synthesize(
                make_speech_request()
            )

        self.assertIsInstance(
            result,
            SpeechResponse,
        )

        self.assertTrue(provider.closed)

    def test_context_manager_closes_after_runtime_error(self):
        provider = ExampleVoiceProvider()

        with self.assertRaises(RuntimeError):
            with provider:
                raise RuntimeError(
                    "Simulated application failure."
                )

        self.assertTrue(provider.closed)
        self.assertEqual(provider.close_calls, 1)

    def test_context_manager_does_not_suppress_provider_error(self):
        provider = ExampleVoiceProvider()

        with self.assertRaises(VoiceProviderError) as context:
            with provider:
                raise VoiceProviderError(
                    code="TRANSCRIPTION_FAILED",
                    message="Transcription failed.",
                )

        self.assertEqual(
            context.exception.code,
            "TRANSCRIPTION_FAILED",
        )

        self.assertTrue(provider.closed)

    def test_context_manager_preserves_original_exception(self):
        provider = ExampleVoiceProvider()

        original_error = RuntimeError(
            "Original application failure."
        )

        with self.assertRaises(RuntimeError) as context:
            with provider:
                raise original_error

        self.assertIs(
            context.exception,
            original_error,
        )

    def test_default_provider_supports_context_management(self):
        provider = DefaultCleanupProvider()

        with provider as active_provider:
            self.assertIs(
                active_provider,
                provider,
            )

    def test_exit_returns_false(self):
        provider = ExampleVoiceProvider()

        result = provider.__exit__(
            None,
            None,
            None,
        )

        self.assertIs(result, False)
        self.assertTrue(provider.closed)


if __name__ == "__main__":
    unittest.main()