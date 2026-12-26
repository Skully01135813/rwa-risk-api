"""Automated validation tests for voice intelligence contracts."""

import unittest

from pydantic import ValidationError

from ai_intelligence.models import AssistantResponse

from voice_intelligence.models import (
    MAX_AUDIO_INPUT_BYTES,
    MAX_AUDIO_OUTPUT_BYTES,
    MAX_TRANSCRIPTION_LENGTH,
    MAX_SPEECH_TEXT_LENGTH,
    MAX_PORTFOLIO_REFERENCE_LENGTH,
    AudioInput,
    TranscriptionRequest,
    TranscriptionResponse,
    SpeechRequest,
    SpeechResponse,
    VoiceError,
    VoiceQueryRequest,
    VoiceQueryResponse,
)


# ---------------------------------------------------------
# Shared test fixtures
# ---------------------------------------------------------

def make_audio():
    return AudioInput(
        audio_bytes=b"simulated-audio",
        audio_format="wav",
    )


def make_transcription():
    return TranscriptionResponse(
        text="How is my portfolio today?"
    )


def make_speech():
    return SpeechResponse(
        audio_bytes=b"simulated-speech",
        audio_format="wav",
    )


def make_error():
    return VoiceError(
        code="VOICE_PROVIDER_ERROR",
        message="The voice provider is unavailable.",
        retryable=True,
    )


def make_clarification_response():
    return AssistantResponse(
        status="CLARIFICATION_REQUIRED",
        answer="Please identify your portfolio.",
        assessment_type=None,
        assessment=None,
        clarification_required=True,
        human_review_required=True,
        error=None,
        statistics={
            "provider_iterations": 0,
            "tool_calls": 0,
            "successful_tool_calls": 0,
            "failed_tool_calls": 0,
        },
    )


# ---------------------------------------------------------
# Audio input validation
# ---------------------------------------------------------

class TestAudioInput(unittest.TestCase):

    def test_valid_audio_input(self):
        audio = make_audio()

        self.assertEqual(audio.audio_format, "wav")
        self.assertEqual(
            audio.size_bytes,
            len(b"simulated-audio"),
        )

    def test_supported_audio_formats(self):
        for audio_format in (
            "wav",
            "mp3",
            "webm",
            "m4a",
            "ogg",
            "flac",
        ):
            with self.subTest(audio_format=audio_format):
                audio = AudioInput(
                    audio_bytes=b"audio",
                    audio_format=audio_format,
                )

                self.assertEqual(
                    audio.audio_format,
                    audio_format,
                )

    def test_empty_audio_rejected(self):
        with self.assertRaises(ValidationError):
            AudioInput(
                audio_bytes=b"",
                audio_format="wav",
            )

    def test_unsupported_audio_format_rejected(self):
        with self.assertRaises(ValidationError):
            AudioInput(
                audio_bytes=b"audio",
                audio_format="exe",
            )

    def test_uppercase_audio_format_rejected(self):
        with self.assertRaises(ValidationError):
            AudioInput(
                audio_bytes=b"audio",
                audio_format="WAV",
            )

    def test_string_audio_rejected(self):
        with self.assertRaises(ValidationError):
            AudioInput(
                audio_bytes="not-binary-audio",
                audio_format="wav",
            )

    def test_maximum_audio_size_accepted(self):
        audio = AudioInput(
            audio_bytes=b"x" * MAX_AUDIO_INPUT_BYTES,
            audio_format="wav",
        )

        self.assertEqual(
            audio.size_bytes,
            MAX_AUDIO_INPUT_BYTES,
        )

    def test_oversized_audio_rejected(self):
        with self.assertRaises(ValidationError):
            AudioInput(
                audio_bytes=b"x" * (
                    MAX_AUDIO_INPUT_BYTES + 1
                ),
                audio_format="wav",
            )

    def test_unknown_audio_field_rejected(self):
        with self.assertRaises(ValidationError):
            AudioInput(
                audio_bytes=b"audio",
                audio_format="wav",
                unexpected_field=True,
            )

    def test_audio_model_is_frozen(self):
        audio = make_audio()

        with self.assertRaises(ValidationError):
            audio.audio_format = "mp3"

    def test_audio_bytes_hidden_from_repr(self):
        audio = AudioInput(
            audio_bytes=b"private-recording-content",
            audio_format="wav",
        )

        self.assertNotIn(
            "private-recording-content",
            repr(audio),
        )


# ---------------------------------------------------------
# Transcription request validation
# ---------------------------------------------------------

class TestTranscriptionRequest(unittest.TestCase):

    def test_valid_transcription_request(self):
        request = TranscriptionRequest(
            audio=make_audio(),
        )

        self.assertEqual(request.language, "en")
        self.assertEqual(
            request.audio.audio_format,
            "wav",
        )

    def test_unsupported_language_rejected(self):
        with self.assertRaises(ValidationError):
            TranscriptionRequest(
                audio=make_audio(),
                language="fr",
            )

    def test_missing_audio_rejected(self):
        with self.assertRaises(ValidationError):
            TranscriptionRequest()

    def test_invalid_nested_audio_rejected(self):
        with self.assertRaises(ValidationError):
            TranscriptionRequest(
                audio={
                    "audio_bytes": b"",
                    "audio_format": "wav",
                },
            )


# ---------------------------------------------------------
# Transcription response validation
# ---------------------------------------------------------

class TestTranscriptionResponse(unittest.TestCase):

    def test_valid_transcription(self):
        response = make_transcription()

        self.assertEqual(
            response.text,
            "How is my portfolio today?",
        )

    def test_transcription_whitespace_trimmed(self):
        response = TranscriptionResponse(
            text="  How is my portfolio today?  "
        )

        self.assertEqual(
            response.text,
            "How is my portfolio today?",
        )

    def test_empty_transcription_rejected(self):
        with self.assertRaises(ValidationError):
            TranscriptionResponse(text="")

    def test_blank_transcription_rejected(self):
        with self.assertRaises(ValidationError):
            TranscriptionResponse(text="   \t\n")

    def test_numeric_transcription_rejected(self):
        with self.assertRaises(ValidationError):
            TranscriptionResponse(text=12345)

    def test_maximum_transcription_length_accepted(self):
        response = TranscriptionResponse(
            text="x" * MAX_TRANSCRIPTION_LENGTH,
        )

        self.assertEqual(
            len(response.text),
            MAX_TRANSCRIPTION_LENGTH,
        )

    def test_oversized_transcription_rejected(self):
        with self.assertRaises(ValidationError):
            TranscriptionResponse(
                text="x" * (
                    MAX_TRANSCRIPTION_LENGTH + 1
                ),
            )

    def test_unsupported_transcription_language(self):
        with self.assertRaises(ValidationError):
            TranscriptionResponse(
                text="Valid text",
                language="de",
            )


# ---------------------------------------------------------
# Speech request validation
# ---------------------------------------------------------

class TestSpeechRequest(unittest.TestCase):

    def test_valid_speech_request(self):
        request = SpeechRequest(
            text="Your portfolio requires human review."
        )

        self.assertEqual(request.audio_format, "wav")
        self.assertEqual(request.language, "en")

    def test_mp3_output_supported(self):
        request = SpeechRequest(
            text="Portfolio briefing.",
            audio_format="mp3",
        )

        self.assertEqual(request.audio_format, "mp3")

    def test_unsupported_output_format_rejected(self):
        with self.assertRaises(ValidationError):
            SpeechRequest(
                text="Portfolio briefing.",
                audio_format="exe",
            )

    def test_empty_speech_text_rejected(self):
        with self.assertRaises(ValidationError):
            SpeechRequest(text="")

    def test_blank_speech_text_rejected(self):
        with self.assertRaises(ValidationError):
            SpeechRequest(text="   \t\n")

    def test_speech_whitespace_trimmed(self):
        request = SpeechRequest(
            text="  Portfolio briefing.  "
        )

        self.assertEqual(
            request.text,
            "Portfolio briefing.",
        )

    def test_maximum_speech_length_accepted(self):
        request = SpeechRequest(
            text="x" * MAX_SPEECH_TEXT_LENGTH,
        )

        self.assertEqual(
            len(request.text),
            MAX_SPEECH_TEXT_LENGTH,
        )

    def test_oversized_speech_text_rejected(self):
        with self.assertRaises(ValidationError):
            SpeechRequest(
                text="x" * (
                    MAX_SPEECH_TEXT_LENGTH + 1
                ),
            )

    def test_invalid_speech_text_type_rejected(self):
        with self.assertRaises(ValidationError):
            SpeechRequest(text=12345)

    def test_unsupported_speech_language_rejected(self):
        with self.assertRaises(ValidationError):
            SpeechRequest(
                text="Portfolio briefing.",
                language="es",
            )


# ---------------------------------------------------------
# Speech response validation
# ---------------------------------------------------------

class TestSpeechResponse(unittest.TestCase):

    def test_valid_speech_response(self):
        response = make_speech()

        self.assertEqual(
            response.size_bytes,
            len(b"simulated-speech"),
        )

    def test_wav_content_type(self):
        response = make_speech()

        self.assertEqual(
            response.content_type,
            "audio/wav",
        )

    def test_mp3_content_type(self):
        response = SpeechResponse(
            audio_bytes=b"speech",
            audio_format="mp3",
        )

        self.assertEqual(
            response.content_type,
            "audio/mpeg",
        )

    def test_empty_generated_audio_rejected(self):
        with self.assertRaises(ValidationError):
            SpeechResponse(
                audio_bytes=b"",
                audio_format="wav",
            )

    def test_invalid_generated_audio_type(self):
        with self.assertRaises(ValidationError):
            SpeechResponse(
                audio_bytes="not-binary-audio",
                audio_format="wav",
            )

    def test_maximum_generated_audio_size_accepted(self):
        response = SpeechResponse(
            audio_bytes=b"x" * MAX_AUDIO_OUTPUT_BYTES,
            audio_format="wav",
        )

        self.assertEqual(
            response.size_bytes,
            MAX_AUDIO_OUTPUT_BYTES,
        )

    def test_oversized_generated_audio_rejected(self):
        with self.assertRaises(ValidationError):
            SpeechResponse(
                audio_bytes=b"x" * (
                    MAX_AUDIO_OUTPUT_BYTES + 1
                ),
                audio_format="wav",
            )

    def test_generated_audio_hidden_from_repr(self):
        response = SpeechResponse(
            audio_bytes=b"private-generated-speech",
            audio_format="wav",
        )

        self.assertNotIn(
            "private-generated-speech",
            repr(response),
        )

    def test_unsupported_generated_format_rejected(self):
        with self.assertRaises(ValidationError):
            SpeechResponse(
                audio_bytes=b"speech",
                audio_format="webm",
            )


# ---------------------------------------------------------
# Voice error validation
# ---------------------------------------------------------

class TestVoiceError(unittest.TestCase):

    def test_valid_voice_error(self):
        error = make_error()

        self.assertEqual(
            error.code,
            "VOICE_PROVIDER_ERROR",
        )

        self.assertTrue(error.retryable)

    def test_retryable_defaults_to_false(self):
        error = VoiceError(
            code="VOICE_ERROR",
            message="Voice operation failed.",
        )

        self.assertFalse(error.retryable)

    def test_lowercase_error_code_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceError(
                code="voice_error",
                message="Voice operation failed.",
            )

    def test_error_code_with_spaces_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceError(
                code="VOICE ERROR",
                message="Voice operation failed.",
            )

    def test_empty_error_code_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceError(
                code="",
                message="Voice operation failed.",
            )

    def test_blank_error_message_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceError(
                code="VOICE_ERROR",
                message="   ",
            )

    def test_invalid_retryable_type_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceError(
                code="VOICE_ERROR",
                message="Voice operation failed.",
                retryable="true",
            )


# ---------------------------------------------------------
# Voice query request validation
# ---------------------------------------------------------

class TestVoiceQueryRequest(unittest.TestCase):

    def test_valid_voice_query(self):
        request = VoiceQueryRequest(
            audio=make_audio(),
            portfolio_reference=(
                "australian-property-fund"
            ),
        )

        self.assertEqual(
            request.portfolio_reference,
            "australian-property-fund",
        )

        self.assertEqual(
            request.output_audio_format,
            "wav",
        )

    def test_optional_portfolio_reference(self):
        request = VoiceQueryRequest(
            audio=make_audio(),
        )

        self.assertIsNone(
            request.portfolio_reference,
        )

    def test_portfolio_reference_trimmed(self):
        request = VoiceQueryRequest(
            audio=make_audio(),
            portfolio_reference="  Property Fund  ",
        )

        self.assertEqual(
            request.portfolio_reference,
            "Property Fund",
        )

    def test_blank_portfolio_reference_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceQueryRequest(
                audio=make_audio(),
                portfolio_reference="   ",
            )

    def test_oversized_portfolio_reference_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceQueryRequest(
                audio=make_audio(),
                portfolio_reference="x" * (
                    MAX_PORTFOLIO_REFERENCE_LENGTH + 1
                ),
            )

    def test_invalid_portfolio_reference_type(self):
        with self.assertRaises(ValidationError):
            VoiceQueryRequest(
                audio=make_audio(),
                portfolio_reference=12345,
            )

    def test_invalid_output_format_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceQueryRequest(
                audio=make_audio(),
                output_audio_format="exe",
            )

    def test_invalid_query_language_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceQueryRequest(
                audio=make_audio(),
                language="fr",
            )


# ---------------------------------------------------------
# Voice workflow consistency
# ---------------------------------------------------------

class TestVoiceQueryResponse(unittest.TestCase):

    def test_valid_transcription_failure(self):
        response = VoiceQueryResponse(
            status="TRANSCRIPTION_ERROR",
            human_review_required=True,
            error=make_error(),
        )

        self.assertIsNone(response.transcription)
        self.assertIsNone(response.assistant_response)
        self.assertIsNone(response.speech)

    def test_valid_assistant_failure(self):
        response = VoiceQueryResponse(
            status="ASSISTANT_ERROR",
            transcription=make_transcription(),
            human_review_required=True,
            error=make_error(),
        )

        self.assertIsNotNone(response.transcription)
        self.assertIsNone(response.speech)

    def test_valid_clarification_response(self):
        response = VoiceQueryResponse(
            status="CLARIFICATION_REQUIRED",
            transcription=make_transcription(),
            assistant_response=(
                make_clarification_response()
            ),
            clarification_required=True,
            human_review_required=True,
        )

        self.assertTrue(
            response.clarification_required,
        )

    def test_valid_spoken_clarification(self):
        response = VoiceQueryResponse(
            status="CLARIFICATION_REQUIRED",
            transcription=make_transcription(),
            assistant_response=(
                make_clarification_response()
            ),
            speech_text="Please identify your portfolio.",
            speech=make_speech(),
            clarification_required=True,
            human_review_required=True,
        )

        self.assertIsNotNone(response.speech)

    def test_valid_speech_failure_preserves_response(self):
        assistant_response = (
            make_clarification_response()
        )

        response = VoiceQueryResponse(
            status="SPEECH_ERROR",
            transcription=make_transcription(),
            assistant_response=assistant_response,
            speech_text=assistant_response.answer,
            clarification_required=True,
            human_review_required=True,
            error=make_error(),
        )

        self.assertIsNotNone(
            response.assistant_response,
        )

        self.assertIsNone(response.speech)

    def test_success_without_transcription_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceQueryResponse(
                status="SUCCESS",
            )

    def test_success_without_assistant_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceQueryResponse(
                status="SUCCESS",
                transcription=make_transcription(),
            )

    def test_failure_without_error_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceQueryResponse(
                status="TRANSCRIPTION_ERROR",
                human_review_required=True,
            )

    def test_failure_without_review_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceQueryResponse(
                status="TRANSCRIPTION_ERROR",
                human_review_required=False,
                error=make_error(),
            )

    def test_transcription_failure_with_text_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceQueryResponse(
                status="TRANSCRIPTION_ERROR",
                transcription=make_transcription(),
                human_review_required=True,
                error=make_error(),
            )

    def test_assistant_failure_without_transcription(self):
        with self.assertRaises(ValidationError):
            VoiceQueryResponse(
                status="ASSISTANT_ERROR",
                human_review_required=True,
                error=make_error(),
            )

    def test_failed_response_with_audio_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceQueryResponse(
                status="ASSISTANT_ERROR",
                transcription=make_transcription(),
                speech_text="Unexpected speech.",
                speech=make_speech(),
                human_review_required=True,
                error=make_error(),
            )

    def test_speech_without_text_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceQueryResponse(
                status="CLARIFICATION_REQUIRED",
                transcription=make_transcription(),
                assistant_response=(
                    make_clarification_response()
                ),
                speech=make_speech(),
                clarification_required=True,
                human_review_required=True,
            )

    def test_clarification_without_flag_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceQueryResponse(
                status="CLARIFICATION_REQUIRED",
                transcription=make_transcription(),
                assistant_response=(
                    make_clarification_response()
                ),
                clarification_required=False,
                human_review_required=True,
            )

    def test_clarification_without_assistant_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceQueryResponse(
                status="CLARIFICATION_REQUIRED",
                transcription=make_transcription(),
                clarification_required=True,
                human_review_required=True,
            )

    def test_assistant_without_transcription_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceQueryResponse(
                status="CLARIFICATION_REQUIRED",
                assistant_response=(
                    make_clarification_response()
                ),
                clarification_required=True,
                human_review_required=True,
            )

    def test_clarification_with_error_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceQueryResponse(
                status="CLARIFICATION_REQUIRED",
                transcription=make_transcription(),
                assistant_response=(
                    make_clarification_response()
                ),
                clarification_required=True,
                human_review_required=True,
                error=make_error(),
            )

    def test_speech_failure_without_upstream_results(self):
        with self.assertRaises(ValidationError):
            VoiceQueryResponse(
                status="SPEECH_ERROR",
                human_review_required=True,
                error=make_error(),
            )

    def test_invalid_workflow_status_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceQueryResponse(
                status="UNKNOWN_STATUS",
            )

    def test_human_review_cannot_be_suppressed(self):
        with self.assertRaisesRegex(
            ValidationError,
            "Financial human review cannot be suppressed",
        ):
            VoiceQueryResponse(
                status="CLARIFICATION_REQUIRED",
                transcription=make_transcription(),
                assistant_response=(
                    make_clarification_response()
                ),
                clarification_required=True,
                human_review_required=False,
            )

    def test_response_model_is_frozen(self):
        response = VoiceQueryResponse(
            status="TRANSCRIPTION_ERROR",
            human_review_required=True,
            error=make_error(),
        )

        with self.assertRaises(ValidationError):
            response.human_review_required = False

    def test_blank_response_speech_text_rejected(self):
        with self.assertRaises(ValidationError):
            VoiceQueryResponse(
                status="CLARIFICATION_REQUIRED",
                transcription=make_transcription(),
                assistant_response=(
                    make_clarification_response()
                ),
                speech_text="   ",
                clarification_required=True,
                human_review_required=True,
            )


if __name__ == "__main__":
    unittest.main()