import io
import os
import unittest
import wave
from array import array
from unittest.mock import patch

import robot_tts


def make_wav(frame_count=160):
    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\0\0" * frame_count)
    return output.getvalue()


def make_loud_wav(frame_count=1000, value=12000):
    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(array("h", [value] * frame_count).tobytes())
    return output.getvalue()


class VoiceStudioTtsTests(unittest.TestCase):
    def test_voice_studio_sends_half_likeness_and_returns_wav(self):
        audio = make_wav()

        class FakeResponse:
            status_code = 200
            content = audio

            def json(self):
                return [{"id": "012345abcdef", "sex": "male"}]

        class FakeClient:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def get(self, url, *, params):
                self.metadata_request = (url, params)
                return FakeResponse()

            def post(self, url, *, params, json):
                self.request = (url, params, json)
                return FakeResponse()

        client = FakeClient()
        settings = {
            "VOICE_STUDIO_URL": "http://localhost:18300",
            "VOICE_STUDIO_KEY": "test-key",
            "VOICE_STUDIO_VOICE_ID": "012345abcdef",
        }
        with patch.dict(os.environ, settings, clear=True):
            with patch.object(robot_tts.httpx, "Client", return_value=client):
                result = robot_tts.synthesize_voice_studio_wav("สวัสดีครับ", "th")

        assert result is not None
        self.assertEqual(
            client.request,
            (
                "http://localhost:18300/api/voices/012345abcdef/speak",
                {"k": "test-key"},
                {
                    "text": "สวัสดีครับ",
                    "likeness": "half",
                    "speed": robot_tts.VOICE_STUDIO_SPEED,
                    "emotion": robot_tts.VOICE_STUDIO_EMOTION,
                    "weight": robot_tts.VOICE_STUDIO_WEIGHT,
                    "tone": robot_tts.VOICE_STUDIO_TONE,
                },
            ),
        )
        with wave.open(io.BytesIO(result), "rb") as wav_file:
            self.assertEqual(wav_file.getnframes(), 160)

    def test_voice_studio_does_not_use_voice_not_marked_male(self):
        audio = make_wav()

        class FakeResponse:
            status_code = 200
            content = audio

            def json(self):
                return [{"id": "012345abcdef", "sex": "female"}]

        class FakeClient:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def get(self, url, *, params):
                if (
                    url != "http://localhost:18300/api/voices"
                    or params != {"k": "test-key"}
                ):
                    raise AssertionError("Voice metadata must be checked with the configured key")
                return FakeResponse()

            def post(self, url, *, params, json):
                raise AssertionError(
                    f"Female Voice Studio voices must not be synthesized: "
                    f"{url} {params} {json}"
                )

        settings = {
            "VOICE_STUDIO_URL": "http://localhost:18300",
            "VOICE_STUDIO_KEY": "test-key",
            "VOICE_STUDIO_VOICE_ID": "012345abcdef",
        }
        with patch.dict(os.environ, settings, clear=True):
            with patch.object(robot_tts.httpx, "Client", return_value=FakeClient()):
                result = robot_tts.synthesize_voice_studio_wav("สวัสดีครับ", "th")

        self.assertIsNone(result)

    def test_long_text_is_split_to_studio_limit_and_joined_with_pause(self):
        audio = make_wav()
        requests = []

        class FakeResponse:
            status_code = 200
            content = audio

            def json(self):
                return [{"id": "012345abcdef", "sex": "male"}]

        class FakeClient:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def get(self, url, *, params):
                if (
                    url != "http://localhost:18300/api/voices"
                    or params != {"k": "test-key"}
                ):
                    raise AssertionError("Voice metadata must be checked with the configured key")
                return FakeResponse()

            def post(self, url, *, params, json):
                requests.append((url, params, json["text"]))
                return FakeResponse()

        text = "สวัสดีครับ. " * 120
        settings = {
            "VOICE_STUDIO_URL": "http://localhost:18300",
            "VOICE_STUDIO_KEY": "test-key",
            "VOICE_STUDIO_VOICE_ID": "012345abcdef",
        }
        with patch.dict(os.environ, settings, clear=True):
            with patch.object(robot_tts.httpx, "Client", return_value=FakeClient()):
                result = robot_tts.synthesize_voice_studio_wav(text, "th")

        self.assertGreater(len(requests), 1)
        chunks = [text for _, _, text in requests]
        self.assertTrue(
            all(
                len(chunk) <= robot_tts.VOICE_STUDIO_MAX_CHARACTERS
                for chunk in chunks
            )
        )
        self.assertTrue(
            all(
                url == "http://localhost:18300/api/voices/012345abcdef/speak"
                and params == {"k": "test-key"}
                for url, params, _ in requests
            )
        )
        assert result is not None
        with wave.open(io.BytesIO(result), "rb") as wav_file:
            expected_frames = (
                160 * len(requests)
                + round(16000 * robot_tts.VOICE_STUDIO_PAUSE_MS / 1000)
                * (len(requests) - 1)
            )
            self.assertEqual(wav_file.getnframes(), expected_frames)

    def test_join_fades_chunk_edges_to_prevent_clicks(self):
        result = robot_tts._join_voice_studio_wavs(
            [make_loud_wav(), make_loud_wav(value=-12000)]
        )
        with wave.open(io.BytesIO(result), "rb") as wav_file:
            samples = array("h")
            samples.frombytes(wav_file.readframes(wav_file.getnframes()))

        fade_frames = round(
            16000 * robot_tts.VOICE_STUDIO_EDGE_FADE_MS / 1000
        )
        self.assertEqual(samples[0], 0)
        self.assertEqual(samples[1000 - 1], 0)
        second_start = 1000 + round(16000 * robot_tts.VOICE_STUDIO_PAUSE_MS / 1000)
        self.assertEqual(samples[second_start], 0)
        self.assertEqual(samples[second_start + 1000 - 1], 0)
        self.assertNotEqual(samples[fade_frames], 0)

    def test_explicit_voice_studio_requires_connection_settings(self):
        with patch.dict(os.environ, {"ROBOT_TTS_PROVIDER": "voice-studio"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "VOICE_STUDIO_URL"):
                robot_tts.synthesize_voice_studio_wav("สวัสดี", "th")


if __name__ == "__main__":
    unittest.main()
