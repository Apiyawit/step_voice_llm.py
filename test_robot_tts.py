import io
import os
import statistics
import tempfile
import unittest
import wave
from array import array
from unittest.mock import patch

import robot_tts


def make_tone_wav(frequency=220.0, frame_count=22050):
    import math

    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        samples = array(
            "h",
            (
                round(12000 * math.sin(2 * math.pi * frequency * i / 22050))
                for i in range(frame_count)
            ),
        )
        wav_file.writeframes(samples.tobytes())
    return output.getvalue()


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

    def test_cloned_provider_never_uses_voice_studio_or_edge(self):
        with patch.dict(os.environ, {"ROBOT_TTS_PROVIDER": "cloned"}, clear=True):
            with patch.object(
                robot_tts,
                "synthesize_cloned_voice_wav",
                return_value=b"cloned-wav",
            ) as cloned:
                result = robot_tts.synthesize_voice_studio_wav("สวัสดี", "th")
                edge_available = robot_tts.edge_tts_available()

        self.assertEqual(result, b"cloned-wav")
        cloned.assert_called_once_with("สวัสดี", "th")
        self.assertFalse(edge_available)

    def test_piper_provider_skips_cloned_synthesis(self):
        with patch.dict(os.environ, {"ROBOT_TTS_PROVIDER": "piper"}, clear=True):
            with patch.object(
                robot_tts,
                "synthesize_cloned_voice_wav",
            ) as cloned:
                result = robot_tts.synthesize_voice_studio_wav("สวัสดี", "th")
                edge_available = robot_tts.edge_tts_available()

        self.assertIsNone(result)
        cloned.assert_not_called()
        self.assertFalse(edge_available)

    def test_f5_timeout_is_bounded_for_robot_startup(self):
        self.assertLessEqual(robot_tts.F5_TTS_TIMEOUT_SECONDS, 180)

    def test_piper_uses_soft_male_voice_profile(self):
        captured = []

        class FakeVoice:
            def synthesize_wav(self, text, wav_file, syn_config):
                captured.append(syn_config)
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(22050)
                wav_file.writeframes(b"\0\0" * 22050)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_file:
            wav_path = wav_file.name
        try:
            with patch.dict(
                os.environ,
                {"LOCALAPPDATA": r"C:\Users\Apiya\AppData\Local"},
                clear=True,
            ):
                with patch.object(robot_tts.Path, "is_file", return_value=True):
                    with patch.object(robot_tts, "_piper_voice", None):
                        with patch.object(robot_tts, "_piper_voice_path", None):
                            with patch(
                                "piper_tts.PiperVoice.load",
                                return_value=FakeVoice(),
                            ) as load_model:
                                result = robot_tts.synthesize_fallback_wav(
                                    "สวัสดีครับ",
                                    wav_path,
                                    "th",
                                )
                                story_result = robot_tts.synthesize_fallback_wav(
                                    "สวัสดีครับ",
                                    wav_path,
                                    "th",
                                    length_scale=robot_tts.THAI_STORY_PIPER_LENGTH_SCALE,
                                    noise_scale=robot_tts.THAI_STORY_PIPER_NOISE_SCALE,
                                    noise_w_scale=robot_tts.THAI_STORY_PIPER_NOISE_W_SCALE,
                                    volume=robot_tts.THAI_STORY_PIPER_VOLUME,
                                    match_reference_timbre=False,
                                )
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)

        self.assertTrue(result)
        self.assertTrue(story_result)
        config = captured[0]
        self.assertEqual(config.length_scale, 1.42)
        self.assertEqual(config.noise_scale, 0.30)
        self.assertEqual(config.noise_w_scale, 0.18)
        self.assertEqual(config.sentence_silence, 0.28)
        self.assertEqual(config.volume, 0.72)
        self.assertTrue(
            load_model.call_args.args[0].endswith(
                "th_TH-mms_male-medium.onnx"
            )
        )
        self.assertEqual(captured[1].length_scale, 1.65)
        self.assertEqual(captured[1].noise_scale, 0.22)
        self.assertEqual(captured[1].noise_w_scale, 0.12)
        self.assertEqual(captured[1].volume, 0.68)

    def test_piper_postprocess_lowers_pitch(self):
        import librosa

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_file:
            wav_path = wav_file.name
            wav_file.write(make_tone_wav())
        try:
            before, sample_rate = librosa.load(wav_path, sr=None, mono=True)
            robot_tts._postprocess_piper_wav(wav_path)
            after, _ = librosa.load(wav_path, sr=None, mono=True)
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)

        before_pitch = statistics.median(librosa.yin(before, fmin=70, fmax=300))
        after_pitch = statistics.median(librosa.yin(after, fmin=70, fmax=300))
        self.assertLess(after_pitch, before_pitch)

    def test_reference_timbre_match_softens_high_frequencies(self):
        import librosa

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as source_file:
            source_path = source_file.name
            source_file.write(make_tone_wav(frequency=8000))
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as ref_file:
            ref_path = ref_file.name
            ref_file.write(make_tone_wav(frequency=220))
        try:
            before, sample_rate = librosa.load(source_path, sr=22050, mono=True)
            robot_tts._match_reference_timbre(source_path, ref_path)
            after, _ = librosa.load(source_path, sr=22050, mono=True)
        finally:
            for path in (source_path, ref_path):
                if os.path.exists(path):
                    os.remove(path)

        before_peak = float(abs(before).max())
        after_peak = float(abs(after).max())
        self.assertLess(after_peak, before_peak)

    def test_cloned_postprocess_raises_pitch(self):
        import librosa

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_file:
            wav_path = wav_file.name
            wav_file.write(make_tone_wav())
        try:
            before, _ = librosa.load(wav_path, sr=None, mono=True)
            robot_tts._postprocess_wav(wav_path, 1.2, 1.0)
            after, _ = librosa.load(wav_path, sr=None, mono=True)
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)

        before_pitch = statistics.median(librosa.yin(before, fmin=70, fmax=300))
        after_pitch = statistics.median(librosa.yin(after, fmin=70, fmax=300))
        self.assertGreater(after_pitch, before_pitch)

    def test_cloned_voice_uses_soft_speed_and_tal_reference(self):
        class FakeProcess:
            returncode = 0
            stderr = b""

        settings = {
            "USE_CLONED_VOICE": True,
            "CLONED_REF_AUDIO": r"C:\step_voice_llm.py\voice_training\youtube_reference_10_22.wav",
            "CLONED_REF_TEXT": "เรื่องผิดหวัง เรื่องที่ยังแก้ไข่ไม่ได้",
            "CLONED_VOICE_SPEED": "0.82",
        }
        with patch.object(robot_tts, "USE_CLONED_VOICE", settings["USE_CLONED_VOICE"]):
            with patch.object(robot_tts, "CLONED_REF_AUDIO", settings["CLONED_REF_AUDIO"]):
                with patch.object(robot_tts, "CLONED_REF_TEXT", settings["CLONED_REF_TEXT"]):
                    with patch.object(robot_tts, "CLONED_VOICE_SPEED", settings["CLONED_VOICE_SPEED"]):
                        with patch.object(robot_tts, "_find_f5_tts_cli", return_value="f5-tts"):
                            with patch.object(robot_tts.os.path, "exists", return_value=True):
                                with patch.object(robot_tts.os, "remove"):
                                    with patch.object(robot_tts, "wav_has_audio", return_value=True):
                                        with patch.object(robot_tts, "_postprocess_wav"):
                                            with patch.object(robot_tts.Path, "read_bytes", return_value=b"wav"):
                                                with patch.object(
                                                    robot_tts.subprocess,
                                                    "run",
                                                    return_value=FakeProcess(),
                                                ) as run:
                                                    result = robot_tts.synthesize_cloned_voice_wav(
                                                        "สวัสดีครับ",
                                                        "th",
                                                    )

        self.assertEqual(result, b"wav")
        command = run.call_args.args[0]
        self.assertEqual(
            command[command.index("--ref_audio") + 1],
            settings["CLONED_REF_AUDIO"],
        )
        self.assertEqual(
            command[command.index("--ref_text") + 1],
            settings["CLONED_REF_TEXT"],
        )
        self.assertEqual(command[command.index("--speed") + 1], "0.82")
        self.assertEqual(command[command.index("--nfe_step") + 1], "16")
        self.assertTrue(command[1].endswith("f5_tts_wrapper.py"))


if __name__ == "__main__":
    unittest.main()
