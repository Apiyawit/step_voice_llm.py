import array
import io
import ipaddress
import os
import re
import shutil
import site
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import wave
from pathlib import Path

import httpx


THAI_STORY_VOICE = "th-TH-NiwatNeural"
THAI_STORY_RATE = "-32%"
THAI_STORY_PITCH = "+0Hz"
THAI_PIPER_LENGTH_SCALE = 1.42
THAI_STORY_PIPER_LENGTH_SCALE = 1.65
THAI_PIPER_NOISE_SCALE = 0.30
THAI_PIPER_NOISE_W_SCALE = 0.18
THAI_STORY_PIPER_NOISE_SCALE = 0.22
THAI_STORY_PIPER_NOISE_W_SCALE = 0.12
THAI_PIPER_SENTENCE_SILENCE = 0.28
THAI_PIPER_VOLUME = 0.72
THAI_STORY_PIPER_VOLUME = 0.68
THAI_PIPER_PITCH_SHIFT_SEMITONES = -1.8
THAI_PIPER_POST_GAIN = 1.10
THAI_PIPER_SOFT_CUTOFF_HZ = 5500
VOICE_STUDIO_MAX_CHARACTERS = 600
VOICE_STUDIO_PAUSE_MS = 60
VOICE_STUDIO_EDGE_FADE_MS = 5
VOICE_STUDIO_SPEED = 0.82
VOICE_STUDIO_EMOTION = "warm"
VOICE_STUDIO_WEIGHT = "own"
VOICE_STUDIO_TONE = 0
F5_TTS_TIMEOUT_SECONDS = 180

# --- ตั้งค่าเสียงโคลนจากไฟล์อ้างอิงภายนอก (F5-TTS) ---
CLONED_REF_AUDIO = os.getenv(
    "CLONED_REF_AUDIO",
    "",
).strip()
CLONED_REF_TEXT = os.getenv(
    "CLONED_REF_TEXT",
    "",
).strip()
CLONED_VOICE_SPEED = os.getenv(
    "CLONED_VOICE_SPEED",
    "0.82",
).strip()
CLONED_VOICE_PITCH_SHIFT_SEMITONES = float(
    os.getenv("CLONED_VOICE_PITCH_SHIFT_SEMITONES", "1.2").strip()
)
USE_CLONED_VOICE = os.getenv("USE_CLONED_VOICE", "1").strip().lower() not in {"0", "false", "no"}

_piper_voice = None
_piper_voice_path = None
_piper_voice_lock = threading.Lock()
_edge_tts_check_lock = threading.Lock()
_edge_tts_checked_at = 0.0
_edge_tts_is_available = False


def _find_f5_tts_cli() -> str | None:
    configured_cli = os.getenv("F5_TTS_CLI", "").strip()
    if configured_cli:
        return configured_cli if os.path.isfile(configured_cli) else None

    cli_path = shutil.which("f5-tts_infer-cli")
    if cli_path:
        return cli_path

    user_scripts = Path(site.getusersitepackages()).parent / "Scripts"
    for executable in ("f5-tts_infer-cli.exe", "f5-tts_infer-cli"):
        candidate = user_scripts / executable
        if candidate.is_file():
            return str(candidate)
    return None


def _find_ffmpeg_shared_bin() -> str | None:
    configured_bin = os.getenv("FFMPEG_SHARED_BIN", "").strip()
    if configured_bin and (Path(configured_bin) / "ffmpeg.exe").is_file():
        return configured_bin

    local_app_data = os.getenv("LOCALAPPDATA", "").strip()
    if not local_app_data:
        return None
    packages_dir = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
    for package_dir in packages_dir.glob("Gyan.FFmpeg.Shared_*"):
        for bin_dir in package_dir.glob("ffmpeg-*-full_build-shared/bin"):
            if (bin_dir / "ffmpeg.exe").is_file():
                return str(bin_dir)
    return None


def synthesize_cloned_voice_wav(text: str, language_code: str) -> bytes | None:
    """สร้างเสียงพูดภาษาไทยจากไฟล์อ้างอิงภายนอกด้วย F5-TTS"""
    if not USE_CLONED_VOICE or language_code != "th" or not text.strip():
        return None
    if not CLONED_REF_AUDIO or not os.path.exists(CLONED_REF_AUDIO):
        return None
    f5_tts_cli = _find_f5_tts_cli()
    if f5_tts_cli is None:
        print("[TTS] ไม่พบคำสั่ง f5-tts_infer-cli (ติดตั้งด้วย pip install f5-tts)")
        return None

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as out_file:
        out_path = out_file.name

    try:
        wrapper_path = Path(__file__).with_name("f5_tts_wrapper.py")
        command = [
            sys.executable,
            str(wrapper_path),
            "--ref_audio", CLONED_REF_AUDIO,
            "--ref_text", CLONED_REF_TEXT,
            "--gen_text", text,
            "--output_file", out_path,
            "--nfe_step", "16",
            "--speed", CLONED_VOICE_SPEED,
        ]
        process_env = os.environ.copy()
        ffmpeg_shared_bin = _find_ffmpeg_shared_bin()
        if ffmpeg_shared_bin:
            process_env["PATH"] = (
                ffmpeg_shared_bin
                + os.pathsep
                + process_env.get("PATH", "")
            )
        proc = subprocess.run(
            command,
            capture_output=True,
            check=False,
            env=process_env,
            timeout=F5_TTS_TIMEOUT_SECONDS,
        )
        if proc.returncode == 0 and wav_has_audio(out_path):
            _postprocess_wav(
                out_path,
                CLONED_VOICE_PITCH_SHIFT_SEMITONES,
                1.0,
            )
            print(f"[TTS] Using cloned voice from {CLONED_REF_AUDIO}")
            return Path(out_path).read_bytes()
        if proc.stderr:
            err = proc.stderr.decode(errors="replace").strip()
            print(f"[TTS] F5-TTS failed: {err}")
    except Exception as error:
        print(f"[TTS] F5-TTS error: {error}")
    finally:
        if os.path.exists(out_path):
            os.remove(out_path)
    return None


def _voice_studio_chunks(text: str) -> list[str]:
    remaining = text.strip()
    chunks = []
    while len(remaining) > VOICE_STUDIO_MAX_CHARACTERS:
        limit = VOICE_STUDIO_MAX_CHARACTERS
        boundary = max(
            (
                remaining.rfind(mark, 0, limit) + 1
                for mark in ".!?。！？\n"
            ),
            default=0,
        )
        if boundary < limit // 2:
            boundary = remaining.rfind(" ", 0, limit)
        if boundary <= 0:
            boundary = limit
        chunks.append(remaining[:boundary].strip())
        remaining = remaining[boundary:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


def _fade_pcm16_edges(audio: bytes, channels: int, frame_rate: int) -> bytes:
    samples = array.array("h")
    samples.frombytes(audio)
    if samples.itemsize != 2:
        raise ValueError("This platform does not support 16-bit PCM samples")
    if sys.byteorder != "little":
        samples.byteswap()

    frame_count = len(samples) // channels
    fade_frames = min(
        round(frame_rate * VOICE_STUDIO_EDGE_FADE_MS / 1000),
        frame_count // 2,
    )
    if fade_frames > 1:
        for frame in range(fade_frames):
            fade_in = frame / (fade_frames - 1)
            fade_out = 1 - fade_in
            for channel in range(channels):
                start = frame * channels + channel
                end = (frame_count - fade_frames + frame) * channels + channel
                samples[start] = round(samples[start] * fade_in)
                samples[end] = round(samples[end] * fade_out)

    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def _join_voice_studio_wavs(audio_segments: list[bytes]) -> bytes:
    output = io.BytesIO()
    params = None
    with wave.open(output, "wb") as joined:
        for index, audio in enumerate(audio_segments):
            with wave.open(io.BytesIO(audio), "rb") as segment:
                segment_params = segment.getparams()
                current_format = (
                    segment_params.nchannels,
                    segment_params.sampwidth,
                    segment_params.framerate,
                    segment_params.comptype,
                    segment_params.compname,
                )
                if segment_params.comptype != "NONE":
                    raise ValueError("Voice Studio returned a compressed WAV file")
                if params is None:
                    params = current_format
                    joined.setnchannels(segment_params.nchannels)
                    joined.setsampwidth(segment_params.sampwidth)
                    joined.setframerate(segment_params.framerate)
                    joined.setcomptype(segment_params.comptype, segment_params.compname)
                elif current_format != params:
                    raise ValueError("Voice Studio returned incompatible WAV formats")
                audio = segment.readframes(segment_params.nframes)
                if segment_params.sampwidth == 2:
                    audio = _fade_pcm16_edges(
                        audio,
                        segment_params.nchannels,
                        segment_params.framerate,
                    )
                joined.writeframes(audio)
                if index + 1 < len(audio_segments):
                    pause_frames = round(
                        segment_params.framerate * VOICE_STUDIO_PAUSE_MS / 1000
                    )
                    silence = b"\0" * (
                        pause_frames
                        * segment_params.nchannels
                        * segment_params.sampwidth
                    )
                    joined.writeframes(silence)
    return output.getvalue()


def synthesize_voice_studio_wav(text: str, language_code: str) -> bytes | None:
    """Use a cloned F5-TTS voice or a trained Voice Studio voice for Thai when configured.

    Set VOICE_STUDIO_URL, VOICE_STUDIO_KEY, and VOICE_STUDIO_VOICE_ID.
    ROBOT_TTS_PROVIDER=auto uses cloned voice then Voice Studio;
    "cloned" uses only the configured F5-TTS voice; "edge" disables it;
    "voice-studio" requires that configuration.
    """
    provider = os.getenv("ROBOT_TTS_PROVIDER", "auto").strip().lower()
    if provider not in {"auto", "cloned", "piper", "edge", "voice-studio"}:
        raise RuntimeError(
            "ROBOT_TTS_PROVIDER must be auto, cloned, piper, edge, or voice-studio."
        )
    if provider in {"piper", "edge"} or language_code != "th":
        return None
    if not text.strip():
        return None

    # 1. ลองใช้เสียงโคลนจากไฟล์ ref_voice.wav (download.mp3) ก่อน
    if provider in {"auto", "cloned"}:
        cloned_audio = synthesize_cloned_voice_wav(text, language_code)
        if cloned_audio is not None:
            return cloned_audio
    if provider == "cloned":
        return None

    base_url = os.getenv("VOICE_STUDIO_URL", "").strip()
    api_key = os.getenv("VOICE_STUDIO_KEY", "").strip()
    voice_id = os.getenv("VOICE_STUDIO_VOICE_ID", "").strip()
    configured = (bool(base_url), bool(api_key), bool(voice_id))
    if provider == "voice-studio" and not all(configured):
        raise RuntimeError(
            "Set VOICE_STUDIO_URL, VOICE_STUDIO_KEY, and VOICE_STUDIO_VOICE_ID."
        )
    if any(configured) and not all(configured):
        raise RuntimeError(
            "Voice Studio configuration is incomplete; set all three VOICE_STUDIO_* values."
        )
    if not all(configured):
        return None
    if not re.fullmatch(r"[0-9a-f]{12}", voice_id):
        raise ValueError("VOICE_STUDIO_VOICE_ID must be a 12-character lowercase hex ID.")

    parsed_url = urllib.parse.urlsplit(base_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
        raise ValueError("VOICE_STUDIO_URL must be an HTTP or HTTPS base URL.")
    if parsed_url.query or parsed_url.fragment:
        raise ValueError("VOICE_STUDIO_URL must not include a query or fragment.")
    is_loopback = parsed_url.hostname.lower() == "localhost"
    try:
        is_loopback = is_loopback or ipaddress.ip_address(parsed_url.hostname).is_loopback
    except ValueError:
        pass
    if parsed_url.scheme != "https" and not is_loopback:
        raise ValueError("Use HTTPS for a non-local Voice Studio URL.")

    endpoint = f"{base_url.rstrip('/')}/api/voices/{voice_id}/speak"
    segments = []
    try:
        with httpx.Client(timeout=120.0, follow_redirects=False) as client:
            voices_response = client.get(
                f"{base_url.rstrip('/')}/api/voices",
                params={"k": api_key},
            )
            if voices_response.status_code != 200:
                raise RuntimeError(
                    "Voice Studio could not verify the selected voice "
                    f"(HTTP {voices_response.status_code})."
                )
            try:
                voices = voices_response.json()
            except ValueError as error:
                raise RuntimeError(
                    "Voice Studio returned invalid voice metadata."
                ) from error
            selected_voice = next(
                (
                    voice
                    for voice in voices
                    if isinstance(voice, dict) and voice.get("id") == voice_id
                ),
                None,
            ) if isinstance(voices, list) else None
            if not selected_voice or selected_voice.get("sex") != "male":
                print(
                    "[TTS] Voice Studio voice is not marked male; "
                    "using the male Thai fallback voice."
                )
                return None

            for chunk in _voice_studio_chunks(text):
                response = client.post(
                    endpoint,
                    params={"k": api_key},
                    json={
                        "text": chunk,
                        "likeness": "half",
                        "speed": VOICE_STUDIO_SPEED,
                        "emotion": VOICE_STUDIO_EMOTION,
                        "weight": VOICE_STUDIO_WEIGHT,
                        "tone": VOICE_STUDIO_TONE,
                    },
                )
                if response.status_code != 200:
                    raise RuntimeError(
                        "Voice Studio rejected speech synthesis "
                        f"(HTTP {response.status_code}). Check its key, voice ID, "
                        "and trained voice."
                    )
                segments.append(response.content)
    except httpx.HTTPError:
        raise RuntimeError(
            "Could not reach Voice Studio. Check VOICE_STUDIO_URL and that the service is running."
        ) from None

    try:
        return _join_voice_studio_wavs(segments)
    except (EOFError, OSError, wave.Error, ValueError) as error:
        raise RuntimeError(f"Voice Studio returned invalid audio: {error}") from error


def edge_tts_available(timeout: float = 1.5, cache_seconds: float = 15.0) -> bool:
    global _edge_tts_checked_at, _edge_tts_is_available
    provider = os.getenv("ROBOT_TTS_PROVIDER", "auto").strip().lower()
    if provider in {"cloned", "piper"}:
        return False
    with _edge_tts_check_lock:
        now = time.monotonic()
        if _edge_tts_checked_at and now - _edge_tts_checked_at < cache_seconds:
            return _edge_tts_is_available

        try:
            connection = socket.create_connection(
                ("speech.platform.bing.com", 443),
                timeout=timeout,
            )
            with connection:
                with ssl.create_default_context().wrap_socket(
                    connection,
                    server_hostname="speech.platform.bing.com",
                ):
                    pass
            _edge_tts_is_available = True
        except (OSError, ssl.SSLError):
            _edge_tts_is_available = False
        _edge_tts_checked_at = time.monotonic()
        return _edge_tts_is_available


def wav_has_audio(wav_path: str) -> bool:
    try:
        with wave.open(wav_path, "rb") as wav_file:
            return wav_file.getnframes() > 0
    except (EOFError, OSError, wave.Error):
        return False


def _postprocess_wav(
    wav_path: str,
    pitch_shift_semitones: float,
    gain: float,
) -> None:
    import librosa
    import soundfile

    audio, sample_rate = librosa.load(wav_path, sr=None, mono=True)
    shifted = librosa.effects.pitch_shift(
        audio,
        sr=sample_rate,
        n_steps=pitch_shift_semitones,
    )
    shifted *= gain
    soundfile.write(
        wav_path,
        shifted.clip(-1.0, 1.0),
        sample_rate,
        subtype="PCM_16",
    )


def _postprocess_piper_wav(wav_path: str) -> None:
    _postprocess_wav(
        wav_path,
        THAI_PIPER_PITCH_SHIFT_SEMITONES,
        THAI_PIPER_POST_GAIN,
    )


def _match_reference_timbre(wav_path: str, reference_path: str) -> None:
    import librosa
    import numpy as np
    import soundfile
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import butter, sosfiltfilt

    if not reference_path or not os.path.exists(reference_path):
        return
    audio, sample_rate = librosa.load(wav_path, sr=22050, mono=True)
    reference, _ = librosa.load(reference_path, sr=22050, mono=True)
    if audio.size == 0 or reference.size == 0:
        return

    source_stft = librosa.stft(audio, n_fft=2048, hop_length=256)
    reference_stft = librosa.stft(reference, n_fft=2048, hop_length=256)
    source_magnitude = np.abs(source_stft)
    reference_magnitude = np.abs(reference_stft)
    source_envelope = gaussian_filter1d(
        source_magnitude.mean(axis=1),
        sigma=3.0,
    )
    reference_envelope = gaussian_filter1d(
        reference_magnitude.mean(axis=1),
        sigma=3.0,
    )
    ratio = reference_envelope / np.maximum(source_envelope, 1e-7)
    ratio = np.clip(ratio, 0.55, 1.80)
    matched = source_magnitude * ratio[:, np.newaxis]
    matched_stft = matched * np.exp(1j * np.angle(source_stft))
    matched_audio = librosa.istft(
        matched_stft,
        hop_length=256,
        length=audio.size,
    )
    soft_filter = butter(
        2,
        THAI_PIPER_SOFT_CUTOFF_HZ / (sample_rate / 2),
        btype="lowpass",
        output="sos",
    )
    matched_audio = sosfiltfilt(soft_filter, matched_audio)
    soundfile.write(
        wav_path,
        matched_audio.clip(-1.0, 1.0),
        sample_rate,
        subtype="PCM_16",
    )


def estimate_wav_timing(wav_path: str, text: str):
    try:
        with wave.open(wav_path, "rb") as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate() or 16000
            total_ms = int((frames / rate) * 1000)
    except (EOFError, OSError, wave.Error):
        total_ms = max(800, len(text) * 90)
    words = [word for word in text.split() if word] or [text]
    step_ms = max(120, total_ms // max(1, len(words)))
    timings = []
    current_ms = 0
    for word in words:
        duration_ms = min(step_ms, max(80, total_ms - current_ms))
        if duration_ms <= 0:
            break
        timings.append((current_ms, duration_ms, word))
        current_ms += duration_ms
    return timings


def synthesize_fallback_wav(
    text: str,
    wav_path: str,
    language_code: str,
    length_scale: float = THAI_PIPER_LENGTH_SCALE,
    noise_scale: float = THAI_PIPER_NOISE_SCALE,
    noise_w_scale: float = THAI_PIPER_NOISE_W_SCALE,
    volume: float = THAI_PIPER_VOLUME,
    match_reference_timbre: bool = True,
) -> bool:
    language_code = language_code.strip().lower().replace("_", "-")
    if language_code in ("thai", "thailand"):
        language_code = "th"
    else:
        language_code = language_code.split("-", maxsplit=1)[0]

    piper_model = (
        os.getenv("PIPER_MODEL_TH")
        if language_code == "th"
        else os.getenv("PIPER_MODEL_EN")
    ) or os.getenv("PIPER_MODEL_PATH")
    if not piper_model and language_code == "th":
        local_app_data = os.getenv("LOCALAPPDATA")
        local_data_dir = Path(
            local_app_data
            if local_app_data
            else Path.home() / ".local" / "share"
        )
        male_model = (
            local_data_dir
            / "step_voice_llm"
            / "voices"
            / "th_TH-mms_male-medium.onnx"
        )
        legacy_model = (
            local_data_dir
            / "step_voice_llm"
            / "voices"
            / "th_TH-tsync2-medium.onnx"
        )
        piper_model = str(male_model if male_model.is_file() else legacy_model)

    if piper_model and os.path.exists(piper_model):
        try:
            from piper_tts import PiperVoice
            from piper_tts.config import SynthesisConfig

            global _piper_voice, _piper_voice_path
            with _piper_voice_lock:
                if _piper_voice_path != piper_model:
                    _piper_voice = PiperVoice.load(piper_model)
                    _piper_voice_path = piper_model
                voice = _piper_voice
            with wave.open(wav_path, "wb") as wav_file:
                voice.synthesize_wav(
                    text,
                    wav_file,
                    syn_config=SynthesisConfig(
                        length_scale=length_scale,
                        noise_scale=noise_scale,
                        noise_w_scale=noise_w_scale,
                        sentence_silence=THAI_PIPER_SENTENCE_SILENCE,
                        volume=volume,
                    ),
                )
            _postprocess_piper_wav(wav_path)
            if match_reference_timbre:
                _match_reference_timbre(
                    wav_path,
                    os.getenv(
                        "CLONED_REF_AUDIO",
                        "",
                    ),
                )
            if wav_has_audio(wav_path):
                print(f"[TTS] Using Piper voice model: {Path(piper_model).name}")
                return True
            print("[TTS] Piper created an empty WAV file.")
        except ImportError:
            piper_bin = shutil.which("piper")
            if piper_bin:
                proc = subprocess.run(
                    [piper_bin, "--model", piper_model, "--output_file", wav_path],
                    input=text.encode("utf-8"),
                    capture_output=True,
                    check=False,
                )
                if proc.returncode == 0 and wav_has_audio(wav_path):
                    print(f"[TTS] Using Piper voice model: {Path(piper_model).name}")
                    return True
                if proc.stderr:
                    error_text = proc.stderr.decode(errors="replace").strip()
                    print(f"[TTS] Piper CLI failed: {error_text}")
        except Exception as error:
            print(f"[TTS] Piper failed: {error}")

    if language_code == "th":
        return False

    try:
        import pyttsx3

        engine = pyttsx3.init()
        engine.setProperty("rate", 135)
        engine.save_to_file(text, wav_path)
        engine.runAndWait()
        if wav_has_audio(wav_path):
            return True
        print("[TTS] pyttsx3 created an empty WAV file; no local voice is available.")
    except Exception as error:
        print(f"[TTS] pyttsx3 failed: {error}")
    return False


def prewarm_fallback_tts() -> None:
    """Warm the Thai Piper import and model in a background thread."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_file:
        wav_path = wav_file.name
    try:
        synthesize_fallback_wav("สวัสดีครับ", wav_path, "th")
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)
