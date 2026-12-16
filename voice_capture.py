#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
voice_capture.py — ElevenLabs capture voice for AirClick Pics.

Every time a photo is captured, the app speaks "You're captured!" in a
MALE voice (pre-made voice "George", verified from the ElevenLabs voice
list — never guessed from memory).

How it works
------------
* At app startup a background thread generates the phrase ONCE with the
  ElevenLabs SDK (model eleven_v4; falls back to eleven_multilingual_v2)
  and caches it next to the script:
      voice_youre_captured.wav  (pcm_44100 -> wrapped in a WAV container;
                                 generated when the plan allows raw PCM)
      voice_youre_captured.mp3  (default format, works on every plan)
  So each capture plays cached audio instantly — zero latency, and one
  API call per app lifetime instead of one per photo.
* API key loading (never hard-coded, never printed):
    1. ELEVENLABS_API_KEY (or ELEVEN_API_KEY) environment variable
    2. a .env file next to the script, or any folder above it, or ~/.env
       (this is what `npx -y @elevenlabs/cli@latest onboard init` creates)
  python-dotenv's load_dotenv() is called first, per the onboarding flow.
* If ElevenLabs is unavailable (no key / no network), the module falls
  back to an OFFLINE male voice (espeak-ng / espeak, or Windows SAPI on
  Windows) and finally to a simple synthesised chime — the app always
  has some audio feedback.
"""

import os
import re
import subprocess
import sys
import threading
import wave
from pathlib import Path

import numpy as np

# =============================================================================
# VOICE SETTINGS  (safe to edit)
# =============================================================================
VOICE_TEXT = "You're captured!"     # spoken on every capture
ENABLED = True                      # master switch (also --no-voice)

# Pre-made MALE voices (verified against the live voices list).
ELEVEN_VOICE_ID = "JBFqnCBsd6RMkjVDRZzb"      # George - warm storyteller
# Alternatives (all pre-made, male):
#   onwK4e9ZLuTAKqWW03F9   Daniel  - authoritative
#   IKne3meq5aSn9XLyUdCD   Charlie - deep, confident, energetic
#   CwhRBWXzGAHq8TQ4Fs17   Roger   - laid-back, resonant

ELEVEN_MODELS = ("eleven_v4", "eleven_multilingual_v2")  # first that works wins
CHIME_SAMPLE_RATE = 44100

# Playback commands per audio type (tried in order, per file type).
_PLAYERS_WAV = [
    ["aplay", "-q"], ["paplay"], ["ffplay", "-nodisp", "-autoexit", "-loglevel",
                                "quiet"], ["afplay"],
]
_PLAYERS_MP3 = [
    ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"], ["mpg123", "-q"],
    ["cvlc", "--play-and-exit", "--quiet"], ["afplay"],
]

# -----------------------------------------------------------------------------
# Runtime state
# -----------------------------------------------------------------------------
_dir = Path.cwd()
_status = "starting"        # starting -> elevenlabs / offline / chime
_lock = threading.Lock()
_cache: Path | None = None          # ElevenLabs cached audio (wav or mp3)
_offline_wav: Path | None = None    # offline TTS wav (espeak / SAPI)
_chime: Path | None = None          # synthesised chime (always available)


def current_status() -> str:
    """'starting', 'elevenlabs', 'offline' or 'chime'."""
    return _status


def cache_path():
    return _cache


def wait_ready(timeout: float = 120.0) -> str:
    """Block until generation finished (used by tests); returns the status."""
    import time
    deadline = time.time() + timeout
    while _status == "starting" and time.time() < deadline:
        time.sleep(0.2)
    return _status


# =============================================================================
# API KEY RESOLUTION  (never printed, never hard-coded)
# =============================================================================
def _parse_env_key(env_file: Path):
    """Pull ELEVENLABS_API_KEY / ELEVEN_API_KEY out of a .env file."""
    try:
        text = env_file.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    m = re.search(
        r"^\s*(?:export\s+)?(?:ELEVENLABS_API_KEY|ELEVEN_API_KEY)"
        r"\s*=\s*[\"']?([^\n#\"']+)[\"']?\s*$",
        text, re.MULTILINE)
    return m.group(1).strip() if m else None


def resolve_api_key():
    """Key from env var, then .env files near the script / CWD / home."""
    from dotenv import load_dotenv
    load_dotenv()  # standard dotenv discovery from the launch directory
    key = (os.environ.get("ELEVENLABS_API_KEY")
           or os.environ.get("ELEVEN_API_KEY"))
    if key:
        return key.strip()

    seen = set()
    roots = [Path(__file__).resolve().parent, Path.cwd(), Path.home()]
    for root in roots:
        p = root
        for _ in range(4):                       # walk up a few levels
            if p in seen:
                break
            seen.add(p)
            env_file = p / ".env"
            if env_file.is_file():
                key = _parse_env_key(env_file)
                if key:
                    return key
            p = p.parent
    return None


# =============================================================================
# AUDIO GENERATION
# =============================================================================
def _wrap_pcm_as_wav(pcm_bytes: bytes, path: Path, sample_rate: int = 44100,
                     channels: int = 1, sampwidth: int = 2) -> Path | None:
    """Wrap raw little-endian PCM (pcm_44100) into a proper WAV container."""
    try:
        with wave.open(str(path), "wb") as w:
            w.setnchannels(channels)
            w.setsampwidth(sampwidth)
            w.setframerate(sample_rate)
            w.writeframes(pcm_bytes)
        return path
    except (OSError, wave.Error):
        return None


def _generate_elevenlabs(key: str, out_dir: Path) -> Path | None:
    """Generate the phrase via the ElevenLabs SDK; cache and return the file.

    Tries pcm_44100 first (paid plans; becomes a universal .wav), then the
    default mp3 format (works on every plan). Falls back through the model
    list. Returns None on any failure."""
    from elevenlabs import ElevenLabs      # imported lazily (fast app start)
    client = ElevenLabs(api_key=key)

    for fmt, ext in (("pcm_44100", "wav"), ("mp3_44100_128", "mp3")):
        for model in ELEVEN_MODELS:
            target = out_dir / f"voice_youre_captured.{ext}"
            try:
                audio = client.text_to_speech.convert(
                    text=VOICE_TEXT,
                    voice_id=ELEVEN_VOICE_ID,
                    model_id=model,
                    output_format=fmt,
                )
                data = b"".join(audio)
                if len(data) < 500:
                    continue
                if ext == "wav":
                    wav = _wrap_pcm_as_wav(data, target.with_suffix(".tmp.wav"))
                    if wav is None:
                        continue
                    wav.rename(target)          # atomic-ish finish
                else:
                    tmp = target.with_suffix(".tmp.mp3")
                    tmp.write_bytes(data)
                    tmp.rename(target)
                print(f"  voice: ElevenLabs '{model}' cached -> {target.name} "
                      f"({target.stat().st_size // 1024} KB)")
                return target
            except Exception as exc:
                msg = str(exc)
                msg = "API error (check key/plan)" if "ApiError" in type(
                    exc).__name__ else msg[:120]
                print(f"  voice: {fmt}/{model} unavailable ({msg})")
    return None


def _generate_offline(out_dir: Path) -> Path | None:
    """Offline male voice: espeak-ng/espeak (Linux/mac) or SAPI (Windows)."""
    out = out_dir / "voice_offline.wav"
    tmp = out_dir / "voice_offline.tmp.wav"
    try:
        if sys.platform.startswith("win"):
            ps = ("Add-Type -AssemblyName System.Speech;"
                  "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
                  f"$s.SetOutputToWaveFile('{tmp}');"
                  f"$s.Speak('{VOICE_TEXT.replace(chr(39), chr(39) * 2)}');"
                  "$s.Dispose()")
            subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                           capture_output=True, timeout=30)
        else:
            for binname, variant in (("espeak-ng", "en-us+m3"),
                                     ("espeak", "en-us+m3"),
                                     ("espeak-ng", None), ("espeak", None)):
                if not _which(binname):
                    continue
                cmd = [binname, "-p", "30", "-s", "140"]
                if variant:
                    cmd += ["-v", variant]
                cmd += ["-w", str(tmp), VOICE_TEXT]
                subprocess.run(cmd, capture_output=True, timeout=30)
                if tmp.exists() and tmp.stat().st_size > 1000:
                    break
                tmp.unlink(missing_ok=True)
        if tmp.exists() and tmp.stat().st_size > 1000:
            tmp.rename(out)
            print(f"  voice: offline male voice cached -> {out.name}")
            return out
    except Exception as exc:
        print(f"  voice: offline TTS failed ({exc})")
    tmp.unlink(missing_ok=True)
    return None


def _synth_chime(path: Path) -> Path:
    """Simple two-note chime so there is always SOME audio feedback."""
    sr = CHIME_SAMPLE_RATE
    notes = [(880.0, 0.14), (1174.7, 0.22)]       # A5 -> D6 "ding-ding"
    pieces = []
    for freq, dur in notes:
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        tone = 0.55 * np.sin(2 * np.pi * freq * t)
        fade = min(0.03, dur / 4)                 # click-free edges
        n = int(sr * fade)
        env = np.ones_like(tone)
        if n > 0:
            env[:n] = np.linspace(0.0, 1.0, n)
            env[-n:] = np.linspace(1.0, 0.0, n)
        pieces.append(tone * env)
        pieces.append(np.zeros(int(sr * 0.05)))   # tiny gap
    audio = np.concatenate(pieces)
    pcm = (audio * 32000).astype(np.int16).tobytes()
    _wrap_pcm_as_wav(pcm, path, sample_rate=sr)
    return path


def _which(binname: str):
    from shutil import which
    return which(binname)


# =============================================================================
# PLAYBACK (non-blocking; never raises into the video loop)
# =============================================================================
def _spawn(cmd):
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL)


def _play_file(path: Path) -> bool:
    """Play a wav/mp3 with whatever player exists. True if launched."""
    ext = path.suffix.lower()
    players = _PLAYERS_WAV if ext == ".wav" else _PLAYERS_MP3
    for player in players:
        if _which(player[0]):
            _spawn(player + [str(path)])
            return True
    if ext == ".wav" and sys.platform.startswith("win"):
        try:
            import winsound
            winsound.PlaySound(str(path), winsound.SND_FILENAME
                               | winsound.SND_ASYNC)
            return True
        except Exception:
            pass
    return False


def play_capture() -> None:
    """Speak on capture: ElevenLabs cache -> offline voice -> chime."""
    if not ENABLED:
        return
    try:
        if _cache is not None and _cache.exists() and _play_file(_cache):
            return
        if _offline_wav is not None and _offline_wav.exists() \
                and _play_file(_offline_wav):
            return
        if _chime is not None and _chime.exists():
            _play_file(_chime)
    except Exception as exc:                       # never break the video loop
        print(f"  voice: playback skipped ({exc})")


# =============================================================================
# STARTUP
# =============================================================================
def _prepare() -> None:
    global _status, _cache, _offline_wav, _chime
    with _lock:
        try:
            _dir.mkdir(parents=True, exist_ok=True)
            chime = _dir / "voice_chime.wav"
            if not (chime.exists() and chime.stat().st_size > 500):
                _synth_chime(chime)
            _chime = chime

            # Check for existing cached "you're captured" files first
            for ext in ("mp3", "wav"):
                cached = _dir / f"voice_youre_captured.{ext}"
                if cached.exists() and cached.stat().st_size > 1000:
                    _cache = cached
                    _status = "elevenlabs"
                    print(f"  voice: using cached file -> {cached.name}")
                    return

            key = resolve_api_key()
            if key:
                print(f"  voice: ElevenLabs key loaded (••••{key[-4:]})")
                _cache = _generate_elevenlabs(key, _dir)
                if _cache is not None:
                    _status = "elevenlabs"
                    return
            else:
                print("  voice: no ElevenLabs key found - offline mode "
                      "(set up with: npx -y @elevenlabs/cli@latest onboard "
                      "init, or ELEVENLABS_API_KEY)")
            _offline_wav = _generate_offline(_dir)
            _status = "offline" if _offline_wav is not None else "chime"
        except Exception as exc:
            print(f"  voice: init problem ({exc}) - chime only")
            _status = "chime"


def startup(save_dir, enabled: bool = True) -> None:
    """Kick off voice preparation in a background thread (non-blocking)."""
    global ENABLED, _dir
    ENABLED = enabled
    _dir = Path(save_dir)
    if not ENABLED:
        _status = "chime"
        return
    threading.Thread(target=_prepare, name="airclick-voice", daemon=True).start()
