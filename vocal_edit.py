import json
from dataclasses import dataclass, replace
from uuid import uuid4

import librosa
import numpy as np
from librosa.util.exceptions import LibrosaError

from audio_export import AUDIO_FORMATS, DEFAULT_AUDIO_FORMAT


format_options = "".join(
    f"<option{' selected' if name == DEFAULT_AUDIO_FORMAT else ''}>{name}</option>"
    for name in AUDIO_FORMATS
)

VOCAL_EDITOR = f"""
<section class="vocal-editor" aria-label="Line up the vocals">
    <h3>Line up the vocals</h3>
    <p>Drag the vocal waveform to move it. Click either waveform to choose what to loop.</p>
    <div class="vocal-lanes">
        <div><strong>Backing track</strong><canvas data-wave="backing" aria-label="Backing track waveform"></canvas></div>
        <div><strong>Vocals</strong><canvas data-wave="vocal" aria-label="Vocal waveform"></canvas></div>
    </div>
    <div class="vocal-transport">
        <button type="button" data-action="play">Play loop</button>
        <label>Loop start (s) <input data-field="loopStart" type="number" min="0" step="0.1" value="0"></label>
        <label>Length <select data-field="loopLength"><option>2</option><option selected>4</option><option>8</option></select> s</label>
    </div>
    <div class="vocal-transport">
        <button type="button" data-action="earlier">Earlier · 25 ms</button>
        <button type="button" data-action="later">Later · 25 ms</button>
        <label>Shift (ms) <input data-field="shift" type="number" step="25" value="0"></label>
    </div>
    <div class="vocal-transport">
        <label>Backing track level <input data-field="backingLevel" type="range" min="0" max="200" value="100">
            <output data-display="backingLevel">100%</output>
        </label>
        <label class="vocal-level">Vocal level <input data-field="level" type="range" min="0" max="200" value="100">
            <output data-display="level">100%</output>
        </label>
    </div>
    <div class="vocal-transport">
        <label>Change vocal key (semitones) <input data-field="key" type="number" min="-12" max="12" step="1" value="0"></label>
        <button type="button" data-action="apply">Apply vocal key</button>
    </div>
    <div class="vocal-transport">
        <button type="button" data-action="run">Run adjusted mix</button>
        <label>Format <select data-field="format">{format_options}</select></label>
        <button type="button" data-action="download">Download adjusted mix</button>
    </div>
    <div class="adjusted-mix" data-adjusted-result hidden>
        <h4>Adjusted mix</h4>
        <audio controls preload="metadata" aria-label="Adjusted mix"></audio>
        <p data-preview-stale hidden>Run adjusted mix to hear your latest changes.</p>
    </div>
    <p class="vocal-feedback" role="status"></p>
</section>
"""


@dataclass(frozen=True)
class VocalEditSession:
    uid: str
    backing: np.ndarray
    vocal: np.ndarray
    sample_rate: int
    offset: int
    key: int = 0
    adjusted_vocal: np.ndarray | None = None
    export_settings: tuple[int, float, float, int] | None = None
    export_wav: bytes | None = None


def preview_audio(samples, sample_rate):
    """Encode without per-stem loudness normalization."""
    scale = max(1.0, float(np.max(np.abs(samples))))
    pcm = np.round(samples * (32767 / scale)).astype(np.int16)
    return (sample_rate, pcm), scale


def make_edit_session(backing, vocal, sample_rate, offset):
    session = VocalEditSession(uuid4().hex, backing, vocal, sample_rate, offset)
    backing_preview, backing_scale = preview_audio(backing, sample_rate)
    vocal_preview, vocal_scale = preview_audio(vocal, sample_rate)
    info = json.dumps({"session": session.uid, "sampleRate": sample_rate, "offset": offset / sample_rate,
                       "backingScale": backing_scale, "vocalScale": vocal_scale})
    return session, backing_preview, vocal_preview, info


def tune_vocal(session, semitones):
    """Change the pitch of the prepared vocal while preserving its duration."""
    if not np.isfinite(semitones) or not -12 <= semitones <= 12:
        raise ValueError("Choose a vocal key change between −12 and +12 semitones.")
    if semitones:
        return librosa.effects.pitch_shift(session.vocal.T, sr=session.sample_rate, n_steps=semitones).T
    return session.vocal


def transform_preview(request, session):
    """Return a new vocal preview without rerunning separation."""
    payload = {}
    try:
        payload = json.loads(request)
        if not isinstance(payload, dict):
            raise ValueError("The vocal edit could not be read.")
        if session is None or payload.get("session") != session.uid:
            raise ValueError("Blend the tracks again to adjust this vocal.")
        key = payload["key"]
        voice = tune_vocal(session, key)
        audio, scale = preview_audio(voice, session.sample_rate)
        updated = replace(session, key=key, adjusted_vocal=voice, export_settings=None, export_wav=None)
        return audio, json.dumps({"session": session.uid, "request": payload.get("request"),
                                  "scale": scale, "key": key}), updated
    except (ValueError, TypeError, KeyError, OverflowError, LibrosaError) as error:
        payload = payload if isinstance(payload, dict) else {}
        return None, json.dumps({"session": payload.get("session"), "request": payload.get("request"),
                                 "error": str(error)}), session
