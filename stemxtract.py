import gradio as gr
import torch
import torchaudio
import numpy as np
import os
import time
import traceback
import soundfile as sf
import torch.nn.functional as F
import matplotlib.pyplot as plt
from demucs import pretrained
from demucs import apply
import uuid
import librosa
import shutil  # Added, used for file operations like copying
import platform
import tempfile
import yt_dlp
import json
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from audio_export import AUDIO_FORMATS, DEFAULT_AUDIO_FORMAT, VIDEO_EXTENSIONS, export_audio, extract_video_audio
from stable_uploads import upload_app_kwargs
from vocal_edit import VOCAL_EDITOR, make_edit_session, transform_preview
from typing import List, Dict, Tuple, Optional, Union

# Pedalboard Check
try:
    from pedalboard import (
        Pedalboard, Compressor, Reverb, Gain, LowpassFilter,
        Distortion, Delay, Phaser, HighShelfFilter,
        LowShelfFilter,
    )
    from pedalboard.io import AudioFile
    PEDALBOARD_AVAILABLE = True
    print("Pedalboard library found.")
except ImportError as e:
    PEDALBOARD_AVAILABLE = False
    print(f"ImportError occurred: {str(e)}")
    class Pedalboard: pass
    class AudioFile: pass
    class Compressor: pass
    class Reverb: pass
    class Gain: pass
    class LowpassFilter: pass
    class Distortion: pass
    class Delay: pass
    class Phaser: pass
    class HighShelfFilter: pass
    class LowShelfFilter: pass
    print("Warning: Pedalboard library not found. Effects will be disabled. Install with: pip install pedalboard")

# Update librosa import for tempo
from librosa.feature.rhythm import tempo as librosa_tempo

# Constants
MODELS = ["htdemucs", "mdx", "mdx_extra"]
if find_spec("diffq") is not None:
    MODELS.append("mdx_q")
OUTPUT_DIR = "output"
SAMPLE_RATE = 44100
STEM_NAMES = ["drums", "bass", "other", "vocals"]

# Color schemes
PRIMARY_COLOR = "#FF3860"
SECONDARY_COLOR = "#3273DC"
ACCENT_COLOR = "#23D160"
DARK_COLOR = "#363636"
LIGHT_COLOR = "#F5F5F5"

# Utility Functions (unchanged except for get_unique_filename)
def get_unique_filename(base_name, folder, ext=".wav"):
    if not os.path.exists(folder):
        try:
            os.makedirs(folder)
        except OSError as e:
            print(f"Error creating directory {folder}: {e}")
            folder = "."
    filename = f"{base_name}_{str(uuid.uuid4())[:8]}{ext}"
    return os.path.join(folder, filename)

def create_waveform_plot(audio_path, output_path=None, color=PRIMARY_COLOR):
    if not audio_path or not os.path.exists(audio_path):
        print(f"Waveform Plot Error: Audio file not found at {audio_path}")
        return None
    try:
        y, sr = sf.read(audio_path)
        if y.ndim > 1: y = np.mean(y, axis=1)
        max_duration_plot = 300
        if len(y) / sr > max_duration_plot:
            print(f"Waveform Plot Warning: Audio too long, plotting first {max_duration_plot}s.")
            y = y[:int(max_duration_plot * sr)]
        time = np.linspace(0, len(y) / sr, num=len(y))
        plt.figure(figsize=(8, 5), facecolor='#1A1A1A')  # Adjusted figsize for new column width (1.6:1 ratio)
        plt.plot(time, y, color=color, linewidth=0.5)
        plt.fill_between(time, y, alpha=0.2, color=color)
        plt.xlabel('Time (s)', color='white', fontsize=10)
        plt.ylabel('Amplitude', color='white', fontsize=10)
        plt.yticks([-1, 0, 1])
        plt.grid(color='#333333', linestyle='-', linewidth=0.3, alpha=0.3)
        plt.tight_layout(pad=0.5)
        ax = plt.gca()
        ax.set_facecolor('#1A1A1A')
        for spine in ['top', 'right', 'left', 'bottom']: ax.spines[spine].set_color('#555555')
        ax.tick_params(axis='x', colors='white', labelsize=9)
        ax.tick_params(axis='y', colors='white', labelsize=9)
        if output_path is None: output_path = get_unique_filename("waveform", OUTPUT_DIR, ext=".png")
        plt.savefig(output_path, facecolor='#1A1A1A', dpi=90)
        plt.close()
        print(f"Saved waveform plot: {output_path}")
        return output_path
    except Exception as e:
        print(f"Error creating waveform plot for {audio_path}: {str(e)}")
        traceback.print_exc()
        return None

# GPU Accelerated Silence Trimming (unchanged)
def trim_silence_gpu(waveform_gpu: torch.Tensor, sr: int, threshold: float = 0.01, pad_ms: int = 250, win_ms: int = 40, hop_ms: int = 10) -> torch.Tensor:
    print(f"GPU Trim: Input shape {waveform_gpu.shape}, threshold={threshold}, pad_ms={pad_ms}")
    if waveform_gpu.dim() == 1: waveform_gpu = waveform_gpu.unsqueeze(0)
    C, N = waveform_gpu.shape
    if N == 0: return waveform_gpu
    win_length = int(win_ms / 1000 * sr)
    hop_length = int(hop_ms / 1000 * sr)
    if win_length == 0 or hop_length == 0:
        print("GPU Trim Warning: Window or hop length is zero, skipping trim.")
        return waveform_gpu
    if N >= win_length: padding_needed = (hop_length - (N - win_length) % hop_length) % hop_length
    else: padding_needed = win_length - N
    waveform_padded = F.pad(waveform_gpu, (0, padding_needed))
    frames = waveform_padded.unfold(dimension=-1, size=win_length, step=hop_length)
    frame_max_amp = frames.abs().max(dim=-1).values
    frame_energy = frame_max_amp.mean(dim=0)
    is_nonsilent = frame_energy > threshold
    nonsilent_indices = torch.nonzero(is_nonsilent).squeeze()
    if nonsilent_indices.numel() == 0:
        print("GPU Trim: No non-silent frames found.")
        return waveform_gpu
    if nonsilent_indices.dim() == 0:
        first_nonsilent_frame = nonsilent_indices.item()
        last_nonsilent_frame = nonsilent_indices.item()
    else:
        first_nonsilent_frame = nonsilent_indices.min().item()
        last_nonsilent_frame = nonsilent_indices.max().item()
    start_sample_approx = first_nonsilent_frame * hop_length
    end_sample_approx = last_nonsilent_frame * hop_length + win_length
    pad_samples = int(pad_ms / 1000 * sr)
    start_sample = max(0, start_sample_approx - pad_samples)
    end_sample = min(N, end_sample_approx + pad_samples)
    if start_sample >= end_sample:
        print("GPU Trim Warning: Calculated trim range is invalid, returning original.")
        return waveform_gpu
    print(f"GPU Trim: Detected sound from sample {start_sample} to {end_sample} (orig len {N})")
    trimmed_waveform = waveform_gpu[..., start_sample:end_sample]
    print(f"GPU Trim: Output shape {trimmed_waveform.shape}")
    return trimmed_waveform

# --- Detect_tempo function ---
def detect_tempo(y: np.ndarray, sr: int, name_for_log: str = "audio") -> Optional[float]:
    """Detects tempo directly from a NumPy array."""
    if y is None or sr is None:
        print(f"Tempo Detection Error: Invalid audio data or sample rate provided for {name_for_log}.")
        return None
    try:
        print(f"Detecting tempo for {name_for_log} (shape={y.shape}, sr={sr})...")
        # Ensure 'y' is suitable for librosa tempo (e.g., float, mono)
        if y.dtype != np.float32 and y.dtype != np.float64:
             y = y.astype(np.float32)
        if y.ndim > 1: # Convert to mono if stereo/multi-channel
             y_mono = np.mean(y, axis=-1)
        else:
             y_mono = y

        # Detect tempo using librosa
        tempo_result = librosa_tempo(y=y_mono, sr=sr, hop_length=512) # Using the imported librosa_tempo

        if tempo_result is None or len(tempo_result) == 0:
             print(f"Tempo detection failed for {name_for_log}.")
             return None

        tempo_value = float(tempo_result[0]) # Extract the primary tempo value
        print(f"Detected tempo for {name_for_log}: {tempo_value:.2f} BPM")
        return tempo_value
    except Exception as e:
        print(f"Error detecting tempo for {name_for_log}: {str(e)}")
        traceback.print_exc()
        return None
# --- End of Detect_tempo function ---

# --- Time_stretch_audio function ---
def time_stretch_audio(y: np.ndarray, sr: int, target_tempo: float, original_tempo: float, max_stretch_factor: float = 1.10, name_for_log: str = "audio") -> Tuple[Optional[np.ndarray], Optional[int]]:
    """Time-stretches audio directly from a NumPy array."""
    if y is None or sr is None:
        print(f"Skipping time-stretch for {name_for_log}: Invalid audio data or sample rate.")
        return None, None
    try:
        original_tempo_f = float(original_tempo)
        target_tempo_f = float(target_tempo)

        if original_tempo_f <= 0 or target_tempo_f <= 0:
            print(f"Skipping time-stretch for {name_for_log}: Invalid tempo values (original={original_tempo_f}, target={target_tempo_f})")
            return None, None
        if abs(original_tempo_f - target_tempo_f) < 1.0:
            print(f"Skipping time-stretch for {name_for_log}: Tempos match ({original_tempo_f:.2f} vs {target_tempo_f:.2f})")
            return y, sr # Return original array and SR

        full_rate = target_tempo_f / original_tempo_f
        # Apply cap
        capped_rate = min(max_stretch_factor, max(1.0 / max_stretch_factor, full_rate))

        if abs(full_rate - capped_rate) > 1e-6: # Check if capping occurred
            print(f"Warning: Capping stretch rate for {name_for_log} from {full_rate:.3f} to {capped_rate:.3f} to preserve quality")
            effective_tempo = original_tempo_f * capped_rate
            print(f"Effective tempo after stretch: {effective_tempo:.2f} BPM (target was {target_tempo_f:.2f} BPM)")
        else:
            print(f"Time-stretching {name_for_log} from {original_tempo_f:.2f} BPM to {target_tempo_f:.2f} BPM (rate={capped_rate:.3f})")

        # Ensure 'y' is float for time_stretch
        if y.dtype != np.float32 and y.dtype != np.float64:
             y = y.astype(np.float32)

        # Perform time stretch directly on the array
        y_stretched = librosa.effects.time_stretch(y.T, rate=capped_rate).T

        print(f"Time stretch successful for {name_for_log}.")
        # Time stretching preserves sample rate
        return y_stretched, sr
    except Exception as e:
        print(f"Error time-stretching {name_for_log}: {str(e)}")
        traceback.print_exc()
        return None, None
# --- End of Time_stretch_audio function ---

# --- Added align_beats function to handle beat alignment ---
def find_beat_shift(track1_np, sr1, track2_np, sr2, *, track2_guide=None, guide_rate=1.0):
    """Return the signed sample offset that aligns the first detected beats."""
    print("Attempting beat alignment using NumPy arrays...")
    try:
        if track1_np is None or track2_np is None:
            print("Alignment Error: Received None for track data.")
            return 0

        # Convert to mono if stereo to avoid axis issues during resampling
        if track1_np.ndim == 2:
            print("Converting Track 1 to mono for alignment")
            track1_np = np.mean(track1_np, axis=1)  # Shape: (samples,)
        track2_reference = track2_np if track2_guide is None else track2_guide
        if track2_reference.ndim == 2:
            print("Converting Track 2 to mono for alignment")
            track2_reference = np.mean(track2_reference, axis=1)

        # Downsampling for alignment analysis
        target_sr = 11025  # Target sample rate for alignment
        sr1_a, sr2_a = sr1, sr2

        print(f"Resampling tracks to {target_sr} Hz for alignment analysis...")
        # Resample numpy arrays
        if sr1 != target_sr:
            if len(track1_np) < 10:  # Minimum length to avoid resampling errors
                print("Track 1 too short for resampling, skipping alignment")
                track1_np_a = track1_np
                sr1_a = sr1
            else:
                track1_np_a = librosa.resample(track1_np, orig_sr=sr1, target_sr=target_sr, res_type='kaiser_fast')
                sr1_a = target_sr
        else:
            track1_np_a = track1_np

        if sr2 != target_sr:
            if len(track2_reference) < 10:  # Minimum length to avoid resampling errors
                print("Track 2 too short for resampling, skipping alignment")
                track2_np_a = track2_reference
                sr2_a = sr2
            else:
                track2_np_a = librosa.resample(track2_reference, orig_sr=sr2, target_sr=target_sr, res_type='kaiser_fast')
                sr2_a = target_sr
        else:
            track2_np_a = track2_reference

        print("Detecting onsets and beats...")
        try:
            # Detect onsets and beats
            track1_onset_env = librosa.onset.onset_strength(y=track1_np_a, sr=sr1_a, hop_length=128, n_fft=512)
            track2_onset_env = librosa.onset.onset_strength(y=track2_np_a, sr=sr2_a, hop_length=128, n_fft=512)

            # Get beat frames
            track1_beats = librosa.beat.beat_track(onset_envelope=track1_onset_env, sr=sr1_a, hop_length=128)[1]
            track2_beats = librosa.beat.beat_track(onset_envelope=track2_onset_env, sr=sr2_a, hop_length=128)[1]
        except Exception as detection_err:
            print(f"Error during onset/beat detection: {detection_err}")
            traceback.print_exc()
            print("Skipping alignment due to detection error.")
            return 0

        # Calculate offset based on the first detected beat
        if len(track1_beats) > 0 and len(track2_beats) > 0:
            track1_first_beat_time = librosa.frames_to_time(track1_beats[0], sr=sr1_a, hop_length=128)
            track2_first_beat_time = librosa.frames_to_time(track2_beats[0], sr=sr2_a, hop_length=128)
            print(f"Aligning beats: T1 first beat={track1_first_beat_time:.3f}s, T2 first beat={track2_first_beat_time:.3f}s")

            # Calculate offset
            time_offset_sec = track2_first_beat_time / guide_rate - track1_first_beat_time
            offset_samples = int(time_offset_sec * sr2)  # Use original sr2 for offset
            print(f"Calculated offset = {offset_samples} samples ({time_offset_sec:.3f} s for sr={sr2})")

            return -offset_samples
    except Exception as error:
        print(f"Beat alignment skipped: {error}")
    return 0


def shift_audio(audio, samples):
    if samples > 0:
        return np.pad(audio, ((samples, 0),) + ((0, 0),) * (audio.ndim - 1))
    if samples < 0:
        return audio[-samples:] if -samples < len(audio) else np.zeros_like(audio[:1])
    return audio


def align_beats(track1_np, sr1, track2_np, sr2, *, track2_guide=None, guide_rate=1.0):
    offset = find_beat_shift(track1_np, sr1, track2_np, sr2, track2_guide=track2_guide, guide_rate=guide_rate)
    return shift_audio(track2_np, offset) if track2_np is not None else None, sr2


def apply_blend_effects(audio, sample_rate, board):
    return board(audio.T, sample_rate).T if PEDALBOARD_AVAILABLE and board else audio


def blend_tracks(track1_np, sr1, track1_vol, track1_effects_board,
                 track2_np, sr2, track2_vol, track2_effects_board,
                 output_path):
    try:
        if sr1 != sr2:
            raise ValueError(f"Sample rates must match before blending ({sr1} vs {sr2}). Call resample first.")
        sr_target = sr1

        # --- Ensure inputs are float32 ---
        if track1_np.dtype != np.float32: track1_np = track1_np.astype(np.float32)
        if track2_np.dtype != np.float32: track2_np = track2_np.astype(np.float32)

        track1_np = apply_blend_effects(track1_np, sr_target, track1_effects_board)
        track2_np = apply_blend_effects(track2_np, sr_target, track2_effects_board)

        # --- Apply volumes ---
        # Ensure volumes are floats to avoid potential type issues
        track1_np *= float(track1_vol)
        track2_np *= float(track2_vol)

        # --- Handle dimensions and padding ---
        # Ensure at least 1D
        if track1_np.ndim == 0: track1_np = np.array([track1_np])
        if track2_np.ndim == 0: track2_np = np.array([track2_np])

        # Get lengths and ensure 2D (samples, channels) for consistent processing
        len1 = track1_np.shape[0]
        chans1 = track1_np.shape[1] if track1_np.ndim == 2 else 1
        if track1_np.ndim == 1: track1_np = track1_np[:, np.newaxis] # Convert (N,) to (N, 1)

        len2 = track2_np.shape[0]
        chans2 = track2_np.shape[1] if track2_np.ndim == 2 else 1
        if track2_np.ndim == 1: track2_np = track2_np[:, np.newaxis] # Convert (N,) to (N, 1)

        # Determine target shape
        max_len = max(len1, len2)
        max_chans = max(chans1, chans2) # Will be 1 if both mono, 2 if either is stereo

        # --- Corrected Padding Logic ---
        # Pad Track 1 if necessary
        if len1 < max_len or chans1 < max_chans:
            padded_track1 = np.zeros((max_len, max_chans), dtype=track1_np.dtype)
            if chans1 == 1 and max_chans == 2:
                # Mono to Stereo: Copy mono to both channels
                print("Padding Track 1: Mono -> Stereo")
                padded_track1[:len1, 0] = track1_np[:len1, 0]
                padded_track1[:len1, 1] = track1_np[:len1, 0]
            else:
                # Length padding or already stereo
                 print(f"Padding Track 1: Length {len1}->{max_len}, Chans {chans1}->{max_chans}")
                 padded_track1[:len1, :chans1] = track1_np[:len1, :chans1]
            track1_np = padded_track1

        # Pad Track 2 if necessary
        if len2 < max_len or chans2 < max_chans:
            padded_track2 = np.zeros((max_len, max_chans), dtype=track2_np.dtype)
            if chans2 == 1 and max_chans == 2:
                 # Mono to Stereo: Copy mono to both channels
                 print("Padding Track 2: Mono -> Stereo")
                 padded_track2[:len2, 0] = track2_np[:len2, 0]
                 padded_track2[:len2, 1] = track2_np[:len2, 0]
            else:
                 # Length padding or already stereo
                 print(f"Padding Track 2: Length {len2}->{max_len}, Chans {chans2}->{max_chans}")
                 padded_track2[:len2, :chans2] = track2_np[:len2, :chans2]
            track2_np = padded_track2
        # --- End Corrected Padding Logic ---

        # --- Mix ---
        print(f"Mixing Track 1 ({track1_np.shape}) and Track 2 ({track2_np.shape})")
        mixed_track_np = track1_np + track2_np

        # --- Normalize and Save ---
        max_val = np.max(np.abs(mixed_track_np))
        if max_val == 0: print("Warning: Blended result is silent.")
        elif max_val > 0.98:
            print(f"Normalizing blended track (peak was {max_val:.2f})")
            mixed_track_np = mixed_track_np * (0.98 / max_val)
        else:
             print(f"Peak value: {max_val:.2f} (no normalization needed)")


        sf.write(output_path, mixed_track_np, sr_target)
        print(f"Saved blended track: {output_path}")
        return output_path, mixed_track_np, sr_target

    except Exception as e:
        print(f"Error in blend_tracks helper: {str(e)}")
        traceback.print_exc()
        return None, None, None
# --- End of updated blend_tracks function ---

# --- Updated blend_audio function ---
def blend_audio(
    track1_source, track1_upload, track1_vol, track1_low_gain, track1_high_gain,
    track1_threshold, track1_ratio, track1_attack, track1_release, track1_reverb_room, track1_reverb_decay, track1_reverb_wetdry,
    track1_delay_time, track1_delay_feedback, track1_delay_wetdry,
    track2_source, track2_upload, track2_vol, track2_low_gain, track2_high_gain,
    track2_threshold, track2_ratio, track2_attack, track2_release,
    track2_reverb_room, track2_reverb_decay, track2_reverb_wetdry,
    track2_delay_time, track2_delay_feedback, track2_delay_wetdry,
    match_tempo_chk, offset_ms,
    processed_vocals_state, processed_instrumental_state,
    processed_vocals_path, processed_instrumental_path,
    progress=gr.Progress(track_tqdm=True)
):
    print("\n--- Inside blend_audio Function (with Progress) ---")
    try:
        start_time = time.time()
        sr_for_processing = SAMPLE_RATE # Assuming SAMPLE_RATE is defined globally

        if progress is not None:
            try:
                progress(0, desc="Initializing blend... -- 0%")
            except Exception as e:
                print(f"Warning: Progress update failed: {e}")

        # --- Load Track 1 ---
        track1_np, sr1 = None, None
        # (Keep the existing logic for loading Track 1 based on track1_source)
        if track1_source == "Upload New Track":
            if not track1_upload: raise ValueError("Please upload Track 1!")
            print(f"Loading Track 1 from upload: {track1_upload}")
            # Use librosa for consistency if possible, or ensure output is numpy
            track1_np, sr1 = librosa.load(track1_upload, sr=None) # Using librosa load
        elif track1_source == "Use Processed Vocals":
            if not processed_vocals_state: raise ValueError("No processed vocals available!")
            print("Using processed vocals for Track 1")
            track1_np, sr1, _ = processed_vocals_state
        elif track1_source == "Use Processed Instrumental":
            if not processed_instrumental_state: raise ValueError("No processed instrumental available!")
            print("Using processed instrumental for Track 1")
            track1_np, sr1, _ = processed_instrumental_state
        else: raise ValueError("Invalid Track 1 Source")

        if track1_np is None: raise ValueError("Failed to load Track 1 data.")
        print(f"Track 1 loaded: shape={track1_np.shape}, sr={sr1}")

        # --- Resample Track 1 if necessary ---
        if sr1 != sr_for_processing:
             print(f"Resampling T1 {sr1}->{sr_for_processing}")
             track1_np = librosa.resample(track1_np, orig_sr=sr1, target_sr=sr_for_processing, res_type='kaiser_fast')
             sr1 = sr_for_processing

        if progress is not None:
            try:
                progress(0.1, desc="Loading tracks... -- 10%")
            except Exception as e:
                print(f"Warning: Progress update failed: {e}")

        # --- Load Track 2 ---
        track2_np, sr2 = None, None
        # (Keep the existing logic for loading Track 2 based on track2_source)
        if track2_source == "Upload New Track":
            if not track2_upload: raise ValueError("Please upload Track 2!")
            print(f"Loading Track 2 from upload: {track2_upload}")
            # Use librosa for consistency if possible, or ensure output is numpy
            track2_np, sr2 = librosa.load(track2_upload, sr=None) # Using librosa load
        elif track2_source == "Use Processed Vocals":
            if not processed_vocals_state: raise ValueError("No processed vocals available!")
            print("Using processed vocals for Track 2")
            track2_np, sr2, _ = processed_vocals_state
        elif track2_source == "Use Processed Instrumental":
            if not processed_instrumental_state: raise ValueError("No processed instrumental available!")
            print("Using processed instrumental for Track 2")
            track2_np, sr2, _ = processed_instrumental_state
        else: raise ValueError("Invalid Track 2 Source")

        if track2_np is None: raise ValueError("Failed to load Track 2 data.")
        print(f"Track 2 loaded: shape={track2_np.shape}, sr={sr2}")

        # --- Resample Track 2 if necessary ---
        if sr2 != sr_for_processing:
             print(f"Resampling T2 {sr2}->{sr_for_processing}")
             track2_np = librosa.resample(track2_np, orig_sr=sr2, target_sr=sr_for_processing, res_type='kaiser_fast')
             sr2 = sr_for_processing

        if progress is not None:
            try:
                progress(0.2, desc="Processing tracks... -- 20%") # Changed description slightly
            except Exception as e:
                print(f"Warning: Progress update failed: {e}")

        # --- Ensure Mono/Stereo Consistency (Example: Convert both to mono for alignment/effects if needed) ---
        # This depends on your downstream functions (align_beats, blend_tracks)
        # For simplicity, let's assume they handle mono/stereo appropriately or convert inside them.
        # Example: Convert track 2 to mono if needed by align_beats
        # if track2_np.ndim == 2:
        #     print("Converting Track 2 to mono for alignment")
        #     track2_np = np.mean(track2_np, axis=1) # Now shape (samples,)

        # --- Tempo Matching ---
        if match_tempo_chk:
            if progress: progress(0.3, desc="Matching tempo... -- 30%")
            print("Attempting tempo matching...")
            # (Keep existing tempo matching logic using temp files and time_stretch_audio)
            # ... (tempo matching code remains here) ...
            temp_t1_path = get_unique_filename("temp_t1", OUTPUT_DIR, ext=".wav"); sf.write(temp_t1_path, track1_np, sr1, format="WAV")
            temp_t2_path = get_unique_filename("temp_t2", OUTPUT_DIR, ext=".wav"); sf.write(temp_t2_path, track2_np, sr2, format="WAV")
            t1_tempo = detect_tempo(temp_t1_path)
            t2_tempo = detect_tempo(temp_t2_path)
            if os.path.exists(temp_t1_path): os.remove(temp_t1_path)
            if os.path.exists(temp_t2_path): os.remove(temp_t2_path)

            if progress: progress(0.4, desc="Matching tempo... -- 40%")

            if t1_tempo and t2_tempo and abs(float(t1_tempo) - float(t2_tempo)) > 1.0:
                print(f"Tempo mismatch found: T1={t1_tempo:.2f}, T2={t2_tempo:.2f}. Stretching T2...")
                temp_t2_stretch_input_path = get_unique_filename("temp_t2_stretch_input", OUTPUT_DIR)
                sf.write(temp_t2_stretch_input_path, track2_np, sr2, format="WAV") # Save track 2 before stretch

                stretched_np, stretched_sr = time_stretch_audio(temp_t2_stretch_input_path, target_tempo=t1_tempo, original_tempo=t2_tempo)
                if os.path.exists(temp_t2_stretch_input_path): os.remove(temp_t2_stretch_input_path)

                if stretched_np is not None:
                    print("Tempo stretch successful.")
                    track2_np = stretched_np
                    sr2 = stretched_sr
                    # Resample again *if* stretching changed the sample rate AND it's not the target SR
                    if sr2 != sr_for_processing:
                        print(f"Resampling T2 after stretch {sr2}->{sr_for_processing}")
                        track2_np = librosa.resample(track2_np, orig_sr=sr2, target_sr=sr_for_processing, res_type='kaiser_fast')
                        sr2 = sr_for_processing
                else:
                    print("Tempo stretch failed.")
            else:
                print("Skipping tempo matching (tempos close or detection failed).")
            print("--- TEMPO MATCHING SECTION COMPLETE ---")


        # --- Beat Alignment ---
        if progress: progress(0.5, desc="Aligning beats... -- 50%")
        # Make sure align_beats returns track2_np, sr2
        track2_np, sr2 = align_beats(track1_np, sr1, track2_np, sr2)
        print("--- BEAT ALIGNMENT SECTION COMPLETE ---")

        # --- Manual Offset ---
        if offset_ms != 0:
            if progress: progress(0.6, desc="Applying offset... -- 60%")
            print(f"Applying manual offset: {offset_ms} ms")
            offset_samples = int((offset_ms / 1000.0) * sr2)
            if offset_samples > 0: # Pad start
                pad_width = ((offset_samples, 0),) + ((0, 0),) * (track2_np.ndim - 1)
                track2_np = np.pad(track2_np, pad_width, mode='constant')
            elif offset_samples < 0: # Trim start
                 offset_samples = abs(offset_samples)
                 if offset_samples < track2_np.shape[0]:
                     track2_np = track2_np[offset_samples:]
                 else: # Offset longer than track
                     print("Warning: Offset trim exceeds track length.")
                     track2_np = np.zeros_like(track2_np[:1]) # Make it silent
            print(f"Offset applied. New T2 shape: {track2_np.shape}")

        # --- Prepare Effects ---
        if progress: progress(0.7, desc="Preparing effects... -- 70%")
        # (Keep existing effect board preparation logic)
        track1_board = None
        track2_board = None
        if PEDALBOARD_AVAILABLE:
            board1_fx = []
            # Add effects based on inputs (Gain, EQ, Comp, Reverb, Delay)
            if track1_vol != 1.0: board1_fx.append(Gain(gain_db=20 * np.log10(track1_vol)))
            if track1_low_gain != 0: board1_fx.append(LowShelfFilter(gain_db=track1_low_gain))
            if track1_high_gain != 0: board1_fx.append(HighShelfFilter(gain_db=track1_high_gain))
            if track1_threshold != -20.0 or track1_ratio != 1.0: board1_fx.append(Compressor(threshold_db=track1_threshold, ratio=track1_ratio, attack_ms=track1_attack, release_ms=track1_release))
            if track1_reverb_wetdry > 0: board1_fx.append(Reverb(room_size=track1_reverb_room, damping=track1_reverb_decay, wet_level=track1_reverb_wetdry))
            if track1_delay_wetdry > 0: board1_fx.append(Delay(delay_seconds=track1_delay_time, feedback=track1_delay_feedback, mix=track1_delay_wetdry))
            if len(board1_fx) > 0: track1_board = Pedalboard(board1_fx); print("Track 1 effects prepared.")

            board2_fx = []
            # Add effects based on inputs (Gain, EQ, Comp, Reverb, Delay)
            if track2_vol != 1.0: board2_fx.append(Gain(gain_db=20 * np.log10(track2_vol)))
            if track2_low_gain != 0: board2_fx.append(LowShelfFilter(gain_db=track2_low_gain))
            if track2_high_gain != 0: board2_fx.append(HighShelfFilter(gain_db=track2_high_gain))
            if track2_threshold != -20.0 or track2_ratio != 1.0: board2_fx.append(Compressor(threshold_db=track2_threshold, ratio=track2_ratio, attack_ms=track2_attack, release_ms=track2_release))
            if track2_reverb_wetdry > 0: board2_fx.append(Reverb(room_size=track2_reverb_room, damping=track2_reverb_decay, wet_level=track2_reverb_wetdry))
            if track2_delay_wetdry > 0: board2_fx.append(Delay(delay_seconds=track2_delay_time, feedback=track2_delay_feedback, mix=track2_delay_wetdry))
            if len(board2_fx) > 0: track2_board = Pedalboard(board2_fx); print("Track 2 effects prepared.")
        else:
            print("Pedalboard not available, skipping effects.")

        # --- Blending Tracks ---
        if progress: progress(0.9, desc="Blending tracks... -- 90%")
        blended_output_path = get_unique_filename("blend", OUTPUT_DIR, ext=".wav")
        # Ensure blend_tracks takes numpy arrays and SR, returns path, numpy array, SR
        blended_path_result, blended_audio_np, blended_sr = blend_tracks(
            track1_np=track1_np, sr1=sr1, track1_vol=1.0, track1_effects_board=track1_board, # Apply effects inside blend_tracks
            track2_np=track2_np, sr2=sr2, track2_vol=1.0, track2_effects_board=track2_board, # Apply effects inside blend_tracks
            output_path=blended_output_path
        )
        if blended_path_result is None or not os.path.exists(blended_path_result):
            raise RuntimeError(f"blend_tracks failed or did not create output file: {blended_output_path}")
        print(f"Blending successful. Output: {blended_path_result}")

        # --- Final Steps ---
        processing_time = time.time() - start_time
        if progress is not None:
            try:
                progress(1.0, desc="Completed!")
            except Exception as e:
                print(f"Warning: Progress update failed: {e}")
        print(f"Core blend_audio finished in {processing_time:.2f}s")

        # --- *** THIS IS THE CHANGED PART *** ---
        # --- SIMPLIFIED RETURN ---
        # Return the path for the audio player and the processing time string
        return blended_path_result, f"{processing_time:.2f} seconds"

    # --- Main Exception Handling ---
    except Exception as e:
        print(f"Error in blend_audio: {e}")
        traceback.print_exc()
        # Return None for the audio path and the error message for the time text
        # This helps clear the audio player and show the error in the UI
        error_message = f"Error: {e}"
        # Optionally, you could raise gr.Error(error_message) to show a popup
        # raise gr.Error(error_message)
        return None, error_message

# Global lock to prevent double processing
PROCESSING_LOCK = False

def process_audio(
    audio_file: str, task: str, model_name: str,
    drums_volume: float = 1.0, bass_volume: float = 1.0, other_volume: float = 1.0, vocals_volume: float = 1.0,
    instrumental_volume: float = 1.0, instrumental_low_gain: float = 0.0, instrumental_high_gain: float = 0.0, instrumental_reverb: float = 0.0,
    vocal_volume: float = 1.0, vocal_low_gain: float = 0.0, vocal_high_gain: float = 0.0, vocal_reverb: float = 0.0,
    trim_silence_enabled: bool = False,
    progress=None,
    *,
    stem_only: Optional[str] = None,
) -> dict:
    output = {
        "original_audio": audio_file, "processed_audio": None,
        "visualizations": {}, "processing_time": 0,
        "stem_files": {"vocals": None, "instrumental": None}, "error": None
    }
    if model_name == "mdx_q" and model_name not in MODELS:
        output["error"] = "The mdx_q model requires DiffQ. Choose another separation model."
        return output
    start_time = time.time()
    sr = SAMPLE_RATE

    try:
        if not audio_file or not os.path.exists(audio_file):
            raise ValueError("Input audio file not found or not provided.")

        if progress is not None:
            try:
                progress(0, desc="Initializing...")
            except Exception as e:
                print(f"Warning: Progress initialization failed: {e}")

        stable_path = audio_file
        if stem_only is None:
            base_name = os.path.basename(audio_file).replace(" ", "_")
            stable_path = os.path.join(tempfile.gettempdir(), f"stemxtract_{base_name}")
            shutil.copy(audio_file, stable_path)
            print(f"Copied file to: {stable_path}")
            if not os.path.exists(stable_path):
                raise FileNotFoundError(f"Failed to copy file to: {stable_path}")

            try:
                os.chmod(stable_path, 0o666)
                print(f"Set permissions for {stable_path}: {oct(os.stat(stable_path).st_mode)[-3:]}")
            except (PermissionError, OSError) as e:
                print(f"Warning: Could not set permissions on {stable_path}: {e}. Continuing.")

        available_backends = torchaudio.list_audio_backends()
        print(f"Available backends: {available_backends}")
        backends_to_try = ["ffmpeg", "soundfile", "sox_io"]
        selected_backend = None
        waveform = None
        sr_orig = None
        for backend in backends_to_try:
            if backend not in available_backends:
                print(f"Backend {backend} not available.")
                continue
            try:
                # torchaudio.set_audio_backend(backend)
                print(f"Using backend: {backend}")
                waveform, sr_orig = torchaudio.load(stable_path)
                print(f"Loaded audio with sample rate: {sr_orig}, Shape: {waveform.shape}")
                if waveform.shape[-1] > 0:
                    selected_backend = backend
                    break
                print(f"Backend {backend} produced empty waveform, trying next...")
            except Exception as e:
                print(f"Backend {backend} failed: {e}")
                continue

        if waveform is None or waveform.shape[-1] == 0:
            raise ValueError("All backends failed to load audio with non-empty waveform")

        if torch.cuda.is_available():
            device = torch.device("cuda")
            print("CUDA detected; using GPU acceleration.")
        elif platform.system() == "Darwin" and torch.backends.mps.is_available():
            device = torch.device("mps")
            print("MPS detected; using Apple Silicon acceleration.")
        else:
            device = torch.device("cpu")
            print("No GPU detected; using CPU.")
        print(f"Using device: {device}")

        if progress is not None:
            try:
                progress(0.1, desc="Loading audio...")
            except Exception as e:
                print(f"Warning: Progress update failed: {e}")

        if sr_orig != sr:
            print(f"Resampling input from {sr_orig}Hz to {sr}Hz")
            waveform = torchaudio.functional.resample(waveform, sr_orig, sr)
        waveform = waveform.to(device)
        if waveform.dim() == 3 and waveform.shape[0] == 1:
            waveform_input_for_sep = waveform.squeeze(0)
        elif waveform.dim() == 2:
            waveform_input_for_sep = waveform
        else:
            raise ValueError(f"Unexpected waveform dimension: {waveform.dim()}")
        if waveform_input_for_sep.shape[0] == 1:
            waveform_input_for_sep = waveform_input_for_sep.repeat(2, 1)

        if progress is not None:
            try:
                progress(0.2, desc="Loading separation model...")
            except Exception as e:
                print(f"Warning: Progress update failed: {e}")

        # Load Demucs model
        model = pretrained.get_model(model_name)
        model.to(device)
        model.eval()

        if progress is not None:
            try:
                progress(0.3, desc="Separating stems...")
            except Exception as e:
                print(f"Warning: Progress update failed: {e}")

        # Separate stems using apply_model
        with torch.no_grad():
            estimates = apply.apply_model(model, waveform_input_for_sep.unsqueeze(0), shifts=1, split=True, overlap=0.25)[0]
        source_tensors = {
            'drums': estimates[0],
            'bass': estimates[1],
            'other': estimates[2],
            'vocals': estimates[3]
        }
        instrumental_tensor = None
        if stem_only in (None, "instrumental"):
            instrumental_tensor = source_tensors["drums"] + source_tensors["bass"] + source_tensors["other"]
        if stem_only is not None:
            selected = instrumental_tensor if stem_only == "instrumental" else source_tensors[stem_only]
            output["selected_stem"] = (selected.cpu().permute(1, 0).numpy(), sr)
            output["processing_time"] = time.time() - start_time
            return output

        # Save vocals stem
        vocals_tensor = source_tensors.get("vocals")
        if vocals_tensor is not None:
            vocals_np = vocals_tensor.cpu().permute(1, 0).numpy()
            vocals_path = get_unique_filename("vocals", OUTPUT_DIR, ext=".wav")
            sf.write(vocals_path, vocals_np, sr, format="WAV")
            output["stem_files"]["vocals"] = (vocals_np, sr, vocals_path)
            print(f"Saved vocals stem as WAV: {vocals_path}")
        else:
            print("Warning: Vocals stem not available.")

        # Save drums stem
        drums_tensor = source_tensors.get("drums")
        if drums_tensor is not None:
            drums_np = drums_tensor.cpu().permute(1, 0).numpy()
            drums_path = get_unique_filename("drums", OUTPUT_DIR, ext=".wav")
            sf.write(drums_path, drums_np, sr, format="WAV")
            output["stem_files"]["drums"] = (drums_np, sr, drums_path)
            print(f"Saved drums stem as WAV: {drums_path}")

        # Save bass stem
        bass_tensor = source_tensors.get("bass")
        if bass_tensor is not None:
            bass_np = bass_tensor.cpu().permute(1, 0).numpy()
            bass_path = get_unique_filename("bass", OUTPUT_DIR, ext=".wav")
            sf.write(bass_path, bass_np, sr, format="WAV")
            output["stem_files"]["bass"] = (bass_np, sr, bass_path)
            print(f"Saved bass stem as WAV: {bass_path}")

        # Save other stem
        other_tensor = source_tensors.get("other")
        if other_tensor is not None:
            other_np = other_tensor.cpu().permute(1, 0).numpy()
            other_path = get_unique_filename("other", OUTPUT_DIR, ext=".wav")
            sf.write(other_path, other_np, sr, format="WAV")
            output["stem_files"]["other"] = (other_np, sr, other_path)
            print(f"Saved other stem as WAV: {other_path}")

        instrumental_np = instrumental_tensor.cpu().permute(1, 0).numpy()
        instrumental_path = get_unique_filename("instrumental", OUTPUT_DIR, ext=".wav")
        sf.write(instrumental_path, instrumental_np, sr, format="WAV")
        output["stem_files"]["instrumental"] = (instrumental_np, sr, instrumental_path)
        print(f"Saved instrumental stem as WAV: {instrumental_path}")

        if progress is not None:
            try:
                progress(0.5, desc="Processing task and applying effects...")
            except Exception as e:
                print(f"Warning: Progress update failed: {e}")
        effect_board = None
        target_tensor = None

        if task == "remove_vocals":
            target_tensor = instrumental_tensor
            if target_tensor is None:
                raise ValueError("Instrumental tensor not available.")
            if PEDALBOARD_AVAILABLE:
                board_fx = []
                if instrumental_volume != 1.0:
                    board_fx.append(Gain(gain_db=20 * np.log10(instrumental_volume)))
                if instrumental_low_gain != 0:
                    board_fx.append(LowShelfFilter(gain_db=instrumental_low_gain))
                if instrumental_high_gain != 0:
                    board_fx.append(HighShelfFilter(gain_db=instrumental_high_gain))
                if instrumental_reverb > 0:
                    board_fx.append(Reverb(room_size=instrumental_reverb))
                if len(board_fx) > 0:
                    effect_board = Pedalboard(board_fx)
        elif task == "isolate_vocals":
            target_tensor = vocals_tensor
            if target_tensor is None:
                raise ValueError("Vocals tensor not available.")
            if PEDALBOARD_AVAILABLE:
                board_fx = []
                if vocal_volume != 1.0:
                    board_fx.append(Gain(gain_db=20 * np.log10(vocal_volume)))
                if vocal_low_gain != 0:
                    board_fx.append(LowShelfFilter(gain_db=vocal_low_gain))
                if vocal_high_gain != 0:
                    board_fx.append(HighShelfFilter(gain_db=vocal_high_gain))
                if vocal_reverb > 0:
                    board_fx.append(Reverb(room_size=vocal_reverb))
                if len(board_fx) > 0:
                    effect_board = Pedalboard(board_fx)
        elif task == "mix_stems":
            target_tensor = (
                source_tensors.get('drums', torch.zeros((2, 0), device=device)) * drums_volume +
                source_tensors.get('bass', torch.zeros((2, 0), device=device)) * bass_volume +
                source_tensors.get('other', torch.zeros((2, 0), device=device)) * other_volume +
                source_tensors.get('vocals', torch.zeros((2, 0), device=device)) * vocals_volume
            )
            if target_tensor.shape[-1] == 0:
                target_tensor = torch.zeros_like(waveform_input_for_sep) * 0.0
        else:
            raise ValueError(f"Unknown task: {task}")

        processed_tensor = target_tensor
        if effect_board is not None and processed_tensor is not None and PEDALBOARD_AVAILABLE:
            print(f"Applying stem effects for task: {task}")
            try:
                target_np = processed_tensor.squeeze(0).cpu().numpy()
                if target_np.ndim == 1:
                    target_np_for_board = target_np
                elif target_np.shape[0] < target_np.shape[1]:
                    target_np_for_board = target_np.T
                else:
                    target_np_for_board = target_np
                effected_np = effect_board(target_np_for_board, sr)
                if effected_np.ndim == 1:
                    processed_tensor = torch.from_numpy(effected_np).to(device).unsqueeze(0)
                elif effected_np.shape[1] < effected_np.shape[0]:
                    processed_tensor = torch.from_numpy(effected_np.T).to(device)
                else:
                    processed_tensor = torch.from_numpy(effected_np).to(device)
            except Exception as effect_err:
                print(f"Error applying effects: {effect_err}")
                traceback.print_exc()
                processed_tensor = target_tensor
        elif processed_tensor is None:
            raise ValueError("Target tensor None before effects.")

        if processed_tensor.dim() == 1:
            processed_tensor = processed_tensor.unsqueeze(0)

        if trim_silence_enabled and processed_tensor is not None:
            if progress is not None:
                try:
                    progress(0.6, desc="Trimming silence...")
                except Exception as e:
                    print(f"Warning: Progress update failed: {e}")
            if processed_tensor.dim() == 3 and processed_tensor.shape[0] == 1:
                processed_tensor = processed_tensor.squeeze(0)
            processed_tensor = trim_silence_gpu(processed_tensor, sr)

        if progress is not None:
            try:
                progress(0.7, desc="Preparing processed audio...")
            except Exception as e:
                print(f"Warning: Progress update failed: {e}")
        if processed_tensor is not None:
            if processed_tensor.dim() == 3 and processed_tensor.shape[0] == 1:
                processed_tensor = processed_tensor.squeeze(0)
            processed_np = processed_tensor.cpu().permute(1, 0).numpy()
            processed_path = get_unique_filename("processed", OUTPUT_DIR, ext=".wav")
            sf.write(processed_path, processed_np, sr, format="WAV")
            output["processed_audio"] = (processed_np, sr, processed_path)
            print(f"Saved processed audio as wav: {processed_path}")
        else:
            output["error"] = "Processed tensor is None before final output."
            print("Error: Processed tensor is None.")

        output["processing_time"] = time.time() - start_time
        if progress is not None:
            try:
                progress(1.0, desc="Completed!")
            except Exception as e:
                print(f"Warning: Progress update failed: {e}")
        print(f"Processing finished in {output['processing_time']:.2f}s")
        return output

    except Exception as e:
        print(f"Error in process_audio main block: {str(e)}")
        traceback.print_exc()
        output["error"] = str(e)
        output["processing_time"] = time.time() - start_time if 'start_time' in locals() else 0
        return output

def load_blend_track(source, path, saved_stems, *, track_number, stem):
    """Load the track to mix and, for separated songs, its full-song timing reference."""
    if path and source == "Upload New Track" and stem:
        print(f"Preparing Track {track_number} as {stem}...")
        result = process_audio(path, task="remove_vocals" if stem == "instrumental" else "isolate_vocals",
                               model_name=MODELS[0], stem_only=stem)
        if result["error"]:
            raise ValueError(f"Couldn't prepare Track {track_number}: {result['error']}")
        audio, sr = result["selected_stem"]
        guide, _ = librosa.load(path, sr=sr, mono=True)
        return audio, sr, guide
    if path:
        audio, sr = librosa.load(path, sr=None, mono=False)
        return audio.T, sr, None
    saved = saved_stems.get(source)
    if saved is not None:
        audio, sr, _ = saved
        return audio.copy(), sr, None
    raise ValueError(f"Add audio for Track {track_number}.")


# Gradio Interface Helper Functions
def process_track(
    audio_file, task, model_name, apply_effects_chk,
    compression_slider, reverb_slider, distortion_slider, delay_slider, gain_slider,
    mastering_preset_dd, drums_vol, bass_vol, other_vol, vocals_vol,
    trim_silence_chk,
    progress=gr.Progress(track_tqdm=True)
):
    if not audio_file: raise gr.Error("Please upload an audio file!")
    mastering_preset_val = None if mastering_preset_dd == "None" else mastering_preset_dd
    print("\n--- Starting processing ---")
    result = process_audio(
        audio_file=audio_file, task=task, model_name=model_name, apply_effects=apply_effects_chk,
        compression_ratio=compression_slider, reverb_amount=reverb_slider, distortion_amount=distortion_slider,
        delay_amount=delay_slider, gain_db=gain_slider, mastering_preset=mastering_preset_val,
        drums_volume=drums_vol, bass_volume=bass_vol, other_volume=other_vol, vocals_volume=vocals_vol,
        trim_silence_enabled=trim_silence_chk,
        progress=progress
    )
    if result.get("error"):
        raise gr.Error(f"Processing failed: {result['error']}")
    vocals_path = result.get("stem_files", {}).get("vocals", "")
    instrumental_path = result.get("stem_files", {}).get("instrumental")
    
    drums_data = result.get("stem_files", {}).get("drums")
    bass_data = result.get("stem_files", {}).get("bass")
    other_data = result.get("stem_files", {}).get("other")
    vocals_data = result.get("stem_files", {}).get("vocals")

    drums_path = drums_data[2] if drums_data else None
    bass_path = bass_data[2] if bass_data else None
    other_path = other_data[2] if other_data else None
    vocals_path_out = vocals_data[2] if vocals_data else None

    if not instrumental_path and task == "remove_vocals": instrumental_path = result.get("processed_audio", "")
    waveform_vis_path = result.get("visualizations", {}).get("waveform")
    processed_player_audio = result.get("processed_audio")
    if not processed_player_audio or not os.path.exists(processed_player_audio): processed_player_audio = None
    print(f"--- Processing Successful ---")
    return (processed_player_audio, f"{result.get('processing_time', 0):.2f} seconds", waveform_vis_path,
            result.get("processed_audio", ""), vocals_path or "", instrumental_path or "",
            result.get("processed_audio", ""), waveform_vis_path, f"{result.get('processing_time', 0):.2f} seconds",
            drums_path, bass_path, other_path, vocals_path_out)

def update_track_visibility_factory(controls_list, audio_component, is_track1=True):
    def update_track_visibility(track_source, vocals_state, instrumental_state, vocals_path, instrumental_path):
        print(f"Updating track visibility for {'Track 1' if is_track1 else 'Track 2'}: source={track_source}")
        vocals_available = vocals_state is not None and vocals_path is not None
        instrumental_available = instrumental_state is not None and instrumental_path is not None

        audio_update_dict = {"visible": True, "value": None, "label": f"Upload Track {1 if is_track1 else 2}", "interactive": True}
        if track_source == "Upload New Track":
            pass
        elif track_source == "Use Processed Vocals" and vocals_available:
            audio_update_dict["value"] = vocals_path
            audio_update_dict["label"] = "Using Processed Vocals"
            audio_update_dict["interactive"] = False
        elif track_source == "Use Processed Instrumental" and instrumental_available:
            audio_update_dict["value"] = instrumental_path
            audio_update_dict["label"] = "Using Processed Instrumental"
            audio_update_dict["interactive"] = False
        else:
            track_source = "Upload New Track"

        choices = ["Upload New Track"]
        if vocals_available:
            choices.append("Use Processed Vocals")
        if instrumental_available:
            choices.append("Use Processed Instrumental")
        source_radio_update = gr.update(choices=choices, value=track_source)

        final_updates = [
            gr.update(**audio_update_dict),
            source_radio_update
        ] + [gr.update(visible=True, interactive=True) for _ in controls_list]
        return tuple(final_updates)
    return update_track_visibility

# Blend Audio Function with Progress
import io

def save_file(audio_data, filename_prefix):
    if isinstance(audio_data, gr.State):
        audio_data = audio_data.value
    if audio_data and isinstance(audio_data, tuple) and len(audio_data) >= 2:
        np_array, sr = audio_data[0], audio_data[1] # Explicitly get numpy array and sr
        path = get_unique_filename(filename_prefix, OUTPUT_DIR)
        sf.write(path, np_array, sr, format="WAV") # Force WAV format
        print(f"Saved {filename_prefix} to {path}")
        return path
    print(f"Invalid audio data for saving {filename_prefix}")
    return None

def save_file_vocals(audio_data):
    return save_file(audio_data, "vocals")

def save_file_drums(audio_data):
    return save_file(audio_data, "drums")

def save_file_bass(audio_data):
    return save_file(audio_data, "bass")

def save_file_other(audio_data):
    return save_file(audio_data, "other")

def save_file_instrumental(audio_data):
    return save_file(audio_data, "instrumental")

def _as_stereo(audio_data):
    """Return an audio array as samples x stereo channels."""
    audio = np.asarray(audio_data, dtype=np.float32)
    if audio.ndim == 1:
        return np.column_stack([audio, audio])
    if audio.ndim == 2 and audio.shape[0] == 2 and audio.shape[1] > 2:
        audio = audio.T
    if audio.shape[1] == 1:
        return np.repeat(audio, 2, axis=1)
    return audio[:, :2]

def render_stem_mix(vocals_data, drums_data, bass_data, other_data,
                    vocals_volume, drums_volume, bass_volume, other_volume,
                    vocals_mute, drums_mute, bass_mute, other_mute,
                    vocals_solo, drums_solo, bass_solo, other_solo,
                    vocals_pan, drums_pan, bass_pan, other_pan):
    """Render a lightweight stereo mix from separated stem states."""
    entries = [
        ("vocals", vocals_data, vocals_volume, vocals_mute, vocals_solo, vocals_pan),
        ("drums", drums_data, drums_volume, drums_mute, drums_solo, drums_pan),
        ("bass", bass_data, bass_volume, bass_mute, bass_solo, bass_pan),
        ("other", other_data, other_volume, other_mute, other_solo, other_pan),
    ]
    if not any(data for _, data, *_ in entries):
        raise gr.Error("Process a track before using the stem mixer.")

    solo_active = any(solo for _, data, _, mute, solo, _ in entries if data and not mute)
    prepared = []
    max_length = 0
    sample_rate = SAMPLE_RATE
    for name, data, volume, mute, solo, pan in entries:
        if not data or mute or (solo_active and not solo):
            continue
        audio, sr, _ = data
        stereo = _as_stereo(audio)
        sample_rate = sr
        max_length = max(max_length, len(stereo))
        angle = (float(pan) + 1.0) * np.pi / 4.0
        prepared.append((stereo, float(volume), np.cos(angle), np.sin(angle)))

    if not prepared:
        raise gr.Error("All stems are muted. Unmute at least one stem to render a mix.")

    mix = np.zeros((max_length, 2), dtype=np.float32)
    for stereo, volume, left_gain, right_gain in prepared:
        padded = np.zeros_like(mix)
        padded[:len(stereo)] = stereo
        padded[:, 0] *= volume * left_gain
        padded[:, 1] *= volume * right_gain
        mix += padded
    peak = np.max(np.abs(mix))
    if peak > 0.98:
        mix *= 0.98 / peak
    output_path = get_unique_filename("stem_mix", OUTPUT_DIR, ext=".wav")
    sf.write(output_path, mix, sample_rate, format="WAV")
    return output_path, f"Rendered {len(prepared)} stem(s) · {len(mix) / sample_rate:.1f}s"

def apply_mixer_preset(preset):
    presets = {
        "Balanced": ([1.0] * 4, [False] * 4, [False] * 4, [0.0] * 4),
        "Instrumental": ([0.0, 1.0, 1.0, 1.0], [True, False, False, False], [False] * 4, [0.0] * 4),
        "Acapella": ([1.0, 0.0, 0.0, 0.0], [False, True, True, True], [False] * 4, [0.0] * 4),
        "Drum Focus": ([0.65, 1.4, 0.85, 0.8], [False] * 4, [False] * 4, [0.0, 0.0, 0.0, 0.0]),
    }
    volumes, mutes, solos, pans = presets.get(preset, presets["Balanced"])
    return (*volumes, *mutes, *solos, *pans)

def zip_stems(*stem_paths):
    valid_paths = [path for path in stem_paths if path and os.path.exists(path)]
    if not valid_paths:
        raise gr.Error("Process a track before exporting stems.")
    return export_audio(valid_paths, "WAV", OUTPUT_DIR, archive_name="stemxtract_stems")

def export_session(audio_file, model_name, task, target_bpm, pitch_shift, trim_silence, speed_percent=0, *, tempo_mode=None):
    session = {
        "audio_file": audio_file, "model": model_name, "task": task,
        "target_bpm": target_bpm, "pitch_shift": pitch_shift,
        "trim_silence": trim_silence,
        "speed_percent": speed_percent,
    }
    if tempo_mode:
        session["tempo_mode"] = tempo_mode
    path = get_unique_filename("stemxtract_session", OUTPUT_DIR, ext=".json")
    with open(path, "w", encoding="utf-8") as session_file:
        json.dump(session, session_file, indent=2)
    return path

def import_session(session_file, *, include_tempo_mode=False):
    if not session_file:
        raise gr.Error("Choose a StemXtract session file first.")
    try:
        with open(session_file, "r", encoding="utf-8") as source:
            session = json.load(source)
        settings = (session.get("audio_file"), session.get("model", MODELS[0]),
                    session.get("task", "remove_vocals"), session.get("target_bpm", 120),
                    session.get("pitch_shift", 0), session.get("trim_silence", False),
                    session.get("speed_percent", 0))
        if include_tempo_mode:
            return (*settings, session.get("tempo_mode"))
        return settings
    except Exception as e:
        raise gr.Error(f"Could not load session: {str(e)}")

def process_batch(audio_files, model_name, task, progress=gr.Progress(track_tqdm=True)):
    if not audio_files:
        raise gr.Error("Choose at least one audio file for batch processing.")
    output_paths = []
    total = len(audio_files)
    for index, audio_file in enumerate(audio_files):
        progress(index / total, desc=f"Processing {index + 1} of {total}...")
        if Path(audio_file).suffix.lower() in VIDEO_EXTENSIONS:
            try:
                audio_file = extract_video_audio(audio_file, OUTPUT_DIR)
            except (OSError, RuntimeError, ValueError) as error:
                gr.Warning(f"{Path(audio_file).name}: {error}")
                continue
        result = process_audio(audio_file=audio_file, task=task, model_name=model_name)
        if result.get("processed_audio"):
            output_paths.append(result["processed_audio"][2])
    progress(1.0, desc="Batch complete")
    return output_paths

def download_from_youtube(url, progress=gr.Progress()):
    if not url:
        raise gr.Error("Please enter a YouTube URL!")
    
    print(f"Downloading from YouTube: {url}")
    try:
        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': os.path.join(OUTPUT_DIR, '%(title)s.%(ext)s'),
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'wav',
                'preferredquality': '192',
            }],
            # YouTube returns "HTTP Error 403: Forbidden" for requests that don't
            # present a browser-like User-Agent (bot detection). Sending one avoids
            # intermittent download failures without needing cookies.
            'http_headers': {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            },
            'quiet': True,
            'no_warnings': True,
        }
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            filename = ydl.prepare_filename(info)
            # yt-dlp with postprocessor changes extension
            filename = os.path.splitext(filename)[0] + ".wav"
            
        print(f"Downloaded to: {filename}")
        return filename
    except Exception as e:
        print(f"YouTube Download Error: {e}")
        error_text = str(e).lower()
        if "video is not available" in error_text or "video is unavailable" in error_text:
            gr.Warning(
                "That YouTube video is unavailable, private, region-restricted, or was removed. "
                "Try another public video or upload an audio file instead."
            )
        else:
            gr.Warning(
                "YouTube could not provide this audio. Try another public video, run Update "
                "from the StemXtract menu, or upload an audio file instead."
            )
        return None

def get_source_bpm(audio_file):
    if not audio_file or not Path(audio_file).is_file():
        return None
    try:
        audio, sr = librosa.load(audio_file, sr=None, mono=True)
        detected_bpm = detect_tempo(audio, sr, name_for_log="Stretch preview")
        if detected_bpm and np.isfinite(detected_bpm) and detected_bpm > 0:
            return detected_bpm
    except Exception as e:
        print(f"Stretch tempo analysis error: {e}")
    return None


def analyze_stretch_track(audio_file):
    if not audio_file:
        return "Add a song to detect its original BPM."
    detected_bpm = get_source_bpm(audio_file)
    if detected_bpm:
        return f"Original tempo · **{detected_bpm:.1f} BPM**"
    return "Original BPM unavailable. Use 0 to keep the original tempo."

def stretch_single_track(audio_file, target_bpm, pitch_shift, trim_silence_enabled,
                         progress=gr.Progress(track_tqdm=True), *, speed_percent=0):
    """Stretch an audio file by speed or target BPM, preserving its channels."""
    if not audio_file:
        raise gr.Error("Add a song first.")

    try:
        progress(0.1, desc="Loading track...")
        audio, sr = librosa.load(audio_file, sr=None, mono=False)
        if audio.size == 0:
            raise ValueError("The uploaded track is empty.")

        progress(0.25, desc="Detecting tempo...")
        detected_bpm = detect_tempo(librosa.to_mono(audio), sr, name_for_log="Stretch track")
        if detected_bpm is not None and (not np.isfinite(detected_bpm) or detected_bpm <= 0):
            detected_bpm = None
        if speed_percent:
            rate = float(speed_percent) / 100
        elif target_bpm is None or float(target_bpm) == 0:
            rate = 1.0
        else:
            if detected_bpm is None:
                raise gr.Error("Original BPM could not be detected. Use 0 to keep the original tempo.")
            rate = float(target_bpm) / detected_bpm
        if not np.isfinite(rate) or rate <= 0:
            raise gr.Error("Enter a positive tempo.")
        if audio.shape[-1] / rate > max(audio.shape[-1], sr * 1800):
            raise gr.Error("That target would make the edit longer than 30 minutes. Choose a higher BPM.")

        stretched = audio
        if rate != 1.0:
            progress(0.45, desc="Time-stretching...")
            stretched = librosa.effects.time_stretch(audio, rate=rate)

        if pitch_shift:
            progress(0.7, desc="Applying pitch shift...")
            stretched = librosa.effects.pitch_shift(
                stretched, sr=sr, n_steps=float(pitch_shift)
            )

        if trim_silence_enabled:
            progress(0.85, desc="Trimming silence...")
            stretched = trim_silence_gpu(torch.from_numpy(stretched), sr).numpy()

        output_path = get_unique_filename("stretched", OUTPUT_DIR, ext=".wav")
        sf.write(output_path, stretched.T, sr, format="WAV")
        progress(1.0, desc="Stretch complete")
        original_bpm = f"{detected_bpm:.1f} BPM" if detected_bpm else "Unavailable"
        tempo_change = "Original tempo"
        if detected_bpm:
            tempo_change = f"{original_bpm} → {detected_bpm * rate:.1f} BPM"
        elif rate != 1.0:
            tempo_change = f"{rate:.0%} speed"
        status = f"{tempo_change} · {audio.shape[-1] / sr:.1f}s → {stretched.shape[-1] / sr:.1f}s"
        return output_path, original_bpm, status
    except gr.Error:
        raise
    except Exception as e:
        print(f"Single-track stretch error: {e}")
        traceback.print_exc()
        raise gr.Error(f"Stretching failed: {str(e)}")

def operation_status(elem_id):
    return gr.HTML('<div class="operation-feedback" role="status" aria-live="polite"></div>',
                   elem_id=elem_id, container=False)


def download_format():
    return gr.Dropdown(AUDIO_FORMATS, value=DEFAULT_AUDIO_FORMAT, label="Format",
                       scale=0, min_width=115, filterable=False)


DOWNLOAD_AUDIO = """(file) => {
    if (file?.url) {
        const link = document.createElement("a");
        link.href = file.url;
        link.download = file.orig_name || "stemxtract-export";
        document.body.append(link);
        link.click();
        link.remove();
    }
    return [];
}"""


def run_with_feedback(button, status, message, *, fn, inputs, outputs, api_name=None, trigger=None):
    selector = json.dumps(f"#{status.elem_id} .operation-feedback")

    def update_status(text):
        return f"""() => {{
            const status = document.querySelector({selector});
            if (status) status.textContent = {json.dumps(text)};
            return [];
        }}"""

    started = (trigger or button.click)(
        fn=lambda: None, js=update_status(message), show_progress="hidden", queue=False, api_name=False,
    )
    job = started.success(
        fn=fn, inputs=inputs, outputs=outputs, api_name=api_name,
        show_progress="hidden", concurrency_id="studio-render",
    )
    job.then(fn=None, js=update_status(""), show_progress="hidden", queue=False, api_name=False)
    return job


def scroll_to_step(elem_id, *, close_editor=False):
    before_scroll = "window.stemXtractVocalEditor?.close();" if close_editor else ""
    return f"""() => {{
        {before_scroll}
        requestAnimationFrame(() => {{
            const step = document.getElementById({json.dumps(elem_id)});
            if (step?.getClientRects().length) {{
                const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
                step.scrollIntoView({{ behavior: reducedMotion ? "instant" : "smooth", block: "nearest" }});
            }}
        }});
        return [];
    }}"""


def create_interface():
    styles = Path(__file__).with_name("studio.css")
    editor_js = Path(__file__).with_name("vocal_editor.js").read_text(encoding="utf-8")
    with gr.Blocks(title="StemXtract", css_paths=styles, js=editor_js) as app:
        extracted_vocals_state = gr.State(None)
        extracted_instrumental_state = gr.State(None)
        extracted_drums_state = gr.State(None)
        extracted_bass_state = gr.State(None)
        extracted_other_state = gr.State(None)
        processed_vocals_path = gr.State(None)
        processed_instrumental_path = gr.State(None)
        tempo_original = gr.State(None)
        tempo_edited = gr.State(None)
        tempo_api_speed = gr.Number(label="Speed", value=75, visible=False)
        vocal_edit_session = gr.State(None)
        blend_source_choices = ["Upload New Track", "Use Processed Vocals", "Use Processed Instrumental"]
        track1_source = gr.Radio(blend_source_choices, label="Track 1 source", value="Upload New Track", visible=False)
        track2_source = gr.Radio(blend_source_choices, label="Track 2 source", value="Upload New Track", visible=False)
        track1_use_as_is = gr.Checkbox(label="Use Track 1 as-is", value=False, visible=False)
        track2_use_as_is = gr.Checkbox(label="Use Track 2 as-is", value=False, visible=False)
        # Preserve the file outputs returned by the existing split and tempo API endpoints.
        legacy_vocals_download = gr.DownloadButton("Download vocals", visible=False)
        legacy_instrumental_download = gr.DownloadButton("Download instrumental", visible=False)
        legacy_zip_download = gr.DownloadButton("Download all tracks (.zip)", visible=False)
        legacy_tempo_download = gr.DownloadButton("Download edited track", visible=False)

        # Keep the existing mixer, session, and batch endpoints available to API clients.
        mixer_presets = gr.Dropdown(
            ["Balanced", "Instrumental", "Acapella", "Drum Focus"],
            value="Balanced", label="Mix preset", visible=False,
        )
        mixer_stems = ("Vocals", "Drums", "Bass", "Other")
        mixer_controls = [
            *[gr.Slider(0, 2, value=1, step=.05, label=f"{stem} level", visible=False) for stem in mixer_stems],
            *[gr.Checkbox(label="Mute", value=False, visible=False) for _ in mixer_stems],
            *[gr.Checkbox(label="Solo", value=False, visible=False) for _ in mixer_stems],
            *[gr.Slider(-1, 1, value=0, step=.05, label=f"{stem} pan", visible=False) for stem in mixer_stems],
        ]
        mixer_output = gr.Audio(label="Stereo mix", type="filepath", interactive=False,
                                show_download_button=False, visible=False)
        mixer_time = gr.Textbox(label="Render details", interactive=False, visible=False)
        session_file_output = gr.File(label="Session file", interactive=False, visible=False)
        session_import_file = gr.File(label="Import Session (.json)", type="filepath", visible=False)
        batch_files = gr.File(label="Batch audio or video files", file_count="multiple",
                              file_types=["audio", *VIDEO_EXTENSIONS], type="filepath", visible=False)
        batch_output = gr.File(label="Batch outputs", file_count="multiple", type="filepath",
                               interactive=False, visible=False)

        meter_levels = (14, 18, 10, 25, 41, 61, 40, 24, 17, 33, 48, 74, 90,
                        64, 39, 27, 20, 37, 56, 71, 52, 31, 19, 38, 59, 83,
                        68, 48, 35, 23, 37, 54, 71, 49, 28, 16, 30, 46, 25, 12)
        meter = "".join(f'<i style="--level:{level}%"></i>' for level in meter_levels)
        gr.HTML(f"""
            <header class="studio-masthead">
                <div class="studio-lockup">
                    <span class="studio-mark" aria-hidden="true"><i></i><i></i><i></i></span>
                    <h1>Stem<span>X</span>tract</h1>
                    <p>Split a song. Change its tempo.</p>
                </div>
                <div class="studio-signal" aria-hidden="true">{meter}</div>
            </header>
        """, container=False)

        with gr.Row(elem_id="studio-deck"):
            with gr.Column(scale=1, min_width=272, elem_id="source-deck"):
                gr.Markdown("## Add a song", elem_classes=["deck-heading"])
                audio_input = gr.Audio(
                    sources=["upload"], type="filepath", label="Original audio",
                    show_label=False, elem_id="source-audio", show_download_button=False,
                )
                gr.Markdown("MP3, WAV, FLAC, AAC", elem_classes=["source-formats"])
                with gr.Accordion("Extract audio from video", open=False):
                    video_upload = gr.File(label="Video file", file_types=list(VIDEO_EXTENSIONS), type="filepath")
                    video_status = operation_status("video-extraction-status")
                    extracted_video_audio = gr.State(None)
                    with gr.Row(visible=False, elem_classes=["result-actions"]) as video_result:
                        video_format = download_format()
                        video_download = gr.Button("Download extracted audio")
                    video_export_status = operation_status("video-export-status")
                with gr.Accordion("Use a YouTube link", open=False):
                    youtube_url = gr.Textbox(label="YouTube URL", placeholder="Paste a video link")
                    yt_download_btn = gr.Button("Load audio")

            with gr.Column(scale=2, min_width=320, elem_id="work-deck"):
                with gr.Tabs(selected="split", elem_id="workflow-tabs"):
                    with gr.Tab("Split song", id="split"):
                        gr.Markdown("## Separate vocals and instruments", elem_classes=["deck-heading"])
                        gr.Markdown("Get the vocals on their own, a backing track, or the individual parts.",
                                    elem_classes=["deck-copy"])
                        process_btn = gr.Button("Split song", variant="primary", size="lg")
                        split_busy = operation_status("split-status")
                        with gr.Accordion("Advanced settings", open=False):
                            model_dropdown = gr.Dropdown(choices=MODELS, label="Separation model", value="htdemucs")
                            task_dropdown = gr.Dropdown(
                                choices=[("Instrumental", "remove_vocals"), ("Vocals only", "isolate_vocals"),
                                         ("Custom stem mix", "mix_stems")],
                                label="Custom render", value="remove_vocals",
                            )
                            trim_silence_chk = gr.Checkbox(label="Trim silence", value=False)
                            # Stem Effects Section
                            with gr.Accordion("Stem Effects", open=False) as stem_effects_accordion:
                                gr.HTML('<div class="effects-header">Stem Effects</div>')
                                gr.Markdown("Apply effects to the output of the AI separation process.", elem_classes=["note-text"])
                                # Container for 'mix_stems' controls
                                with gr.Group(visible=(task_dropdown.value == "mix_stems")) as mix_stems_controls:
                                    gr.Markdown("#### Mix Stem Volumes", elem_classes=["note-text"])
                                    drums_vol = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="Drums Volume")
                                    bass_vol = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="Bass Volume")
                                    other_vol = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="Other Volume")
                                    vocals_vol = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="Vocals Volume")
                                # Container for 'remove_vocals' (Instrumental) controls
                                with gr.Group(visible=(task_dropdown.value == "remove_vocals")) as instrumental_effects_controls:
                                    gr.Markdown("#### Instrumental Effects", elem_classes=["note-text"])
                                    instrumental_volume = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="Volume")
                                    instrumental_low_gain = gr.Slider(-12.0, 12.0, value=0.0, step=0.5, label="Low Gain (dB)")
                                    instrumental_high_gain = gr.Slider(-12.0, 12.0, value=0.0, step=0.5, label="High Gain (dB)")
                                    instrumental_reverb = gr.Slider(0.0, 1.0, value=0.0, step=0.01, label="Reverb Amount")
                                # Container for 'isolate_vocals' controls
                                with gr.Group(visible=(task_dropdown.value == "isolate_vocals")) as vocal_effects_controls:
                                    gr.Markdown("#### Vocal Effects", elem_classes=["note-text"])
                                    vocal_volume = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="Volume")
                                    vocal_low_gain = gr.Slider(-12.0, 12.0, value=0.0, step=0.5, label="Low Gain (dB)")
                                    vocal_high_gain = gr.Slider(-12.0, 12.0, value=0.0, step=0.5, label="High Gain (dB)")
                                    vocal_reverb = gr.Slider(0.0, 1.0, value=0.0, step=0.01, label="Reverb Amount")

                        with gr.Column(visible=False, elem_id="split-results") as split_results:
                            gr.Markdown("### Your tracks", elem_classes=["deck-heading"])
                            with gr.Row(elem_classes=["result-actions"]):
                                split_format = download_format()
                                download_all_btn = gr.Button("Download all tracks (.zip)")
                            split_export_status = operation_status("split-export-status")
                            with gr.Row(elem_classes=["take-pair"]):
                                with gr.Column(min_width=205, elem_classes=["studio-take", "vocal-take"]):
                                    gr.Markdown("#### Vocals only")
                                    out_vocals = gr.Audio(type="filepath", interactive=False, show_label=False,
                                                           label="Vocals only", show_download_button=False)
                                    download_vocals_btn = gr.Button("Download vocals", size="sm")
                                with gr.Column(min_width=205, elem_classes=["studio-take", "instrumental-take"]):
                                    gr.Markdown("#### Instrumental")
                                    out_instrumental = gr.Audio(type="filepath", interactive=False, show_label=False,
                                                                 label="Instrumental", show_download_button=False)
                                    download_instrumental_btn = gr.Button("Download instrumental", size="sm")
                            with gr.Accordion("Individual tracks", open=False):
                                with gr.Row():
                                    with gr.Column():
                                        out_drums = gr.Audio(label="Drums", type="filepath", interactive=False,
                                                             show_download_button=False)
                                        download_drums_btn = gr.Button("Download drums", size="sm")
                                    with gr.Column():
                                        out_bass = gr.Audio(label="Bass", type="filepath", interactive=False,
                                                            show_download_button=False)
                                        download_bass_btn = gr.Button("Download bass", size="sm")
                                    with gr.Column():
                                        out_other = gr.Audio(label="Other instruments", type="filepath", interactive=False,
                                                             show_download_button=False)
                                        download_other_btn = gr.Button("Download other instruments", size="sm")
                            with gr.Accordion("Custom render preview", open=False):
                                final_audio_player = gr.Audio(label="Custom render", type="filepath", interactive=False,
                                                              show_download_button=False)
                                download_render_btn = gr.Button("Download custom render", size="sm")
                                final_time_text = gr.Textbox(label="Processing time", interactive=False)

                    with gr.Tab("Change tempo", id="tempo"):
                        gr.Markdown("## Change the speed", elem_classes=["deck-heading"])
                        gr.Markdown("Slow down or speed up a track and keep it in the same key.",
                                    elem_classes=["deck-copy"])
                        stretch_detected_bpm = gr.Markdown("Add a song to detect its original BPM.",
                                                           elem_classes=["tempo-readout"])
                        stretch_mode = gr.Radio(
                            choices=[("BPM slider", "slider"), ("Exact BPM", "bpm")],
                            value="slider", label="Tempo mode", elem_id="tempo-speeds",
                        )
                        stretch_bpm = gr.Slider(0, 200, value=0, step=1, label="Target BPM",
                                                info="0 keeps the original tempo.")
                        stretch_target_bpm = gr.Number(label="Target BPM", value=120, minimum=0,
                                                       maximum=300, precision=1, visible=False)
                        with gr.Accordion("Pitch and trimming", open=False):
                            stretch_pitch_shift = gr.Slider(-12, 12, value=0, step=1, label="Change key (semitones)")
                            stretch_trim_silence = gr.Checkbox(label="Trim silence", value=False)
                        stretch_btn = gr.Button("Apply tempo", variant="primary", size="lg")
                        tempo_busy = operation_status("tempo-status")
                        with gr.Column(visible=False, elem_id="tempo-results") as tempo_results:
                            stretch_status = gr.Markdown(elem_classes=["tempo-readout"])
                            with gr.Row(elem_classes=["result-actions"]):
                                tempo_ab = gr.Radio(["Original", "New tempo"], value="New tempo",
                                                    label="Preview", elem_id="tempo-ab")
                                tempo_format = download_format()
                                tempo_download = gr.Button("Download edited track")
                            tempo_export_status = operation_status("tempo-export-status")
                            stretch_output = gr.Audio(label="Tempo preview", type="filepath", interactive=False,
                                                     show_download_button=False)

                    with gr.Tab("Blend two songs", id="blend"):
                        with gr.Column(elem_id="blend-workspace"):
                            with gr.Column(elem_id="blend-source-step"):
                                gr.Markdown("## 1. Upload two tracks to mix", elem_classes=["deck-heading"])
                                with gr.Row(elem_classes=["take-pair"]):
                                    with gr.Column(min_width=205, elem_classes=["studio-take", "vocal-take"]):
                                        gr.Markdown("#### Track 1 · Backing track")
                                        gr.Markdown("We'll remove the vocals from this song.", elem_classes=["deck-copy"])
                                        track1_upload = gr.Audio(sources=["upload"], type="filepath", label="Track 1",
                                                                 show_label=False, show_download_button=False)
                                    with gr.Column(min_width=205, elem_classes=["studio-take", "instrumental-take"]):
                                        gr.Markdown("#### Track 2 · Vocals")
                                        gr.Markdown("We'll isolate the vocals from this song.", elem_classes=["deck-copy"])
                                        track2_upload = gr.Audio(sources=["upload"], type="filepath", label="Track 2",
                                                                 show_label=False, show_download_button=False)

                            with gr.Column(visible=False, elem_id="blend-controls-step") as blend_controls:
                                gr.Markdown("## 2. Blend the tracks", elem_classes=["deck-heading"])
                                gr.Markdown("StemXtract prepares both tracks and blends them. Tempo matching is on by default.",
                                            elem_classes=["deck-copy"])
                                blend_btn = gr.Button("Blend tracks", variant="primary", size="lg")
                                blend_busy = operation_status("blend-status")
                                with gr.Accordion("Blend settings", open=False):
                                    with gr.Row():
                                        track1_volume = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="Track 1 volume")
                                        track2_volume = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="Track 2 volume")
                                    match_tempo = gr.Checkbox(label="Match Track 1 tempo", value=True)
                                    offset_ms = gr.Slider(-500, 500, value=0, step=10, label="Track 2 offset (ms)")
                                    with gr.Accordion("Track Effects", open=False):
                                        with gr.Row():
                                            with gr.Column(scale=1):
                                                gr.Markdown("#### Track 1 Effects", elem_classes=["note-text"])
                                                track1_low_gain = gr.Slider(-12.0, 12.0, value=0.0, step=0.5, label="Low Gain")
                                                track1_high_gain = gr.Slider(-12.0, 12.0, value=0.0, step=0.5, label="High Gain")
                                                track1_threshold = gr.Slider(-60.0, 0.0, value=-20.0, step=1, label="Comp Threshold")
                                                track1_ratio = gr.Slider(1.0, 10.0, value=1.0, step=0.1, label="Comp Ratio")
                                                track1_attack = gr.Slider(1.0, 100.0, value=5.0, step=1, label="Comp Attack (ms)")
                                                track1_release = gr.Slider(10.0, 500.0, value=50.0, step=10, label="Comp Release (ms)")
                                                track1_reverb_room = gr.Slider(0.0, 1.0, value=0.0, step=0.01, label="Reverb Room")
                                                track1_reverb_decay = gr.Slider(0.1, 10.0, value=1.0, step=0.1, label="Reverb Damping")
                                                track1_reverb_wetdry = gr.Slider(0.0, 1.0, value=0.0, step=0.01, label="Reverb Amount")
                                                track1_delay_time = gr.Slider(0.01, 2.0, value=0.25, step=0.01, label="Delay Time (s)")
                                                track1_delay_feedback = gr.Slider(0.0, 0.9, value=0.3, step=0.01, label="Delay Feedback")
                                                track1_delay_wetdry = gr.Slider(0.0, 1.0, value=0.0, step=0.01, label="Delay Amount")
                                            with gr.Column(scale=1):
                                                gr.Markdown("#### Track 2 Effects", elem_classes=["note-text"])
                                                track2_low_gain = gr.Slider(-12.0, 12.0, value=0.0, step=0.5, label="Low Gain")
                                                track2_high_gain = gr.Slider(-12.0, 12.0, value=0.0, step=0.5, label="High Gain")
                                                track2_threshold = gr.Slider(-60.0, 0.0, value=-20.0, step=1, label="Comp Threshold")
                                                track2_ratio = gr.Slider(1.0, 10.0, value=1.0, step=0.1, label="Comp Ratio")
                                                track2_attack = gr.Slider(1.0, 100.0, value=5.0, step=1, label="Comp Attack (ms)")
                                                track2_release = gr.Slider(10.0, 500.0, value=50.0, step=10, label="Comp Release (ms)")
                                                track2_reverb_room = gr.Slider(0.0, 1.0, value=0.0, step=0.01, label="Reverb Room")
                                                track2_reverb_decay = gr.Slider(0.1, 10.0, value=1.0, step=0.1, label="Reverb Damping")
                                                track2_reverb_wetdry = gr.Slider(0.0, 1.0, value=0.0, step=0.01, label="Reverb Amount")
                                                track2_delay_time = gr.Slider(0.01, 2.0, value=0.25, step=0.01, label="Delay Time (s)")
                                                track2_delay_feedback = gr.Slider(0.0, 0.9, value=0.3, step=0.01, label="Delay Feedback")
                                                track2_delay_wetdry = gr.Slider(0.0, 1.0, value=0.0, step=0.01, label="Delay Amount")
                                reset_blend_button = gr.Button("Start over", size="sm", scale=0)
                                blend_time = gr.Markdown(elem_classes=["deck-copy"])
                            with gr.Column(visible=False, elem_id="blend-result-step") as blend_result:
                                gr.Markdown("## 3. Listen to your blend", elem_classes=["deck-heading"])
                                gr.HTML(VOCAL_EDITOR, elem_id="vocal-editor", container=False)
                                with gr.Accordion("Automatic blend", open=True):
                                    blend_output = gr.Audio(label="Automatic blend", type="filepath", interactive=False,
                                                            show_download_button=False, elem_id="automatic-blend")
                                    with gr.Row(elem_classes=["result-actions"]):
                                        blend_format = download_format()
                                        blend_download = gr.Button("Download automatic blend")
                                    blend_export_status = operation_status("blend-export-status")
                                editor_backing = gr.Audio(visible=False, interactive=False)
                                editor_vocal = gr.Audio(visible=False, interactive=False)
                                editor_info = gr.Textbox(visible=False)
                                editor_request = gr.Textbox(elem_id="vocal-edit-request", show_label=False, container=False)
                                editor_submit = gr.Button("Apply vocal edit", elem_id="vocal-edit-submit")
                                editor_adjusted = gr.Audio(visible=False, interactive=False)
                                editor_response = gr.Textbox(visible=False)
                                editor_export_request = gr.Textbox(elem_id="vocal-export-request",
                                                                  show_label=False, container=False)
                                editor_export_submit = gr.Button("Download adjusted mix", elem_id="vocal-export-submit")
                                editor_export_file = gr.File(visible=False)
                                editor_export_response = gr.Textbox(visible=False)
        with gr.Accordion("About Demucs", open=False, elem_id="studio-credits"):
            gr.Markdown(r"""
                This application utilizes the powerful Demucs library for music source separation. Please cite the relevant papers if you use results from this tool in your work (https://github.com/adefossez/demucs):

                ```bibtex
                @inproceedings{rouard2022hybrid,
                  title={Hybrid Transformers for Music Source Separation},
                  author={Rouard, Simon and Massa, Francisco and D{\'e}fossez, Alexandre},
                  booktitle={ICASSP 23},
                  year={2023}
                }
                ```
                ```bibtex
                @inproceedings{defossez2021hybrid,
                  title={Hybrid Spectrogram and Waveform Source Separation},
                  author={D{\'e}fossez, Alexandre},
                  booktitle={Proceedings of the ISMIR 2021 Workshop on Music Source Separation},
                  year={2021}
                }
                ```
                Demucs is released under the MIT license.
            """)

        # --- Event Handlers ---
        # (Define helper functions FIRST)

        def update_stem_effects_visibility(selected_task):
            is_mix = selected_task == "mix_stems"; is_instrumental = selected_task == "remove_vocals"; is_vocals = selected_task == "isolate_vocals" #
            return { mix_stems_controls: gr.update(visible=is_mix), instrumental_effects_controls: gr.update(visible=is_instrumental), vocal_effects_controls: gr.update(visible=is_vocals), stem_effects_accordion: gr.update(visible=True) } #


        yt_download_btn.click(
            fn=download_from_youtube,
            inputs=[youtube_url],
            outputs=[audio_input],
            api_name="download_youtube",
        )

        def load_uploaded_video(video_file):
            if video_file:
                try:
                    path = extract_video_audio(video_file, OUTPUT_DIR)
                    return path, path, gr.update(visible=True)
                except (OSError, RuntimeError, ValueError) as error:
                    gr.Warning(str(error))
            return gr.skip(), None, gr.update(visible=False)

        run_with_feedback(
            video_upload, video_status, "Extracting audio from video…",
            fn=load_uploaded_video, inputs=[video_upload],
            outputs=[audio_input, extracted_video_audio, video_result], api_name=False, trigger=video_upload.upload,
        )
        video_upload.clear(
            fn=lambda: (None, gr.update(visible=False)),
            outputs=[extracted_video_audio, video_result], queue=False, api_name=False,
        )

        stretch_mode.change(
            fn=lambda mode: (gr.update(visible=mode == "slider"), gr.update(visible=mode == "bpm")),
            inputs=stretch_mode,
            outputs=[stretch_bpm, stretch_target_bpm],
            queue=False, api_name=False,
        )

        def apply_tempo(audio_file, target_bpm, pitch_shift, trim_silence, speed_percent,
                        progress=gr.Progress(track_tqdm=True)):
            path, _, summary = stretch_single_track(
                audio_file, target_bpm, pitch_shift, trim_silence, progress, speed_percent=speed_percent,
            )
            return (path, gr.update(value=path, interactive=True), summary, audio_file, path,
                    gr.update(visible=True), "New tempo")

        def apply_tempo_from_ui(audio_file, target_bpm, pitch_shift, trim_silence, slider_bpm, mode,
                                progress=gr.Progress(track_tqdm=True)):
            bpm = slider_bpm if mode == "slider" else target_bpm
            return apply_tempo(audio_file, bpm, pitch_shift, trim_silence, 0, progress)

        tempo_inputs = [audio_input, stretch_target_bpm, stretch_pitch_shift, stretch_trim_silence]
        tempo_outputs = [stretch_output, legacy_tempo_download, stretch_status, tempo_original, tempo_edited,
                         tempo_results, tempo_ab]
        run_with_feedback(
            stretch_btn, tempo_busy, "Applying tempo…",
            fn=apply_tempo_from_ui,
            inputs=[*tempo_inputs, stretch_bpm, stretch_mode],
            outputs=tempo_outputs, api_name=False,
        )
        gr.on(
            triggers=[], fn=apply_tempo, inputs=[*tempo_inputs, tempo_api_speed],
            outputs=tempo_outputs, api_name="apply_tempo", concurrency_id="studio-render",
        )
        gr.on(
            triggers=[],
            fn=stretch_single_track,
            inputs=tempo_inputs,
            outputs=[stretch_output, stretch_detected_bpm, stretch_status],
            api_name="stretch_single_track",
            concurrency_id="studio-render",
        )

        tempo_ab.input(
            fn=lambda take, original, edited: original if take == "Original" else edited,
            inputs=[tempo_ab, tempo_original, tempo_edited],
            outputs=stretch_output,
            queue=False,
        )

        audio_input.change(
            fn=analyze_stretch_track,
            inputs=audio_input,
            outputs=stretch_detected_bpm,
            show_progress="hidden",
        )

        stem_states = [extracted_vocals_state, extracted_instrumental_state, extracted_drums_state,
                       extracted_bass_state, extracted_other_state, processed_vocals_path, processed_instrumental_path]

        def clear_song_results():
            return (gr.update(visible=False),) * 2 + (None,) * (len(stem_states) + 2)

        audio_input.change(
            fn=clear_song_results,
            outputs=[split_results, tempo_results, *stem_states, tempo_original, tempo_edited],
            show_progress="hidden",
            concurrency_id="studio-render",
            api_name=False,
        )

        gr.on(
            triggers=[], fn=apply_mixer_preset, inputs=[mixer_presets], outputs=mixer_controls,
            api_name="apply_mixer_preset",
        )
        gr.on(
            triggers=[], fn=render_stem_mix,
            inputs=[extracted_vocals_state, extracted_drums_state, extracted_bass_state,
                    extracted_other_state, *mixer_controls],
            outputs=[mixer_output, mixer_time], api_name="render_stem_mix",
            concurrency_id="studio-render",
        )

        session_settings = [audio_input, model_dropdown, task_dropdown, stretch_target_bpm,
                            stretch_pitch_shift, stretch_trim_silence]

        gr.on(
            triggers=[], fn=export_session, inputs=[*session_settings, tempo_api_speed],
            outputs=session_file_output, api_name="export_session",
        )
        gr.on(
            triggers=[], fn=import_session, inputs=session_import_file,
            outputs=[*session_settings, tempo_api_speed], api_name="import_session",
        )
        gr.on(
            triggers=[], fn=process_batch, inputs=[batch_files, model_dropdown, task_dropdown],
            outputs=[batch_output], api_name="process_batch", concurrency_id="studio-render",
        )

        def process_track_wrapper(
            audio_file, task, model_name, drums_vol, bass_vol, other_vol, vocals_vol,
            instrumental_volume, instrumental_low_gain, instrumental_high_gain, instrumental_reverb,
            vocal_volume, vocal_low_gain, vocal_high_gain, vocal_reverb, trim_silence_chk,
            progress=gr.Progress(track_tqdm=True), *, legacy_downloads=True,
        ):
            if not audio_file:
                raise gr.Error("Please upload an audio file!")
            print("\n--- Starting processing ---")
            result = process_audio(
                audio_file=audio_file, task=task, model_name=model_name,
                drums_volume=drums_vol, bass_volume=bass_vol, other_volume=other_vol, vocals_volume=vocals_vol,
                instrumental_volume=instrumental_volume, instrumental_low_gain=instrumental_low_gain,
                instrumental_high_gain=instrumental_high_gain, instrumental_reverb=instrumental_reverb,
                vocal_volume=vocal_volume, vocal_low_gain=vocal_low_gain,
                vocal_high_gain=vocal_high_gain, vocal_reverb=vocal_reverb,
                trim_silence_enabled=trim_silence_chk,
                progress=progress
            )
            if result.get("error"):
                raise gr.Error(f"Processing failed: {result['error']}")
            processed_data = result.get("processed_audio")
            
            # Extract stem data (numpy, sr, path)
            drums_data = result.get("stem_files", {}).get("drums")
            bass_data = result.get("stem_files", {}).get("bass")
            other_data = result.get("stem_files", {}).get("other")
            vocals_data = result.get("stem_files", {}).get("vocals")
            instrumental_data = result.get("stem_files", {}).get("instrumental")
            
            drums_path = drums_data[2] if drums_data else None
            bass_path = bass_data[2] if bass_data else None
            other_path = other_data[2] if other_data else None
            vocals_path = vocals_data[2] if vocals_data else None
            instrumental_path = instrumental_data[2] if instrumental_data else None

            audio_player_output = processed_data[2] if processed_data else None  # Use path
            state_values = (
                audio_player_output, f"{result.get('processing_time', 0):.2f}s",
                vocals_data, instrumental_data,
                drums_data, bass_data, other_data,
                vocals_path, instrumental_path,
            )
            previews = (
                drums_path, bass_path, other_path, vocals_path, instrumental_path,
                gr.update(visible=True),
            )
            print("--- Processing Successful ---")
            if not legacy_downloads:
                return (*state_values, *previews)
            try:
                archive = zip_stems(vocals_path, drums_path, bass_path, other_path, instrumental_path)
            except OSError as error:
                print(f"Could not prepare stem archive: {error}")
                gr.Warning("The ZIP could not be prepared. You can still download individual tracks.")
                archive = None
            return (
                *state_values,
                gr.update(value=vocals_path, interactive=bool(vocals_path)),
                gr.update(value=instrumental_path, interactive=bool(instrumental_path)),
                gr.update(value=archive, interactive=bool(archive)),
                *previews,
            )

        # ---Blend_audio_helper function ---
        # --- Modify blend_audio_helper ---
        def blend_audio_helper(
            # --- Arguments ---
            track1_source, track1_upload, track1_vol, track1_low_gain, track1_high_gain,
            track1_threshold, track1_ratio, track1_attack, track1_release, track1_reverb_room, track1_reverb_decay, track1_reverb_wetdry,
            track1_delay_time, track1_delay_feedback, track1_delay_wetdry,
            track2_source, track2_upload, track2_vol, track2_low_gain, track2_high_gain,
            track2_threshold, track2_ratio, track2_attack, track2_release,
            track2_reverb_room, track2_reverb_decay, track2_reverb_wetdry,
            track2_delay_time, track2_delay_feedback, track2_delay_wetdry,
            match_tempo_chk, offset_ms,
            processed_vocals_state, processed_instrumental_state,
            track1_use_as_is, track2_use_as_is, *, include_editor=False,
        ):
            print("\n--- Inside Core blend_audio Function ---")
            # --- REMOVE ALL 'if progress:' BLOCKS and 'progress.tqdm' LOOPS ---
            try:
                start_time = time.time()
                sr_for_processing = SAMPLE_RATE
                blended_path_result, blended_audio_np, blended_sr = None, None, None
                track1_board, track2_board = None, None

                saved_stems = {"Use Processed Vocals": processed_vocals_state,
                               "Use Processed Instrumental": processed_instrumental_state}
                track1_np, sr1, track1_guide = load_blend_track(
                    track1_source, track1_upload, saved_stems, track_number=1,
                    stem=None if track1_use_as_is else "instrumental",
                )
                track2_np, sr2, track2_guide = load_blend_track(
                    track2_source, track2_upload, saved_stems, track_number=2,
                    stem=None if track2_use_as_is else "vocals",
                )

                if sr1 != sr_for_processing:
                    track1_np = librosa.resample(track1_np, orig_sr=sr1, target_sr=sr_for_processing, axis=0)
                    sr1 = sr_for_processing
                if sr2 != sr_for_processing:
                    track2_np = librosa.resample(track2_np, orig_sr=sr2, target_sr=sr_for_processing, axis=0)
                    sr2 = sr_for_processing

                # Full songs give a steadier timing reference than isolated vocals.
                reference1 = track1_guide if track1_guide is not None else track1_np
                reference2 = track2_guide if track2_guide is not None else track2_np
                guide_rate = 1.0
                if match_tempo_chk:
                    t1_tempo = detect_tempo(reference1, sr1, name_for_log="Track 1")
                    t2_tempo = detect_tempo(reference2, sr2, name_for_log="Track 2")
                    if t1_tempo and t2_tempo and abs(t1_tempo - t2_tempo) > 1.0:
                        stretched, _ = time_stretch_audio(track2_np, sr2, t1_tempo, t2_tempo,
                                                         name_for_log="Track 2")
                        if stretched is not None and len(stretched):
                            guide_rate = len(track2_np) / len(stretched) if track2_guide is not None else 1.0
                            track2_np = stretched

                beat_shift = find_beat_shift(reference1, sr1, track2_np, sr2,
                                             track2_guide=track2_guide, guide_rate=guide_rate)
                manual_shift = int(offset_ms / 1000 * sr2)
                if not include_editor:
                    track2_np = shift_audio(shift_audio(track2_np, beat_shift), manual_shift)

                if PEDALBOARD_AVAILABLE:
                    # (Keep effect board preparation logic)
                    board1_fx = []; # ... add effects based on inputs ...
                    if track1_vol != 1.0: board1_fx.append(Gain(gain_db=20 * np.log10(track1_vol)))
                    if track1_low_gain != 0: board1_fx.append(LowShelfFilter(gain_db=track1_low_gain))
                    # ... (add other track 1 effects) ...
                    if len(board1_fx) > 0: track1_board = Pedalboard(board1_fx)

                    board2_fx = []; # ... add effects based on inputs ...
                    if track2_vol != 1.0: board2_fx.append(Gain(gain_db=20 * np.log10(track2_vol)))
                    if track2_low_gain != 0: board2_fx.append(LowShelfFilter(gain_db=track2_low_gain))
                    # ... (add other track 2 effects) ...
                    if len(board2_fx) > 0: track2_board = Pedalboard(board2_fx)
                    print("Effects prepared (if any).")
                else: print("Pedalboard not available, skipping effects.")

                prepared = None
                if include_editor:
                    track1_np = apply_blend_effects(track1_np, sr1, track1_board)
                    track2_np = apply_blend_effects(track2_np, sr2, track2_board)
                    vocal_shift = beat_shift + manual_shift
                    prepared = (track1_np, track2_np, sr2, vocal_shift)
                    track1_board = track2_board = None
                    track2_np = shift_audio(track2_np, vocal_shift)

                # --- Stage 6: Blending Tracks ---
                # (Keep the core blending logic, remove progress loops)
                print("Blending tracks...")
                blended_output_path = get_unique_filename("blend", OUTPUT_DIR, ext=".wav")
                blended_path_result, blended_audio_np, blended_sr = blend_tracks(
                    track1_np=track1_np, sr1=sr1, track1_vol=1.0, track1_effects_board=track1_board,
                    track2_np=track2_np, sr2=sr2, track2_vol=1.0, track2_effects_board=track2_board,
                    output_path=blended_output_path
                )
                if blended_path_result is None: raise RuntimeError("blend_tracks failed.")
                print(f"Blending successful. Output: {blended_path_result}")

                # --- Final Steps ---
                processing_time = time.time() - start_time
                print(f"Core blend_audio_helper finished in {processing_time:.2f}s")
                return blended_path_result, f"{processing_time:.2f} seconds", prepared

            except Exception as e:
                print(f"Error in blend_audio_helper: {e}")
                traceback.print_exc()
                raise e # Re-raise
            
        # --- Start: Replace your existing blend_audio function with this ---
        def blend_audio(track1_source, track1_upload, track1_vol, track1_low_gain, track1_high_gain,
                        track1_threshold, track1_ratio, track1_attack, track1_release, track1_reverb_room, track1_reverb_decay, track1_reverb_wetdry,
                        track1_delay_time, track1_delay_feedback, track1_delay_wetdry,
                        track2_source, track2_upload, track2_vol, track2_low_gain, track2_high_gain,
                        track2_threshold, track2_ratio, track2_attack, track2_release,
                        track2_reverb_room, track2_reverb_decay, track2_reverb_wetdry,
                        track2_delay_time, track2_delay_feedback, track2_delay_wetdry,
                        match_tempo_chk, offset_ms,
                        processed_vocals_state, processed_instrumental_state,
                        processed_vocals_path, processed_instrumental_path,
                        track1_use_as_is=True, track2_use_as_is=True,
                        *, include_editor=False,
                        ): # <--- Colon ensures correct syntax
            # --- Code indented correctly below ---
            print("\n--- Inside blend_audio Function ---")
            try:
                # Call the helper function which now does all the main work
                blended_path_result, processing_time_str, prepared = blend_audio_helper(
                    track1_source, track1_upload, track1_vol, track1_low_gain, track1_high_gain,
                    track1_threshold, track1_ratio, track1_attack, track1_release, track1_reverb_room, track1_reverb_decay, track1_reverb_wetdry,
                    track1_delay_time, track1_delay_feedback, track1_delay_wetdry,
                    track2_source, track2_upload, track2_vol, track2_low_gain, track2_high_gain,
                    track2_threshold, track2_ratio, track2_attack, track2_release,
                    track2_reverb_room, track2_reverb_decay, track2_reverb_wetdry,
                    track2_delay_time, track2_delay_feedback, track2_delay_wetdry,
                    match_tempo_chk, offset_ms,
                    processed_vocals_state, processed_instrumental_state,
                    track1_use_as_is, track2_use_as_is, include_editor=include_editor,
                )

                if blended_path_result and os.path.exists(blended_path_result):
                    print(f"Blend successful. Returning path: {blended_path_result}, time: {processing_time_str}")
                    if include_editor:
                        return (blended_path_result, processing_time_str, *make_edit_session(*prepared))
                    return blended_path_result, processing_time_str
                else:
                    # This case means the helper failed to produce the file path
                    print("Blending helper failed to return a valid output path.")
                    raise RuntimeError("Blending failed to produce a valid output file in helper.")

            except Exception as e:
                # Catch any errors from the helper and report them in the UI
                print(f"Error caught in blend_audio: {e}")
                traceback.print_exc()
                error_message = f"Error: {str(e)}"
                if include_editor:
                    return None, error_message, None, None, None, ""
                return None, error_message
            
        # --- Event Listener Connections ---

        # Task dropdown visibility control
        task_dropdown.change( fn=update_stem_effects_visibility, inputs=[task_dropdown], outputs=[mix_stems_controls, instrumental_effects_controls, vocal_effects_controls, stem_effects_accordion] )

        split_inputs = [
            audio_input, task_dropdown, model_dropdown,
            drums_vol, bass_vol, other_vol, vocals_vol,
            instrumental_volume, instrumental_low_gain, instrumental_high_gain, instrumental_reverb,
            vocal_volume, vocal_low_gain, vocal_high_gain, vocal_reverb, trim_silence_chk,
        ]
        split_state_outputs = [final_audio_player, final_time_text, *stem_states]
        split_preview_outputs = [out_drums, out_bass, out_other, out_vocals, out_instrumental, split_results]

        def split_from_ui(*args, progress=gr.Progress(track_tqdm=True)):
            return process_track_wrapper(*args, progress=progress, legacy_downloads=False)

        run_with_feedback(
            process_btn, split_busy, "Splitting vocals and instruments…",
            fn=split_from_ui, inputs=split_inputs, outputs=[*split_state_outputs, *split_preview_outputs],
            api_name=False,
        )
        gr.on(
            triggers=[], fn=process_track_wrapper, inputs=split_inputs,
            outputs=[*split_state_outputs, legacy_vocals_download, legacy_instrumental_download,
                     legacy_zip_download, *split_preview_outputs],
            api_name="process_track_wrapper", concurrency_id="studio-render",
        )

        def wire_audio_download(button, picker, status, *sources, archive_name=None):
            exported_file = gr.File(visible=False)

            def prepare_download(audio_format, *paths):
                if len(paths) == 1 and isinstance(paths[0], list):
                    paths = paths[0]
                try:
                    return export_audio(paths, audio_format, OUTPUT_DIR, archive_name=archive_name)
                except (OSError, RuntimeError, ValueError) as error:
                    raise gr.Error(str(error)) from error

            job = run_with_feedback(
                button, status, "Preparing download…", fn=prepare_download,
                inputs=[picker, *sources], outputs=exported_file, api_name=False,
            )
            job.success(fn=None, inputs=exported_file, js=DOWNLOAD_AUDIO, queue=False, api_name=False)

        for button, audio in (
            (download_vocals_btn, out_vocals), (download_instrumental_btn, out_instrumental),
            (download_drums_btn, out_drums), (download_bass_btn, out_bass),
            (download_other_btn, out_other), (download_render_btn, final_audio_player),
        ):
            wire_audio_download(button, split_format, split_export_status, audio)
        wire_audio_download(download_all_btn, split_format, split_export_status,
                            out_vocals, out_drums, out_bass, out_other, out_instrumental,
                            archive_name="stemxtract_stems")
        wire_audio_download(tempo_download, tempo_format, tempo_export_status, tempo_edited)
        wire_audio_download(video_download, video_format, video_export_status, extracted_video_audio)
        wire_audio_download(blend_download, blend_format, blend_export_status, blend_output)

        reset_blend_button.click(
            fn=lambda: (None, None),
            outputs=[track1_upload, track2_upload],
            queue=False, show_progress="hidden", api_name=False,
        ).then(fn=None, js=scroll_to_step("blend-source-step"), queue=False, api_name=False)

        gr.on(
            triggers=[track1_upload.change, track2_upload.change],
            fn=lambda first, second: (gr.update(visible=bool(first and second)),
                                      gr.update(visible=False), None, "", None, None, None, ""),
            inputs=[track1_upload, track2_upload],
            outputs=[blend_controls, blend_result, blend_output, blend_time, vocal_edit_session,
                     editor_backing, editor_vocal, editor_info],
            show_progress="hidden", concurrency_id="studio-render", api_name=False,
        ).success(
            fn=None,
            js=scroll_to_step("blend-controls-step", close_editor=True),
            queue=False, api_name=False,
        )

        track1_inputs = [
            track1_upload, track1_volume, track1_low_gain, track1_high_gain,
            track1_threshold, track1_ratio, track1_attack, track1_release, track1_reverb_room, track1_reverb_decay, track1_reverb_wetdry,
            track1_delay_time, track1_delay_feedback, track1_delay_wetdry,
        ]
        track2_inputs = [
            track2_upload, track2_volume, track2_low_gain, track2_high_gain,
            track2_threshold, track2_ratio, track2_attack, track2_release,
            track2_reverb_room, track2_reverb_decay, track2_reverb_wetdry,
            track2_delay_time, track2_delay_feedback, track2_delay_wetdry,
        ]
        blend_settings_inputs = [
            match_tempo, offset_ms,
            extracted_vocals_state, extracted_instrumental_state,
            processed_vocals_path, processed_instrumental_path,
        ]
        blend_inputs = [track1_source, *track1_inputs, track2_source, *track2_inputs, *blend_settings_inputs]

        def blend_with_editor(*args):
            track2_start = len(track1_inputs)
            settings_start = track2_start + len(track2_inputs)
            return blend_audio(
                "Upload New Track", *args[:track2_start],
                "Upload New Track", *args[track2_start:settings_start],
                *args[settings_start:],
                track1_use_as_is=False, track2_use_as_is=False, include_editor=True,
            )

        gr.on(
            triggers=[], fn=blend_audio, inputs=blend_inputs, outputs=[blend_output, blend_time],
            api_name="blend_audio", concurrency_id="studio-render",
        )
        gr.on(
            triggers=[], fn=blend_audio, inputs=[*blend_inputs, track1_use_as_is, track2_use_as_is],
            outputs=[blend_output, blend_time], api_name="blend_uploaded_songs", concurrency_id="studio-render",
        )
        blend_job = run_with_feedback(
            blend_btn, blend_busy, "Preparing audio and blending…",
            fn=blend_with_editor, inputs=[*track1_inputs, *track2_inputs, *blend_settings_inputs],
            outputs=[blend_output, blend_time, vocal_edit_session, editor_backing, editor_vocal, editor_info],
            api_name=False,
        )
        blend_job.success(
            fn=lambda output: gr.update(visible=bool(output)),
            inputs=blend_output, outputs=blend_result,
            queue=False, show_progress="hidden", api_name=False,
        ).success(
            fn=None,
            inputs=[editor_backing, editor_vocal, editor_info],
            js="""(backing, vocal, info) => {
                if (info) {
                    window.stemXtractVocalEditor?.open(backing, vocal, info);
                    const behavior = matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
                    requestAnimationFrame(() => document.getElementById("blend-result-step")
                        ?.scrollIntoView({ behavior, block: "nearest" }));
                } else window.stemXtractVocalEditor?.close();
                return [];
            }""",
            queue=False, api_name=False,
        )
        editor_submit.click(
            fn=transform_preview, inputs=[editor_request, vocal_edit_session],
            outputs=[editor_adjusted, editor_response, vocal_edit_session],
            show_progress="hidden", concurrency_id="studio-render", api_name=False,
        ).success(
            fn=None, inputs=[editor_adjusted, editor_response],
            js="(audio, info) => { window.stemXtractVocalEditor?.transformed(audio, info); return []; }",
            queue=False, api_name=False,
        )

        def render_adjusted_mix(request, session):
            response = {}
            try:
                payload = json.loads(request)
                if not isinstance(payload, dict):
                    raise ValueError("The export request could not be read.")
                action = payload.get("action", "download")
                response = {"session": payload.get("session"), "request": payload.get("request"), "action": action}
                if session is None or response["session"] != session.uid:
                    raise ValueError("Blend the tracks again to use this mix.")
                if payload["key"] != session.key:
                    raise ValueError("Apply the vocal key change first.")
                if action not in ("preview", "download"):
                    raise ValueError("Choose to preview or download the mix.")

                rate = session.sample_rate
                vocal = session.adjusted_vocal if session.adjusted_vocal is not None else session.vocal
                shift = float(payload["shift"])
                gain = float(payload["level"])
                backing_gain = float(payload.get("backing_level", 1))
                duration = max(len(session.backing), len(session.vocal), session.offset + len(session.vocal)) / rate
                if not (-duration <= shift <= duration and 0 <= gain <= 2 and 0 <= backing_gain <= 2):
                    raise ValueError("Choose valid track levels and vocal shift.")

                offset = session.offset + round(shift * rate)
                settings = (offset, gain, backing_gain, session.key)
                with tempfile.TemporaryDirectory(dir=OUTPUT_DIR) as scratch:
                    wav = Path(scratch) / "adjusted.wav"
                    if session.export_settings == settings and session.export_wav is not None:
                        wav.write_bytes(session.export_wav)
                    else:
                        path, _, _ = blend_tracks(
                            track1_np=session.backing.copy(), sr1=rate, track1_vol=backing_gain, track1_effects_board=None,
                            track2_np=shift_audio(vocal.copy(), offset),
                            sr2=rate, track2_vol=gain, track2_effects_board=None, output_path=str(wav),
                        )
                        if not path:
                            raise RuntimeError("Could not prepare the adjusted mix.")
                        session = replace(session, export_settings=settings, export_wav=wav.read_bytes())
                    audio_format = "WAV" if action == "preview" else payload["format"]
                    exported = export_audio([wav], audio_format, OUTPUT_DIR, filename="stemxtract-adjusted-blend")
                return exported, json.dumps(response), session
            except (OSError, RuntimeError, TypeError, ValueError, KeyError, OverflowError) as error:
                response["error"] = str(error)
                return None, json.dumps(response), session

        editor_export_submit.click(
            fn=render_adjusted_mix, inputs=[editor_export_request, vocal_edit_session],
            outputs=[editor_export_file, editor_export_response, vocal_edit_session],
            show_progress="hidden", concurrency_id="studio-render", api_name=False,
        ).success(
            fn=None, inputs=[editor_export_file, editor_export_response],
            js=f"(file, info) => {{ window.stemXtractVocalEditor?.exported(file, info, {DOWNLOAD_AUDIO}); return []; }}",
            queue=False, api_name=False,
        )

        # Return the app instance
        return app

if __name__ == "__main__":
    # Create output dir if needed
    if not os.path.exists(OUTPUT_DIR):
        try: os.makedirs(OUTPUT_DIR); print(f"Created output directory: {OUTPUT_DIR}") #
        except OSError as e: print(f"Error creating output directory {OUTPUT_DIR}: {e}") #
    # Ensure helper functions are defined if they were global
    # (e.g., blend_tracks, align_beats, detect_tempo, time_stretch_audio etc.)
    print("Creating Gradio interface...") #
    app_instance = create_interface()
    print("Launching Gradio interface...") #
    # Consider adding share=False explicitly if not needed

    app_instance.launch(app_kwargs=upload_app_kwargs())
