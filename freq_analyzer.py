#!/usr/bin/env python3
"""
freq_analyzer.py – Find the dominant frequency in a WAV file and identify the musical note.

Usage:
    python freq_analyzer.py <path_to_wav_file>

Dependencies (all in the Python standard library + numpy/scipy):
    pip install numpy scipy

How it works:
    1. Reads the WAV file (any sample rate, mono or stereo).
    2. If stereo (or more), mixes down to mono.
    3. Applies a Hann window to reduce spectral leakage.
    4. Computes the FFT.
    5. Finds the peak magnitude bin in the audible range (20 Hz – 20 kHz).
    6. Refines the estimate with parabolic interpolation for sub-bin accuracy.
    7. Maps the frequency to the nearest musical note (A4 = 440 Hz, 12-TET).
    8. Reports the frequency, note name, octave, and cents deviation.
"""

import sys
import numpy as np
from scipy.io import wavfile


# ── Musical note mapping ─────────────────────────────────────────────────────

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
A4_FREQ = 440.0  # Hz – reference pitch


def freq_to_note(freq: float) -> tuple[str, int, float]:
    """
    Convert a frequency to the nearest 12-TET note.

    Returns:
        (note_name, octave, cents_off)
        cents_off is positive if the frequency is sharp, negative if flat.
    """
    if freq <= 0:
        return ("?", 0, 0.0)

    # Number of semitones from A4
    semitones_from_a4 = 12.0 * np.log2(freq / A4_FREQ)
    nearest_semitone = round(semitones_from_a4)

    # Cents deviation from that nearest semitone
    cents_off = (semitones_from_a4 - nearest_semitone) * 100.0

    # MIDI note number (A4 = 69)
    midi_note = 69 + nearest_semitone
    note_name = NOTE_NAMES[midi_note % 12]
    octave = (midi_note // 12) - 1  # MIDI octave convention

    return (note_name, octave, cents_off)


# ── Parabolic interpolation ──────────────────────────────────────────────────

def parabolic_interp(magnitudes: np.ndarray, peak_idx: int) -> tuple[float, float]:
    """
    Refine a spectral peak location using parabolic (quadratic) interpolation
    on the log-magnitude spectrum around `peak_idx`.

    Returns:
        (refined_bin_index, refined_magnitude)
    """
    if peak_idx <= 0 or peak_idx >= len(magnitudes) - 1:
        return (float(peak_idx), magnitudes[peak_idx])

    alpha = np.log(magnitudes[peak_idx - 1] + 1e-30)
    beta  = np.log(magnitudes[peak_idx]     + 1e-30)
    gamma = np.log(magnitudes[peak_idx + 1] + 1e-30)

    p = 0.5 * (alpha - gamma) / (alpha - 2 * beta + gamma + 1e-30)

    refined_bin = peak_idx + p
    refined_mag = beta - 0.25 * (alpha - gamma) * p

    return (refined_bin, np.exp(refined_mag))


# ── Core analysis ─────────────────────────────────────────────────────────────

def analyze_wav(filepath: str) -> dict:
    """
    Analyze a WAV file and return the dominant frequency + note info.
    """
    # 1. Read the file
    sample_rate, data = wavfile.read(filepath)

    # 2. Convert to float64 regardless of source bit depth
    if data.dtype == np.int16:
        data = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float64) / 2147483648.0
    elif data.dtype == np.uint8:
        data = (data.astype(np.float64) - 128.0) / 128.0
    else:
        data = data.astype(np.float64)

    # 3. Mix to mono if multi-channel
    if data.ndim > 1:
        data = data.mean(axis=1)

    num_samples = len(data)
    duration = num_samples / sample_rate

    # 4. Apply Hann window
    window = np.hanning(num_samples)
    windowed = data * window

    # 5. FFT
    fft_result = np.fft.rfft(windowed)
    magnitudes = np.abs(fft_result)
    freqs = np.fft.rfftfreq(num_samples, d=1.0 / sample_rate)

    # 6. Restrict to audible range (20 Hz – 20 kHz)
    freq_resolution = sample_rate / num_samples
    min_bin = max(1, int(np.ceil(20.0 / freq_resolution)))
    max_bin = min(len(freqs) - 1, int(np.floor(20000.0 / freq_resolution)))

    if min_bin >= max_bin:
        raise ValueError("Audio too short or sample rate too low for meaningful analysis.")

    search_region = magnitudes[min_bin:max_bin + 1]
    peak_local = np.argmax(search_region)
    peak_bin = peak_local + min_bin

    # 7. Parabolic interpolation for sub-bin accuracy
    refined_bin, _ = parabolic_interp(magnitudes, peak_bin)
    dominant_freq = refined_bin * freq_resolution

    # 8. Map to musical note
    note_name, octave, cents_off = freq_to_note(dominant_freq)

    return {
        "filepath": filepath,
        "sample_rate": sample_rate,
        "num_samples": num_samples,
        "duration_s": duration,
        "freq_resolution_hz": freq_resolution,
        "dominant_freq_hz": dominant_freq,
        "note_name": note_name,
        "octave": octave,
        "cents_off": cents_off,
    }


# ── Pretty output ─────────────────────────────────────────────────────────────

def print_results(r: dict) -> None:
    cents = r["cents_off"]
    if abs(cents) < 1:
        tuning_str = "perfectly in tune"
    else:
        direction = "sharp" if cents > 0 else "flat"
        tuning_str = f"{abs(cents):.1f} cents {direction}"

    print()
    print("═" * 52)
    print("  WAV Frequency Analyzer")
    print("═" * 52)
    print(f"  File       : {r['filepath']}")
    print(f"  Sample rate: {r['sample_rate']} Hz")
    print(f"  Duration   : {r['duration_s']:.3f} s  ({r['num_samples']} samples)")
    print(f"  Resolution : {r['freq_resolution_hz']:.2f} Hz per bin")
    print("─" * 52)
    print(f"  Dominant frequency : {r['dominant_freq_hz']:.2f} Hz")
    print(f"  Nearest note       : {r['note_name']}{r['octave']}")
    print(f"  Tuning             : {tuning_str}")
    print("═" * 52)
    print()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python freq_analyzer.py <path_to_wav_file>")
        sys.exit(1)

    filepath = sys.argv[1]

    try:
        results = analyze_wav(filepath)
        print_results(results)
    except FileNotFoundError:
        print(f"Error: File not found: {filepath}")
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
