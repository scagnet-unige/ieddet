"""Preprocessing shared by the detectors.

Provides the line frequency of a recording from its BIDS sidecar (PowerLineFrequency, with a
default as fallback), the notch filter at it and its harmonics (apply_dynamic_notch), band-pass
filtering and resampling (preprocess_raw), and the refusal of a source sampled below the rate of
a model (check_source_rate).
"""
from pathlib import Path
import json
import numpy as np
import mne

# Relative tolerance of check_source_rate: a source at most 0.1% below the rate of the model is accepted
SOURCE_RATE_RTOL: float = 1e-3


class SourceRateError(ValueError):
    """Raised when a recording is sampled below the rate a model works at."""


def check_source_rate(sfreq: float, target_fs: float, what: str) -> None:
    """Refuses a source sampled below the rate of a model.

    A model trained at target_fs is valid only at that rate (its features depend on it), and
    preprocess_raw only downsamples, so a slower recording cannot be brought to the rate of the
    model.

    Args:
        sfreq: Sampling frequency of the source in Hz.
        target_fs: Rate of the model in Hz.
        what: Name of the model or of the source, placed at the start of the message.

    Raises:
        SourceRateError: If sfreq lies below target_fs by more than SOURCE_RATE_RTOL (relative).
    """
    if sfreq < target_fs * (1.0 - SOURCE_RATE_RTOL):
        raise SourceRateError(
            f"{what}: the source is sampled at {sfreq:g} Hz, below the {target_fs:g} Hz of the model. A model is "
            f"valid only at its training rate and recordings are not upsampled; use a model trained at "
            f"{sfreq:g} Hz or less."
        )


def sidecar_json_line_freq(edf_f_path: str | Path, name_of_entry: str = "PowerLineFrequency") -> float | None:
    """Extracts the power line frequency from the BIDS JSON sidecar of a recording.

    The sidecar is the file of the recording with its extension replaced by '.json' (e.g.
    sub-01_task-sleep_ieeg.edf gives sub-01_task-sleep_ieeg.json). A sidecar that cannot be read
    prints a warning and gives None.

    Args:
        edf_f_path: Path of the raw EEG file.
        name_of_entry: Key of the sidecar holding the line frequency.

    Returns:
        The line frequency in Hz, or None when the sidecar, the entry or a usable value (not
        "n/a" or null) is missing.
    """
    edf_path = Path(edf_f_path)
    json_path = edf_path.with_suffix('.json')
    
    if json_path.exists():
        try:
            with open(json_path, "r") as f:
                sidecar_dict = json.load(f)
                
            if name_of_entry in sidecar_dict:
                val = sidecar_dict[name_of_entry]
                if val != "n/a" and val is not None:
                    return float(val)
        except Exception as e:
            print(f"Warning: Could not read sidecar JSON for {edf_path.name}: {e}")
            
    return None


def resolve_line_frequency(file_path: str | Path | None, default_notch_hz: float = 50.0) -> tuple[float, str]:
    """Resolves the power line frequency of a recording.

    Args:
        file_path: Recording path used to search for the JSON sidecar; None selects the default.
        default_notch_hz: Fallback frequency in Hz when the sidecar gives no value.

    Returns:
        The line frequency in Hz and its origin, either "sidecar" or "default".
    """
    line_hz = sidecar_json_line_freq(file_path, "PowerLineFrequency") if file_path is not None else None
    if line_hz is None:
        return default_notch_hz, "default"
    return line_hz, "sidecar"


def apply_dynamic_notch(raw: mne.io.BaseRaw, file_path: str | Path, default_notch_hz: float = 50.0) -> mne.io.BaseRaw:
    """Applies a notch filter at the line frequency and all its harmonics below Nyquist.

    The line frequency comes from resolve_line_frequency; every harmonic below half the sampling
    frequency is filtered with a notch width of 4 Hz.

    Args:
        raw: Recording to filter (loaded data); it is modified in place.
        file_path: File path used to search for the JSON sidecar.
        default_notch_hz: Fallback frequency in Hz when the sidecar gives no value.

    Returns:
        The filtered recording (the same object as raw).
    """
    line_hz, _ = resolve_line_frequency(file_path, default_notch_hz)

    nyquist = raw.info['sfreq'] / 2.0
    harmonics = np.arange(line_hz, nyquist, line_hz)
    
    raw.notch_filter(freqs=harmonics, notch_widths=4.0, verbose=False)
    return raw


def preprocess_raw(
    raw: mne.io.BaseRaw, 
    band_low: float, 
    band_hi: float,
    res_freq: float = None,
    verbose: bool = False
) -> tuple[mne.io.BaseRaw, float]:
    """Applies zero-phase band-pass filtering and downsampling to a copy of a recording.

    The high cutoff is bounded to 90% of the Nyquist frequency of the effective sampling rate
    (the smaller of the original rate and res_freq), so no aliasing occurs during resampling; when
    band_hi is not given and a resampling rate is, this bound is used as low-pass cutoff. Only data
    channels are filtered. Resampling happens only when the original rate exceeds res_freq.

    Args:
        raw: Continuous recording to preprocess; it is copied and left unchanged.
        band_low: Lower cutoff of the band-pass filter in Hz; None or 0 disables the high-pass.
        band_hi: Upper cutoff of the band-pass filter in Hz; None leaves only the anti-aliasing
            bound.
        res_freq: Target sampling frequency in Hz; None keeps the original rate.
        verbose: Whether MNE logs its filtering and resampling.

    Returns:
        The preprocessed copy and its sampling frequency in Hz.
    """
    raw_filt = raw.copy().load_data()
    orig_sfreq = raw_filt.info['sfreq']
    
    effective_sfreq = min(orig_sfreq, res_freq) if res_freq else orig_sfreq
    nyquist = effective_sfreq / 2.0
    safe_limit = nyquist * 0.90 

    if band_hi:
        final_hi = min(band_hi, safe_limit)
    else:
        final_hi = safe_limit if res_freq else None

    if band_low or final_hi:
        raw_filt.filter(l_freq=band_low, h_freq=final_hi, phase='zero', verbose=verbose, picks='data')
        
    if res_freq and orig_sfreq > res_freq:
        raw_filt.resample(res_freq, npad="auto", verbose=verbose)
    
    return raw_filt, raw_filt.info['sfreq']
