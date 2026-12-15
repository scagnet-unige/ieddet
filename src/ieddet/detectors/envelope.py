"""Envelope detector after Janca et al. 2014 (EnvelopeDetector).

Unsupervised: the 10-60 Hz band-passed signal, its Hilbert envelope and a threshold
k_val * (mode + median) of the envelope over 5 s segments with 80% overlap. In scored mode every
envelope peak gets the ratio envelope / (mode + median), so one run reproduces any k_val at or
above the score floor; detected peaks closer than merge_ms are merged into one event.
"""
import numpy as np
import mne
from pathlib import Path
from typing import Any
from scipy.signal import hilbert, butter, filtfilt, find_peaks
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d

from ieddet.detectors.base import BaseIEDDetector
from ieddet.utils.blocks import BlockSpec
from ieddet.utils.postprocess import SINGLE_PEAK_DURATION_S, aligned_peak_times
from ieddet.utils.prep import apply_dynamic_notch
from ieddet.utils.scores import ChannelScores, RecordingScores, ScoreKind

class EnvelopeDetector(BaseIEDDetector):
    """Detects Interictal Epileptiform Discharges from adaptive statistics of the signal envelope.

    The score of every local maximum of the 10-60 Hz Hilbert envelope is the envelope ratio
    r = envelope / (mode + median), with mode and median estimated from the lognormal moments of
    5 s segments and smoothed over time. A peak is detected at k_val when r >= k_val, which equals
    the threshold k_val * (mode + median) of Janca et al. 2014. Every peak is timed at the largest
    absolute sample of the band-passed signal within +/- peak_search_s (0.1 s). Detected peaks
    closer than merge_ms (in that time) are merged into one event, reported at its highest-ratio
    peak with a duration spanning the burst. k_val is therefore the decision threshold of this
    detector and is stored as prob_threshold, although the score is a ratio rather than a
    probability; one scored run covers every k_val >= score_floor.

    Attributes:
        band_low: Lower cutoff of the band-pass filter in Hz.
        band_hi: Upper cutoff of the band-pass filter in Hz.
        win_s: Length in seconds of the baseline segments.
        overlap_pct: Overlap fraction of consecutive baseline segments.
        merge_ms: Maximum gap in milliseconds between peaks merged into one event.
        notch_hz: Fallback line frequency in Hz when the sidecar gives none.
    """

    SCORE_NAME: str = "envelope_ratio"
    SCORE_KIND: ScoreKind = "peak"

    # Memory model (bytes, see BaseIEDDetector.estimate_memory_bytes), at least 1.5 times the peaks
    # measured on 2026-10-14 (tests/unit/test_blocks.py, MEASURED_PEAKS): about 8 B per channel and sample (the
    # recording) and up to 36 MB for the filtered signal, envelope and baseline of the channel being
    # scored (67 MB for 63 channels x 60 s at 1 kHz)
    SUPPORTS_BLOCKS: bool = True
    MEMORY_BYTES_PER_INPUT_SAMPLE: float = 16.0
    MEMORY_BYTES_PER_SCORED_SAMPLE: float = 0.0
    MEMORY_BYTES_CHANNEL_TRANSIENT: float = 600.0
    MEMORY_BYTES_FIXED: float = 32 * 1024 ** 2
    # Worker process after importing the detector: 172 MB measured
    MEMORY_BYTES_WORKER_PROCESS: float = 224 * 1024 ** 2

    def __init__(
        self,
        model_name: str,
        apply_notch: bool = True,
        band_low: float = 10.0,
        band_hi: float = 60.0,
        k_val: float = 3.65,
        win_s: float = 5.0,
        overlap_pct: float = 0.80,
        merge_ms: float = 120.0,
        notch_hz: float = 50.0,
        score_floor: float = 2.0,
        **kwargs
    ):
        """Initializes the detector.

        Args:
            model_name: Name of the model, used for the output folders.
            apply_notch: Whether the line frequency and its harmonics are notch filtered.
            band_low: Lower cutoff of the band-pass filter in Hz.
            band_hi: Upper cutoff of the band-pass filter in Hz.
            k_val: Threshold on the envelope ratio (stored as prob_threshold).
            win_s: Length in seconds of the baseline segments.
            overlap_pct: Overlap fraction of consecutive baseline segments.
            merge_ms: Maximum gap in milliseconds between peaks merged into one event.
            notch_hz: Fallback line frequency in Hz when the sidecar gives none.
            score_floor: Lowest envelope ratio kept as a candidate in scored runs.
            **kwargs: Shared parameters of BaseIEDDetector.

        Raises:
            ValueError: If prob_threshold is passed (the threshold is k_val).
        """
        if "prob_threshold" in kwargs:
            raise ValueError("EnvelopeDetector takes its threshold from k_val; do not pass prob_threshold.")
        super().__init__(
            model_name=model_name,
            apply_notch=apply_notch,
            notch_hz=notch_hz,
            prob_threshold=k_val,
            score_floor=score_floor,
            **kwargs
        )
        # Envelope-specific parameters
        self.band_low = band_low
        self.band_hi = band_hi
        self.win_s = win_s
        self.overlap_pct = overlap_pct
        self.merge_ms = merge_ms

    @property
    def k_val(self) -> float:
        """Threshold on the envelope ratio; alias of prob_threshold."""
        return self.prob_threshold

    @k_val.setter
    def k_val(self, value: float) -> None:
        """Sets the threshold on the envelope ratio (stored as prob_threshold).

        Args:
            value: New threshold.
        """
        self.prob_threshold = value

    @property
    def event_merge_s(self) -> float | None:
        """Merge distance of consecutive kept peaks in seconds (merge_ms / 1000)."""
        return self.merge_ms / 1000.0

    def get_params(self) -> dict[str, Any]:
        """Returns the constructor parameters, with the threshold also reported as k_val.

        Returns:
            get_params() of the base class plus the entry 'k_val'.
        """
        return {**super().get_params(), "k_val": self.k_val}

    def train(self, dataset_dir: str | Path, **kwargs) -> None:
        """Does nothing: the detector is unsupervised.

        Args:
            dataset_dir: Ignored.
            **kwargs: Ignored.
        """
        pass

    def preprocess(self, raw: mne.io.BaseRaw, file_path: str | Path | None = None) -> mne.io.BaseRaw:
        """Notch filters the recording at its line frequency when apply_notch is set.

        The band-pass filter is applied when scoring.

        Args:
            raw: Loaded recording; filtered in place.
            file_path: Source file, used to read the line frequency from the BIDS sidecar.

        Returns:
            The (filtered) recording.
        """
        if self.apply_notch:
            raw = apply_dynamic_notch(raw, file_path, self.notch_hz)
        return raw

    def _baseline(self, envelope: np.ndarray, sfreq: float) -> np.ndarray:
        """Computes the smoothed baseline mode + median of the envelope, the threshold at k_val = 1.

        On segments of win_s seconds with step win_s * (1 - overlap_pct), mode and median follow from
        the lognormal moments of the envelope (exp(mu - sigma^2) and exp(mu)). The segment values,
        extended to the recording edges, are interpolated by a cubic spline at every sample and
        smoothed by a moving average of one segment.

        Args:
            envelope: Envelope of one channel.
            sfreq: Sampling frequency in Hz.

        Returns:
            Baseline at every sample, same length as envelope.
        """
        win_samp = int(self.win_s * sfreq)
        step_samp = int(win_samp * (1.0 - self.overlap_pct))
        n_samples = len(envelope)

        segment_baselines = []
        segment_times = []
        for start in range(0, n_samples - win_samp + 1, step_samp):
            segment = envelope[start : start + win_samp]
            center_time = (start + (win_samp / 2.0)) / sfreq

            log_x = np.log(segment + 1e-12)
            mu = np.mean(log_x)
            sigma = np.std(log_x, ddof=1)

            mode_val = np.exp(mu - sigma**2)
            median_val = np.exp(mu)

            segment_baselines.append(mode_val + median_val)
            segment_times.append(center_time)

        if segment_times[0] > 0:
            segment_times.insert(0, 0.0)
            segment_baselines.insert(0, segment_baselines[0])
        if segment_times[-1] < (n_samples / sfreq):
            segment_times.append(n_samples / sfreq)
            segment_baselines.append(segment_baselines[-1])

        cs = CubicSpline(segment_times, segment_baselines)
        all_times = np.arange(n_samples) / sfreq
        return uniform_filter1d(cs(all_times), size=win_samp)

    def predict_scores(self, preprocessed_data: mne.io.BaseRaw, block: BlockSpec | None = None) -> RecordingScores:
        """Computes the envelope ratio of every local maximum of the band-passed Hilbert envelope.

        Each peak is timed at the largest absolute sample of the band-passed signal within
        peak_search_s of the envelope peak. Channels shorter than one win_s segment are not scored
        (empty arrays). With a block, peak times are seconds from recording start and only the peaks
        whose aligned time lies in the core of the block are returned; the baseline segments start on
        the global segment grid because the block start is a multiple of the segment step.

        Args:
            preprocessed_data: Output of preprocess.
            block: Position of the block in its recording, or None for a whole recording.

        Returns:
            Peak scores of every channel and the duration of the processed signal.
        """
        sfreq = preprocessed_data.info['sfreq']
        nyq = sfreq / 2.0
        b, a = butter(4, [self.band_low / nyq, self.band_hi / nyq], btype='bandpass')
        win_samp = int(self.win_s * sfreq)
        offset = block.offset_samples(sfreq) if block is not None else 0

        channels: dict[str, ChannelScores] = {}
        for chan_name in preprocessed_data.ch_names:
            data = preprocessed_data.get_data(picks=chan_name)[0]
            if len(data) < win_samp:
                channels[chan_name] = ChannelScores(kind="peak", times=np.empty(0), scores=np.empty(0))
                continue

            filt_data = filtfilt(b, a, data)
            envelope = np.abs(hilbert(filt_data))
            baseline = self._baseline(envelope, sfreq)

            peaks, _ = find_peaks(envelope)
            times = aligned_peak_times(filt_data, sfreq, (peaks + offset) / sfreq, self.peak_search_s, offset)
            ratios = envelope[peaks] / baseline[peaks]
            if block is not None:
                owned = block.owns(times)
                times, ratios = times[owned], ratios[owned]
            channels[chan_name] = ChannelScores(kind="peak", times=times, scores=ratios)

        return RecordingScores(channels=channels, duration_s=preprocessed_data.n_times / sfreq)

    def block_grid_samples(self, sfreq: float) -> int:
        """Returns the step of the baseline segments, so that a block keeps the segment grid of a whole run.

        Args:
            sfreq: Sampling frequency of the source in Hz.

        Returns:
            Segment step in samples, at least 1.
        """
        return max(1, int(int(self.win_s * sfreq) * (1.0 - self.overlap_pct)))

    def channel_pooling(self) -> str | None:
        """Returns None: every channel is scored on its own, so channel groups are allowed."""
        return None

    def candidate_events(self, scores: RecordingScores, threshold: float) -> list[dict]:
        """Derives one candidate event per envelope peak with ratio >= threshold.

        events_at_threshold then merges the kept candidates into bursts.

        Args:
            scores: Peak scores of the recording.
            threshold: Envelope ratio threshold.

        Returns:
            One dictionary per candidate with the ScoredEventFrame keys (duration
            SINGLE_PEAK_DURATION_S, ratio under 'prob').
        """
        events: list[dict] = []
        for chan_name, cs in scores.channels.items():
            keep = cs.scores >= threshold
            events.extend(
                {
                    "channel": chan_name, "onset": round(float(t), 4), "duration": SINGLE_PEAK_DURATION_S,
                    "is_IED": True, "is_HFO": False, "prob": float(r)
                }
                for t, r in zip(cs.times[keep], cs.scores[keep])
            )
        return events
