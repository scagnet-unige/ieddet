"""Time-frequency analysis with superlets.

Based on "Time-frequency super-resolution with superlets" by Moca et al., Nature Communications
2021; implementation by Harald Barzan and Richard Eugen Ardelean, kept close to the original
(including its camelCase names).

A superlet is a set of Morlet wavelets with the same centre frequency and an increasing number
of cycles (base_cycles, 2 * base_cycles, ...). The superlet response at one frequency is the
geometric mean of the power of its wavelets, which combines the time resolution of the short
wavelets with the frequency resolution of the long ones. The fractional adaptive transform
(FASLT) lets the order (number of wavelets) grow linearly across the frequencies of interest
and supports non-integer orders.

Only superlets() is used by the project (CNNResNetDetector with tf_mode "superlets"); it returns
power (2 |convolution|^2), not amplitude. For repeated runs on many buffers of the same length,
one SuperletTransform can be built once and reused, which avoids rebuilding the wavelets.
"""
from collections.abc import Sequence

import numpy as np
from scipy.signal import fftconvolve

# Spread, in standard deviations, of the Gaussian window of the Morlet wavelet
MORLET_SD_SPREAD = 6

# Length, in standard deviations, of the support window of the Morlet wavelet
MORLET_SD_FACTOR = 2.5


def computeWaveletSize(fc: float, nc: float, fs: float) -> int:
    """Returns the length in samples of a Morlet wavelet.

    Args:
        fc: Centre frequency in Hz.
        nc: Number of cycles.
        fs: Sampling rate in Hz.

    Returns:
        The wavelet length in samples, always odd.
    """
    sd = (nc / 2) * (1 / np.abs(fc)) / MORLET_SD_FACTOR
    return int(2 * np.floor(np.round(sd * fs * MORLET_SD_SPREAD) / 2) + 1)


def gausswin(size: int, alpha: float) -> np.ndarray:
    """Returns a Gaussian window, as MATLAB's gausswin.

    Args:
        size: Window length in samples.
        alpha: Inverse of the standard deviation relative to half the window length.

    Returns:
        Float64 window of length size, with a maximum of 1 at its centre.
    """
    halfSize = int(np.floor(size / 2))
    idiv = alpha / halfSize

    t = (np.arange(size, dtype=np.float64) - halfSize) * idiv
    return np.exp(-(t * t) * 0.5)


def morlet(fc: float, nc: float, fs: float) -> np.ndarray:
    """Builds an analytic (complex) Morlet wavelet.

    The wavelet is normalized so that its Gaussian envelope sums to 1.

    Args:
        fc: Centre frequency in Hz.
        nc: Number of cycles.
        fs: Sampling rate in Hz.

    Returns:
        Complex wavelet of computeWaveletSize(fc, nc, fs) samples.
    """
    size = computeWaveletSize(fc, nc, fs)
    half = int(np.floor(size / 2))
    gauss = gausswin(size, MORLET_SD_SPREAD / 2)
    igsum = 1 / gauss.sum()
    ifs = 1 / fs

    t = (np.arange(size, dtype=np.float64) - half) * ifs
    return gauss * np.exp(2 * np.pi * fc * t * 1j) * igsum


def fractional(x: float) -> float:
    """Returns the fractional part of a scalar (x minus its integer part).

    Args:
        x: Scalar value.

    Returns:
        x - int(x).
    """
    return x - int(x)


class SuperletTransform:
    """Superlet transform of buffers of a fixed length.

    The wavelets of every frequency are built once at construction; transform() can then be called
    on any number of buffers.

    Attributes:
        inputSize: Length of every input buffer in samples.
        frequencies: Frequencies of interest in Hz.
        orders: Superlet order of every frequency.
        superlets: Wavelets of every frequency (ceil(order) Morlets each).
        convBuffer: Complex convolution buffer.
        poolBuffer: Buffer of the geometric-mean pool.
    """

    def __init__(
        self,
        inputSize: int,
        samplingRate: float,
        frequencyRange: tuple[float, float] | None,
        frequencyBins: int | None,
        baseCycles: float,
        superletOrders: tuple[float, float],
        frequencies: Sequence[float] | None = None
    ) -> None:
        """Builds the wavelets of every frequency.

        Args:
            inputSize: Length of every input buffer in samples.
            samplingRate: Sampling rate of the input in Hz.
            frequencyRange: Lowest and highest frequency in Hz (ignored when frequencies is given).
            frequencyBins: Number of frequencies spread linearly over frequencyRange (ignored when
                frequencies is given).
            baseCycles: Number of cycles of the shortest wavelet (c1 in the paper).
            superletOrders: Superlet order at the first and the last frequency; the order varies
                linearly in between.
            frequencies: Explicit frequencies of interest in Hz, in place of frequencyRange.
        """
        self.clear()

        if frequencies is not None:
            frequencyBins = len(frequencies)
            self.frequencies = frequencies
        else:
            self.frequencies = np.linspace(start=frequencyRange[0], stop=frequencyRange[1], num=frequencyBins)

        self.inputSize = inputSize
        self.orders = np.linspace(start=superletOrders[0], stop=superletOrders[1], num=frequencyBins)
        self.convBuffer = np.zeros(inputSize, dtype=np.complex128)
        self.poolBuffer = np.zeros(inputSize, dtype=np.float64)
        self.superlets = []

        # Wavelets: ceil(order) Morlets per frequency, with base_cycles, 2 * base_cycles, ... cycles
        for iFreq in range(frequencyBins):
            centerFreq = self.frequencies[iFreq]
            nWavelets = int(np.ceil(self.orders[iFreq]))
            self.superlets.append([morlet(centerFreq, (iWave + 1) * baseCycles, samplingRate) for iWave in range(nWavelets)])

    def __del__(self) -> None:
        """Releases the wavelets and buffers."""
        self.clear()

    def clear(self) -> None:
        """Releases the wavelets and buffers; the transform must be built again before use."""
        self.inputSize = None
        self.superlets = None
        self.poolBuffer = None
        self.convBuffer = None
        self.frequencies = None
        self.orders = None

    def transform(self, inputData: np.ndarray) -> np.ndarray:
        """Computes the superlet power of one buffer, or the average power over several buffers.

        Args:
            inputData: One buffer (inputSize,) or an array whose last dimension is inputSize; the
                leading dimensions are treated as separate buffers and their spectra averaged.

        Returns:
            Power array (n_frequencies, inputSize).

        Raises:
            ValueError: If the last dimension differs from inputSize.
        """
        if len(inputData.shape) == 1:
            if inputData.shape[0] != self.inputSize:
                raise ValueError("Input data must meet the defined input size for this transform.")
            result = np.zeros((self.inputSize, len(self.frequencies)), dtype=np.float64)
            self.transformOne(inputData, result)
            return result

        n = int(np.sum(inputData.shape[0:len(inputData.shape) - 1]))
        insize = int(inputData.shape[len(inputData.shape) - 1])
        if insize != self.inputSize:
            raise ValueError("Input data must meet the defined input size for this transform.")

        datalist = np.reshape(inputData, (n, insize), 'C')
        result = np.zeros((len(self.frequencies), self.inputSize), dtype=np.float64)
        for i in range(0, n):
            self.transformOne(datalist[i, :], result)
        return result / n

    def transformOne(self, inputData: np.ndarray, accumulator: np.ndarray) -> None:
        """Adds the superlet power of one buffer to an accumulator.

        At every frequency the power of each wavelet, 2 |x * w|^2, is multiplied into a pool and the
        pool raised to 1 / order (geometric mean). With a fractional order, the next wavelet enters
        with the fractional part as exponent. A single wavelet gives its power directly.

        Args:
            inputData: One buffer of inputSize samples.
            accumulator: Float64 array resized in place to (n_frequencies, inputSize) and incremented
                by the power of the buffer.
        """
        accumulator.resize((len(self.frequencies), self.inputSize))

        for iFreq in range(len(self.frequencies)):
            self.poolBuffer.fill(1)

            if len(self.superlets[iFreq]) > 1:
                # Superlet: geometric mean of the wavelet powers
                nWavelets = int(np.floor(self.orders[iFreq]))
                rfactor = 1.0 / nWavelets

                for iWave in range(nWavelets):
                    self.convBuffer = fftconvolve(inputData, self.superlets[iFreq][iWave], "same")
                    self.poolBuffer *= 2 * np.abs(self.convBuffer) ** 2

                if fractional(self.orders[iFreq]) != 0 and len(self.superlets[iFreq]) == nWavelets + 1:
                    # Fractional order: the last wavelet weighted by the fractional part
                    exponent = self.orders[iFreq] - nWavelets
                    rfactor = 1 / (nWavelets + exponent)
                    self.convBuffer = fftconvolve(inputData, self.superlets[iFreq][nWavelets], "same")
                    self.poolBuffer *= (2 * np.abs(self.convBuffer) ** 2) ** exponent

                accumulator[iFreq, :] += self.poolBuffer ** rfactor
            else:
                # Single wavelet: plain wavelet power
                accumulator[iFreq, :] += (2 * np.abs(fftconvolve(inputData, self.superlets[iFreq][0], "same")) ** 2).astype(np.float64)


def superlets(data: np.ndarray, fs: float, foi: Sequence[float], c1: float, ord: Sequence[float]) -> np.ndarray:
    """Computes the fractional adaptive superlet transform (FASLT) of one or several buffers.

    Args:
        data: Signal array; the last dimension is time, the leading dimensions are buffers whose
            spectra are averaged.
        fs: Sampling rate in Hz.
        foi: Frequencies of interest in Hz.
        c1: Number of cycles of the shortest wavelet.
        ord: Superlet order at the first and the last frequency of interest (FASLT), or a single
            order used at every frequency.

    Returns:
        Average superlet power (len(foi), n_samples).
    """
    bufferSize = data.shape[len(data.shape) - 1]
    if len(ord) == 1:
        ord = (ord[0], ord[0])

    faslt = SuperletTransform(
        inputSize=bufferSize, frequencyRange=None, frequencyBins=None, samplingRate=fs,
        frequencies=foi, baseCycles=c1, superletOrders=ord,
    )
    result = faslt.transform(data)
    faslt.clear()
    return result
