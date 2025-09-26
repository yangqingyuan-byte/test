import pickle
import numpy as np
import pandas as pd
from scipy.fftpack import fft, fftfreq


def check_nyquist_criterion(data, sampling_frequency):
    frequency_map = {
        "1 min": 60,
        "1 hour": 3600,
        "1 day": 86400,
        "1 month": 30 * 86400,
        "1 year": 365 * 86400
    }
    if sampling_frequency not in frequency_map:
        raise ValueError(f"Unsupported sampling frequency: {sampling_frequency}")
    sampling_interval_seconds = frequency_map[sampling_frequency]
    sampling_rate_hz = 1 / sampling_interval_seconds

    nyquist_frequency = sampling_rate_hz / 2

    for feature in range(data.shape[1]):
        signal = data[:, feature]
        n = len(signal)
        yf = fft(signal)
        xf = fftfreq(n, sampling_interval_seconds)[:n // 2]
        yf_mag = np.abs(yf[:n // 2]) / n

        # Check for significant frequencies
        threshold = 0.1
        significant_freq = xf[yf_mag > threshold * np.max(yf_mag)]
        if len(significant_freq) == 0:
            continue

        # Check if the maximum significant frequency exceeds the Nyquist frequency
        max_freq = np.max(significant_freq)
        if max_freq > nyquist_frequency:
            return False

    return True


if __name__ == "__main__":
    dataset = 'SMD'
    with open(f'Datasets/TSB-AD-M/{dataset}.pickle', 'rb') as file:
        dataset_files = pickle.load(file)
    file.close()
    dataset_files = sorted(dataset_files)
    dataset_files = [dataset_files[0]]

    df = pd.read_csv('Datasets/TSB-AD-M' + '/' + dataset_files[0]).dropna()
    data = df.iloc[:, 0:-1].values.astype(float)
    label = df['Label'].astype(int).to_numpy()

    sampling_frequency = "1 min"

    is_nyquist_satisfied = check_nyquist_criterion(data, sampling_frequency)

    print(f"Compliance with Nyquist criteria: {is_nyquist_satisfied}")
