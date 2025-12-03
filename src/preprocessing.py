import numpy as np
from scipy import signal
import matplotlib.pyplot as plt

def compute_spectrogram(eeg_data, fs=250, nperseg=64, noverlap=32):
    """
    Computes the spectrogram for EEG data.
    
    Args:
        eeg_data (numpy array): Shape (n_channels, n_samples)
        fs (int): Sampling frequency.
        nperseg (int): Length of each segment.
        noverlap (int): Number of points to overlap between segments.
        
    Returns:
        f (numpy array): Array of sample frequencies.
        t (numpy array): Array of segment times.
        Sxx (numpy array): Spectrogram of eeg_data. Shape (n_channels, n_freqs, n_time_bins).
    """
    n_channels, n_samples = eeg_data.shape
    spectrograms = []
    
    for ch in range(n_channels):
        f, t, Sxx = signal.spectrogram(eeg_data[ch], fs, nperseg=nperseg, noverlap=noverlap)
        spectrograms.append(Sxx)
        
    return f, t, np.array(spectrograms)

def create_spectrogram_images(X, fs=250):
    """
    Converts a batch of EEG trials into spectrogram images for Transfer Learning.
    
    Args:
        X (numpy array): Shape (n_trials, n_channels, n_samples)
        fs (int): Sampling frequency.
        
    Returns:
        X_spec (numpy array): Shape (n_trials, n_channels, n_freqs, n_time_bins)
                              Note: For ResNet, we might need to resize or map channels to RGB later.
    """
    n_trials = X.shape[0]
    specs = []
    
    for i in range(n_trials):
        _, _, Sxx = compute_spectrogram(X[i], fs=fs)
        # Log transform for better visualization/training
        Sxx = 10 * np.log10(Sxx + 1e-10) 
        specs.append(Sxx)
        
    return np.array(specs)

if __name__ == "__main__":
    # Mock data test
    mock_data = np.random.randn(22, 1000) # 22 channels, 1000 samples
    f, t, Sxx = compute_spectrogram(mock_data)
    print(f"Spectrogram shape: {Sxx.shape}")
