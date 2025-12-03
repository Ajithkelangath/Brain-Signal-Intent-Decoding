import moabb
from moabb.datasets import BNCI2014001
from moabb.paradigms import MotorImagery
import mne
import numpy as np

# Suppress MOABB logs
moabb.set_log_level("info")

def get_dataset(subject_ids=None):
    """
    Fetches the BCI Competition IV 2a dataset (BNCI2014001).
    
    Args:
        subject_ids (list of int, optional): List of subject IDs to load (1-9). 
                                             If None, loads all subjects.
    
    Returns:
        dataset: The MOABB dataset object.
    """
    dataset = BNCI2014001()
    if subject_ids:
        dataset.subject_list = subject_ids
    return dataset

def load_data(subject_id, fmin=4, fmax=38):
    """
    Loads data for a specific subject, applying basic bandpass filtering via MOABB paradigm.
    
    Args:
        subject_id (int): Subject ID (1-9).
        fmin (float): Low cut-off frequency.
        fmax (float): High cut-off frequency.
        
    Returns:
        X (numpy array): EEG data of shape (n_trials, n_channels, n_samples).
        y (numpy array): Labels.
        metadata (pandas DataFrame): Metadata for trials.
    """
    # Define the paradigm (Motor Imagery)
    # We use 'LeftHand', 'RightHand', 'Feet', 'Tongue'
    paradigm = MotorImagery(n_classes=4, fmin=fmin, fmax=fmax, tmin=0, tmax=4.0, baseline=None, resample=250)
    
    dataset = get_dataset([subject_id])
    
    print(f"Loading data for Subject {subject_id}...")
    X, y, metadata = paradigm.get_data(dataset=dataset, subjects=[subject_id])
    
    return X, y, metadata

if __name__ == "__main__":
    # Test loading for Subject 1
    X, y, meta = load_data(1)
    print(f"Data shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Classes: {np.unique(y)}")
