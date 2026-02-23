import wfdb
import numpy as np
import os
from tqdm import tqdm  # pip install tqdm (optional, for progress bar)

# ================= CONFIGURATION =================
DATA_PATH = r"C:/Users/30060006/downloads/ecgdb/data/"
OUTPUT_FILENAME = "ludb_lead_i_dataset.npz"
TRAIN_RANGE = range(1, 101)  # Patients 1-100
TEST_RANGE = range(101, 201)  # Patients 101-200
FIXED_LENGTH = 5000  # LUDB records are typically 10s @ 500Hz = 5000 samples

# Class mappings
CLASS_MAP = {
    'p': 1,
    'N': 2,  # QRS
    't': 3
}


def get_labels_from_annotation(annotation, signal_length):
    """
    Converts LUDB annotations (symbols) into a time-series mask.
    0: Background, 1: P, 2: QRS, 3: T
    Logic: Uses '(' (onset) and ')' (offset) combined with peak symbols.
    """
    labels = np.zeros(signal_length, dtype=np.int8)

    symbols = annotation.symbol
    samples = annotation.sample

    # State variables
    current_onset = None
    current_peak_type = None

    for i, sym in enumerate(symbols):
        if sym == '(':
            current_onset = samples[i]
            current_peak_type = None  # Reset peak type

        elif sym in CLASS_MAP:
            # We found a peak inside a wave
            current_peak_type = CLASS_MAP[sym]

        elif sym == ')':
            current_offset = samples[i]

            # If we have a valid triplet (onset -> peak -> offset)
            if current_onset is not None and current_peak_type is not None:
                # Fill the range in the labels array
                # Ensure indices are within bounds
                start = max(0, current_onset)
                end = min(signal_length, current_offset)
                labels[start:end] = current_peak_type

            # Reset state
            current_onset = None
            current_peak_type = None

    return labels


def load_dataset(patient_ids):
    X_list = []
    Y_list = []

    print(f"Processing {len(patient_ids)} records...")

    for pid in patient_ids:
        record_name = str(pid)
        file_path_root = os.path.join(DATA_PATH, record_name)

        try:
            # 1. Load Record (Signal)
            record = wfdb.rdrecord(file_path_root)

            # Lead I is usually index 0 in LUDB, but let's be safe and check names if possible
            # or strictly follow your instruction "use only lead i data"
            # LUDB leads are typically: i, ii, iii, avr, avl, avf, v1...v6
            # We assume Lead I is at index 0 based on standard LUDB format.
            signal = record.p_signal[:, 0]

            # Handle Length (Pad or Crop to FIXED_LENGTH)
            if len(signal) > FIXED_LENGTH:
                signal = signal[:FIXED_LENGTH]
            elif len(signal) < FIXED_LENGTH:
                padding = np.zeros(FIXED_LENGTH - len(signal))
                signal = np.concatenate([signal, padding])

            # Normalize Signal (Z-score normalization is standard for CNNs)
            # Avoid division by zero
            if np.std(signal) != 0:
                signal = (signal - np.mean(signal)) / np.std(signal)
            else:
                signal = signal - np.mean(signal)

            # 2. Load Annotation (Labels) for Lead I (extension 'i')
            # Note: wfdb.rdann might fail if file doesn't exist, wrapped in try/except
            ann = wfdb.rdann(file_path_root, 'i')

            # Generate Mask
            mask = get_labels_from_annotation(ann, FIXED_LENGTH)

            # Append
            X_list.append(signal)
            Y_list.append(mask)

        except Exception as e:
            print(f"Error processing Patient {pid}: {e}")
            continue

    # Convert to NumPy arrays
    # X shape: (Num_Patients, Samples, 1) -> Channel last format usually preferred by Keras/TF
    X = np.array(X_list).astype(np.float32)
    X = np.expand_dims(X, axis=-1)

    # Y shape: (Num_Patients, Samples)
    Y = np.array(Y_list).astype(np.int8)

    return X, Y


if __name__ == "__main__":
    if not os.path.exists(DATA_PATH):
        print(f"Error: Path not found: {DATA_PATH}")
    else:
        print("--- Loading Training Data (1-100) ---")
        X_train, y_train = load_dataset(TRAIN_RANGE)

        print("--- Loading Test Data (101-200) ---")
        X_test, y_test = load_dataset(TEST_RANGE)

        print("\nDataset Stats:")
        print(f"X_train shape: {X_train.shape}")
        print(f"y_train shape: {y_train.shape}")
        print(f"X_test shape:  {X_test.shape}")
        print(f"y_test shape:  {y_test.shape}")

        # Save to disk
        np.savez(OUTPUT_FILENAME, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)
        print(f"\nSuccess! Dataset saved to {OUTPUT_FILENAME}")
        print("Classes: 0=Background, 1=P-wave, 2=QRS, 3=T-wave")