import pickle
import glob
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from datetime import datetime
import os


# ===== STEP 1: EXTRACT FEATURES =====
def extract_features(eeg_window):
    """
    Takes a window of EEG data (256 samples x 4 channels)
    Returns 6 feature values
    """
    # Muse channels: [TP9, AF7, AF8, TP10]
    # We care about AF7 (index 1) and AF8 (index 2) for blinks

    af7 = eeg_window[:, 1]  # All 256 samples from AF7 channel
    af8 = eeg_window[:, 2]  # All 256 samples from AF8 channel

    # Calculate features
    features = [
        np.max(af7) - np.min(af7),  # Peak-to-peak AF7
        np.max(af8) - np.min(af8),  # Peak-to-peak AF8
        np.std(af7),  # Standard deviation AF7
        np.std(af8),  # Standard deviation AF8
        np.mean(np.abs(af7)),  # Mean absolute value AF7
        np.mean(np.abs(af8))  # Mean absolute value AF8
    ]

    return np.array(features)


# ===== STEP 2: CREATE WINDOWS =====
def create_windows(data, window_size=256, step_size=128):
    """
    Splits continuous EEG data into overlapping windows

    window_size=256 → 1 second of data (at 256 Hz)
    step_size=128 → windows overlap by 50%
    """
    windows = []
    data_array = np.array(data)

    # Slide window across data
    for i in range(0, len(data_array) - window_size, step_size):
        window = data_array[i:i + window_size]
        windows.append(window)

    return windows


# ===== STEP 3: TRAIN THE MODEL =====
def train_model(blink_files, noblink_files):
    """
    Main training function.
    Accepts a single file path (str) or a list of file paths for each category.
    """

    print("=" * 60)
    print("TRAINING BLINK DETECTION MODEL")
    print("=" * 60)

    # --- Load Raw Data ---
    print("\n[1/6] Loading data files...")

    # Support both single file and multi-file input
    if isinstance(blink_files, str):
        blink_files = [blink_files]
    if isinstance(noblink_files, str):
        noblink_files = [noblink_files]

    blink_data = []
    for bf in blink_files:
        with open(bf, 'rb') as f:
            data = pickle.load(f)
            blink_data.extend(data)
            print(f"  ✓ Loaded {len(data)} blink samples from {os.path.basename(bf)}")

    noblink_data = []
    for nf in noblink_files:
        with open(nf, 'rb') as f:
            data = pickle.load(f)
            noblink_data.extend(data)
            print(f"  ✓ Loaded {len(data)} no-blink samples from {os.path.basename(nf)}")

    print(f"  Total: {len(blink_data)} blink, {len(noblink_data)} no-blink samples")

    # --- Create Windows ---
    print("\n[2/6] Creating 1-second windows...")

    blink_windows = create_windows(blink_data)
    noblink_windows = create_windows(noblink_data)

    print(f"  ✓ Created {len(blink_windows)} blink windows")
    print(f"  ✓ Created {len(noblink_windows)} no-blink windows")

    # --- Extract Features ---
    print("\n[3/6] Extracting features from each window...")

    X_blink = [extract_features(window) for window in blink_windows]
    X_noblink = [extract_features(window) for window in noblink_windows]

    print(f"  ✓ Extracted features (each window → 6 numbers)")

    # --- Prepare Dataset ---
    print("\n[4/6] Combining into training dataset...")

    # Combine all features
    X = np.array(X_blink + X_noblink)

    # Create labels (1 = blink, 0 = no blink)
    y = np.array([1] * len(X_blink) + [0] * len(X_noblink))

    print(f"  ✓ Dataset shape: {X.shape}")
    print(f"  ✓ Total examples: {len(y)}")
    print(f"     - Blinks: {sum(y == 1)}")
    print(f"     - No-blinks: {sum(y == 0)}")

    # --- Split Train/Test ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"  ✓ Training set: {len(X_train)} examples")
    print(f"  ✓ Testing set: {len(X_test)} examples")

    # --- Train Model ---
    print("\n[5/6] Training Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=100,  # 100 decision trees
        random_state=42  # For reproducibility
    )

    model.fit(X_train, y_train)

    print("  ✓ Model trained!")

    # --- Evaluate ---
    print("\n[6/6] Evaluating model performance...")

    train_accuracy = model.score(X_train, y_train)
    test_accuracy = model.score(X_test, y_test)

    print(f"  Training accuracy: {train_accuracy:.1%}")
    print(f"  Testing accuracy: {test_accuracy:.1%}")

    # --- Save Model ---
    print("\n" + "=" * 60)
    print("SAVING MODEL")
    print("=" * 60)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)

    # Save with timestamp (does not overwrite best_model.pkl)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = os.path.join(models_dir, f'blink_model_{timestamp}.pkl')

    with open(model_path, 'wb') as f:
        pickle.dump(model, f)

    print(f"\n✓ Model saved to: {model_path}")
    print(f"  (best_model.pkl was NOT overwritten)")
    print(f"  To promote this model, rename it to best_model.pkl")
    print("\n" + "=" * 60)

    return model


# ===== RUN IT =====
if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(base_dir, 'data', 'raw')

    # ---- MODE A: Single sesson (uncomment this, comment out Mode B) ----
    blink_file = os.path.join(raw_dir, 'blink_20260130_132101_tyler.pkl')
    noblink_file = os.path.join(raw_dir, 'noblink_20260130_132101_tyler.pkl')
    train_model(blink_file, noblink_file)

    # ---- MODE B: All sessions combined (uncomment this, comment out Mode A) ----
    # blink_files = sorted(glob.glob(os.path.join(raw_dir, 'blink_*.pkl')))
    # noblink_files = sorted(glob.glob(os.path.join(raw_dir, 'noblink_*.pkl')))
    # print(f"Found {len(blink_files)} blink files, {len(noblink_files)} noblink files")
    # train_model(blink_files, noblink_files)