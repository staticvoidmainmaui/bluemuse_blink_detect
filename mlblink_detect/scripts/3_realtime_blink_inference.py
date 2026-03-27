import pylsl
import pickle
import numpy as np
from collections import deque
import os


def extract_features(eeg_window):
    """
    Same feature extraction as training
    Takes 256 samples x 4 channels, returns 6 features
    """
    af7 = eeg_window[:, 1]
    af8 = eeg_window[:, 2]

    features = [
        np.max(af7) - np.min(af7),  # Peak-to-peak AF7
        np.max(af8) - np.min(af8),  # Peak-to-peak AF8
        np.std(af7),  # Standard deviation AF7
        np.std(af8),  # Standard deviation AF8
        np.mean(np.abs(af7)),  # Mean absolute value AF7
        np.mean(np.abs(af8))  # Mean absolute value AF8
    ]

    return np.array(features)


def run_realtime_detection(model_path):
    """
    Real-time blink detection using trained model
    """

    print("=" * 60)
    print("REAL-TIME BLINK DETECTION")
    print("=" * 60)

    # --- Load Model ---
    print("\n[1/3] Loading model...")

    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    print(f"  ✓ Loaded model from: {os.path.basename(model_path)}")

    # --- Connect to Muse ---
    print("\n[2/3] Connecting to Muse...")

    streams = pylsl.resolve_byprop('type', 'EEG')
    inlet = pylsl.StreamInlet(streams[0])

    print("  ✓ Connected to Muse!")

    # --- Start Detection ---
    print("\n[3/3] Starting detection...")
    print("\nDetecting blinks in real-time... (Ctrl+C to stop)")
    print("-" * 60)

    # Rolling buffer (1 second = 256 samples)
    buffer = deque(maxlen=256)

    # Fill initial buffer
    print("Filling buffer...")
    for _ in range(256):
        sample, _ = inlet.pull_sample()
        buffer.append(sample)

    print("✓ Buffer ready - now detecting!\n")

    try:
        while True:
            # Get new sample
            sample, _ = inlet.pull_sample()
            buffer.append(sample)

            # Extract features from current 1-second window
            window = np.array(buffer)
            features = extract_features(window)

            # Predict
            prediction = model.predict([features])[0]
            confidence = model.predict_proba([features])[0]

            # Only print when blink detected
            if prediction == 1:
                blink_confidence = confidence[1] * 100
                print(f"👁️  BLINK DETECTED! (Confidence: {blink_confidence:.1f}%)")

                # Here's where you'd send signal to Unreal Engine
                # For now, just print

    except KeyboardInterrupt:
        print("\n" + "=" * 60)
        print("Detection stopped")
        print("=" * 60)


if __name__ == "__main__":
    # UPDATE THIS PATH to your model
    #Or update the script to point to a specific model (e.g.):
    #model_path = os.path.join(base_dir, 'models', 'blink_model_20260130_121204.pkl')
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, 'models', 'best_model')

    # Check if model exists
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found at {model_path}")
        print("\nAvailable models:")
        models_dir = os.path.join(base_dir, 'models')
        if os.path.exists(models_dir):
            for f in os.listdir(models_dir):
                if f.endswith('.pkl'):
                    print(f"  - {f}")
        exit(1)

    run_realtime_detection(model_path)