import pylsl
import pickle
import time
import os
from datetime import datetime


def collect_training_data():
    """Collect blink and no-blink EEG data for training"""

    # Connect to Muse
    print("Looking for Muse stream...")
    streams = pylsl.resolve_byprop('type', 'EEG')
    inlet = pylsl.StreamInlet(streams[0])
    print("✓ Connected to Muse!\n")

    # Storage
    blink_samples = []
    noblink_samples = []

    # ===== COLLECT BLINK DATA =====
    input("Press ENTER, then BLINK REPEATEDLY for 30 seconds...")
    print("🟢 Recording BLINKS now... go!\n")

    start = time.time()
    while time.time() - start < 30:
        sample, timestamp = inlet.pull_sample()
        blink_samples.append(sample)

    print(f"✓ Collected {len(blink_samples)} blink samples\n")

    # ===== COLLECT NO-BLINK DATA =====
    input("Press ENTER, then STAY STILL (no blinking!) for 30 seconds...")
    print("🔵 Recording BASELINE now... stay still!\n")

    start = time.time()
    while time.time() - start < 30:
        sample, timestamp = inlet.pull_sample()
        noblink_samples.append(sample)

    print(f"✓ Collected {len(noblink_samples)} no-blink samples\n")



    # ===== SAVE DATA =====

    # Create data folder if it doesn't exist  - created in mlblink_detect/data/raw
    # os.makedirs('data/raw', exist_ok=True)

    # Save to mlblink_detect/data/raw regardless of where script is run from
    # 1. os.path.abspath(__file__) → full path to the script: .../mlblink_detect/scripts/1_collect_blinks.py
    # 2. os.path.dirname(...) once → goes up one level: .../mlblink_detect/scripts/
    # 4. os.path.join(base_dir, 'data', 'raw') → builds .../mlblink_detect/data/raw/

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(base_dir, 'data', 'raw')
    os.makedirs(raw_dir, exist_ok=True)

    # Create timestamp for filenames
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save both datasets

    # blink_file = f'data/raw/blink_{timestamp}.pkl'
    # noblink_file = f'data/raw/noblink_{timestamp}.pkl'

    #regardless of where script was run from
    blink_file = os.path.join(raw_dir, f'blink_{timestamp}.pkl')
    noblink_file = os.path.join(raw_dir, f'noblink_{timestamp}.pkl')

    with open(blink_file, 'wb') as f:
        pickle.dump(blink_samples, f)

    with open(noblink_file, 'wb') as f:
        pickle.dump(noblink_samples, f)

    print("=" * 50)
    print("DATA SAVED!")
    print(f"Blink data: {blink_file}")
    print(f"No-blink data: {noblink_file}")
    print("=" * 50)


if __name__ == "__main__":
    collect_training_data()