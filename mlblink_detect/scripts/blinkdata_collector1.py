import pylsl
import numpy as np
import pickle
from datetime import datetime


class BlinkDataCollector:
    def __init__(self):
        self.blink_samples = []
        self.no_blink_samples = []

    def collect_labeled_data(self, duration=60):
        """Collect training data with your manual labels"""
        streams = pylsl.resolve_stream('type', 'EEG')
        inlet = pylsl.StreamInlet(streams[0])

        print("Collecting BLINK data - blink repeatedly for 30 seconds")
        # Collect while you're blinking
        start = time.time()
        while time.time() - start < 30:
            sample, timestamp = inlet.pull_sample()
            self.blink_samples.append(sample)

        print("Collecting NO-BLINK data - stay still for 30 seconds")
        # Collect baseline
        start = time.time()
        while time.time() - start < 30:
            sample, timestamp = inlet.pull_sample()
            self.no_blink_samples.append(sample)

        self.save_data()