from pylsl import StreamInlet, resolve_byprop

print("Connecting...")
streams = resolve_byprop('type', 'EEG')
inlet = StreamInlet(streams[0])
print("Ready - try blinking!")

BLINK_THRESHOLD = 950  # Adjust based on your signal
cooldown = 0

while True:
    sample, timestamp = inlet.pull_sample()
    af7, af8 = sample[1], sample[2]  # Forehead channels

    avg = (abs(af7) + abs(af8)) / 2

    if avg > BLINK_THRESHOLD and cooldown == 0:
        print("👁️ BLINK DETECTED")
        cooldown = 150  # Ignore next [ 125 ] samples increased from -->50 (~200ms)

    if cooldown > 0:
        cooldown -= 1
