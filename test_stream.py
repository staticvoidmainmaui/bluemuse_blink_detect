from pylsl import StreamInlet, resolve_byprop

print("Looking for Muse stream...")
streams = resolve_byprop('type', 'EEG')
inlet = StreamInlet(streams[0])
print("Connected!")

while True:
    sample, timestamp = inlet.pull_sample()
    print(f"TP9: {sample[0]:.2f}  AF7: {sample[1]:.2f}  AF8: {sample[2]:.2f}  TP10: {sample[3]:.2f}")