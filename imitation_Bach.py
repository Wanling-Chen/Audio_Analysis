import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from keras.models import Model
from keras.layers import Input, LSTM, Dense
from keras.utils import to_categorical


# pitch and duration
pitches = [73, 64, 57, 57, 71, 59, 56, 69, 66, 61, 54, 71, 64, 59, 56, 73,
           64, 57, 57, 76, 64, 59, 56, 73, 64, 57, 57, 69, 64, 49]
durations = [0.5, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
             1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]

pitches *= 10
durations *= 10

seq_len = 10
X_combined, y_pitch, y_dur = [], [], []

for i in range(len(pitches) - seq_len):
    pitch_seq = pitches[i:i+seq_len]
    dur_seq = durations[i:i+seq_len]
    X_combined.append(np.stack((pitch_seq, dur_seq), axis=-1))
    y_pitch.append(pitches[i+seq_len])
    y_dur.append(durations[i+seq_len])

X_combined = np.array(X_combined)
y_pitch = to_categorical(y_pitch, num_classes=128)
y_dur = to_categorical(np.array(y_dur), num_classes=4)


input_layer = Input(shape=(seq_len, 2))
lstm = LSTM(128, return_sequences=True)(input_layer)
lstm = LSTM(128)(lstm)
pitch_output = Dense(128, activation='softmax', name='pitch')(lstm)
dur_output = Dense(4, activation='softmax', name='dur')(lstm)

model = Model(inputs=input_layer, outputs=[pitch_output, dur_output])
model.compile(loss='categorical_crossentropy', optimizer='adam')


num_epochs = 100
perplexities_pitch = []
perplexities_dur = []

for epoch in range(num_epochs):
    history = model.fit(X_combined, {'pitch': y_pitch, 'dur': y_dur}, epochs=1, verbose=1)
    loss_pitch = history.history['pitch_loss'][0]
    loss_dur = history.history['dur_loss'][0]
    perplexities_pitch.append(np.exp(loss_pitch))
    perplexities_dur.append(np.exp(loss_dur))


seed = X_combined[-1]
generated_pitch = []
generated_dur = []
for _ in range(30):
    pred_pitch, pred_dur = model.predict(seed.reshape(1, seq_len, 2), verbose=0)
    next_pitch = np.argmax(pred_pitch)
    next_dur = np.argmax(pred_dur)
    generated_pitch.append(next_pitch)
    generated_dur.append(next_dur if next_dur > 0 else 1)
    seed = np.vstack((seed[1:], [[next_pitch, next_dur]]))




def midi_to_freq(midi): return 440 * (2 ** ((midi - 69) / 12))


def envelope(length):
    a = int(0.01 * length)
    d = int(0.15 * length)
    s = int(0.3 * length)
    r = length - a - d - s

    return np.concatenate([
        np.linspace(0, 1, a),
        np.linspace(1, 0.6, d),
        np.full(s, 0.6),
        np.linspace(0.6, 0, r)
    ])


def make_note(midi, dur_class, sr=44100):
    dur_map = {1: 0.3, 2: 0.6, 3: 0.9}
    dur = dur_map.get(dur_class, 0.5)
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    freq = midi_to_freq(midi)
    vibrato = 5 * np.sin(2 * np.pi * 5 * t)  # add vibrato

    wave = (
            0.7*np.sin(2*np.pi*freq*t) +
            0.2*np.sin(4*np.pi*freq*t) +
            0.1*np.sin(6*np.pi*freq*t) +
            0.05 *np.sin(8 * np.pi * freq * t))

    return wave * envelope(len(wave))

sr = 44100
final_audio = np.concatenate([
    make_note(p, d, sr) for p, d in zip(generated_pitch, generated_dur)
])
sf.write("I'm new Bach.wav", final_audio, sr)

print("pitch：",generated_pitch)
print("duration：", generated_dur)



# draw
plt.plot(perplexities_pitch, label="Pitch Perplexity")
plt.plot(perplexities_dur, label="Duration Perplexity")
plt.xlabel("Epoch")
plt.ylabel("Perplexity")
plt.title("Training Perplexity")
plt.legend()
plt.savefig("perplexity_plot.png")
plt.show()