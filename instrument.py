import numpy as np
import soundfile as sf

# === 1. MIDI 转频率函数 ===
def midi_to_freq(midi):
    return 440 * (2 ** ((midi - 69) / 12))

# === 2. 包络函数（简化 ADSR） ===
def envelope(length, sr):
    attack = int(0.1 * length)     # 10% 上升
    release = int(0.2 * length)    # 20% 下降
    sustain = length - attack - release

    # 三部分拼接
    env = np.concatenate([
        np.linspace(0, 1, attack),               # Attack
        np.ones(sustain),                        # Sustain
        np.linspace(1, 0, release)               # Release
    ])
    return env

# === 3. 合成一个音符的波形（带包络）===
def make_note(midi, dur=0.6, sr=44100):
    freq = midi_to_freq(midi)
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    wave = np.sin(2 * np.pi * freq * t)
    env = envelope(len(wave), sr)
    return wave * env  # 加包络！

# === 4. 合成一串音符 ===
melody = [60, 62, 65, 67, 69, 72]
sr = 44100
audio = np.concatenate([make_note(midi, dur=0.5, sr=sr) for midi in melody])

# === 5. 导出音频 ===
sf.write("envelope_sine.wav", audio, sr)
print("音频已导出，听起来比纯正弦波更像乐器！")