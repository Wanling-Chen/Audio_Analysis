import whisper1
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

#加载模型
model = whisper.load_model("small")

#使用模型识别语言
result = model.transcribe("speech_demo.mp3")

#输出文本和时间
print("识别结果：")
for seg in result['segments']:
    start = seg['start']
    end = seg['end']
    text = seg['text']
    print(f"{start:.2f} - {end:.2f}: {text}")

#统计语速
for seg in result['segments']:
    duration =seg['end'] - seg['start']
    num_words = len(seg['text'].spilt())
    speed = num_words / duration
    print(f"语速：{speed:.2f} 词/秒")


#节奏计算
y, sr = librosa.load("speech_demo.mp3")
temo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
beat_times = librosa.frames_to_time(beat_frames, sr=sr)

print(f"\ntempo: {tempo[0].2f}BPM")
print("前5个节拍点（秒）：", beat_times[:5])

#可视化
plt.figure(figsize=(12, 4))
librosa.display.waveshow(y, sr=sr)
plt.vlines(beat_times, -0.5, 0.5, color='blue', label='节拍点')
plt.title('tempo check')
plt.xlabel('Times(seconds)')
plt.legend() #图例
plt.tight_layout() #自动调整布局
plt.savefig("task1_waveform_with_beats.png")
plt.show()
