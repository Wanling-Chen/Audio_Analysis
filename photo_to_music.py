import random
from PIL import Image
import numpy as np
import soundfile as sf


#1.读取图片、设定大小，数据放在array中
image = Image.open("1.jpg").convert("L") #灰度图
image = image.resize((14, 14))
image_data = np.array(image)



#储存melody
melody =[]
#2.获取所有数据
for col in range(image_data.shape[1]): #data.shape[0]是行数，垂直方向
#提取平均亮度
   brightness = np.mean(image_data[:, col])
#映射midi音高
   midi_note = np.interp(brightness,[0,255],[20,100]) #映射亮度，亮度范围，映射的音高范围
   melody.append(midi_note)


#3.midi转频率
def midi_to_freq(midi):
   return 440 * (2**((midi - 69) / 12))
#4.生成正弦波
def sine_wave(frequency, duration, sample_rate):
   t = np.linspace(0, duration, int(duration * sample_rate), endpoint=False)
   y = 0.5 * np.sin(2 * np.pi * frequency * t)
   return y

#5.设定采样率
sr= 44100
final_audio = np.array([]) #存放音频数据




#6.构建旋律
for midi in melody:
   freq = midi_to_freq(midi)
   dur = random.uniform(0.1, 1)
   amp = random.uniform(0.3, 1)
   wave = sine_wave(freq, dur, sr)
   final_audio = np.concatenate((final_audio, wave))



#4.保存
sf.write("photo.wav", final_audio, sr)
print("音频已生成")

