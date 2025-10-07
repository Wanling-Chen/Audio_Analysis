from music21 import corpus, note, chord

score = corpus.parse('bach/bwv66.6')

notes = []
durations = []

for element in score.flatten().notes:
    if isinstance(element, note.Note):
        notes.append(element.pitch.midi)
        durations.append(element.quarterLength)
    elif isinstance(element, chord.Chord):
        notes.append(element.pitches[0].midi)
        durations.append(element.quarterLength)

# 打印前30个
print("notes =", notes[:30])
print("durations =", durations[:30])
