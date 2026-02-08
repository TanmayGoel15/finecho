from faster_whisper import WhisperModel

model = WhisperModel("base", device="cpu", compute_type="int8")

segments, info = model.transcribe("call1.mp4")

with open("transcript.txt", "w") as f:
    for segment in segments:
        f.write(segment.text.strip() + " ")

print("Transcript saved to transcript.txt")
