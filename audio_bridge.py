"""
audio_bridge.py — Run this on Windows ONLY
Streams mic audio to WSL2 via TCP socket.
Keep this running whenever you use the GD Analyzer.
"""
import pyaudio
import socket
import struct
import time

SAMPLE_RATE = 16000
CHUNK_MS    = 30
CHUNK       = int(SAMPLE_RATE * CHUNK_MS / 1000) # 480 frames
HOST        = "127.0.0.1"
PORT        = 9876

p = pyaudio.PyAudio()

print("=== GD Analyzer Audio Bridge ===")
print("Available microphones:")
for i in range(p.get_device_count()):
    info = p.get_device_info_by_index(i)
    if info["maxInputChannels"] > 0:
        print(f"  [{i}] {info['name']}")

stream = p.open(
    format=pyaudio.paInt16,
    channels=1,
    rate=SAMPLE_RATE,
    input=True,
    frames_per_buffer=4096,
)
print(f"\nMic open. Connecting to WSL2 on port {PORT}...")
print("Keep this window open while using the app.\n")

while True:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.connect((HOST, PORT))
        print(f"Connected to WSL2. Streaming audio...")
        while True:
            data = stream.read(CHUNK, exception_on_overflow=False)
            sock.sendall(struct.pack(">I", len(data)) + data)
    except KeyboardInterrupt:
        print("Stopped.")
        break
    except Exception as e:
        print(f"Connection lost ({e}) — retrying in 2s...")
        time.sleep(2)

stream.stop_stream()
stream.close()
p.terminate()