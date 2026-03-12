"""
video_bridge.py — Run on Windows ONLY
Streams webcam frames to WSL2 via TCP socket.
Keep this running alongside audio_bridge.py.
"""
import cv2
import socket
import struct
import time
import pickle

HOST = "127.0.0.1"
PORT = 9877  # different port from audio (9876)
FPS  = 25
WIDTH, HEIGHT = 320, 240
JPEG_QUALITY = 55

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Cannot open webcam")
    exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
cap.set(cv2.CAP_PROP_FPS, FPS)

print(f"Webcam opened: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
      f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {FPS}fps")
print(f"Connecting to WSL2 on port {PORT}...")

frame_interval = 1.0 / FPS

while True:
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.connect((HOST, PORT))
        print("Connected to WSL2. Streaming video...")

        while True:
            t0 = time.time()
            ret, frame = cap.read()
            if not ret:
                print("Webcam read failed")
                break

            # Encode frame as JPEG
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            data = buf.tobytes()
            size = len(data)
            sock.sendall(struct.pack(">I", size) + data)

            # Maintain FPS
            elapsed = time.time() - t0
            sleep_time = frame_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("Stopped.")
        break
    except Exception as e:
        print(f"Connection lost ({e}) — retrying in 2s...")
        time.sleep(2)

cap.release()
