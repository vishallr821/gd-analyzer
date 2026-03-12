import os
import time
import struct
import numpy as np
import pyaudio
import webrtcvad
import sys

def get_rms(block):
    # Get root mean square to measure volume
    count = len(block)/2
    if count == 0: return 0
    format = "%dh"%(count)
    shorts = struct.unpack( format, block )
    sum_squares = 0.0
    for sample in shorts:
        n = sample / 32768.0
        sum_squares += n*n
    return np.sqrt( sum_squares / count )

def diagnostic():
    pa = pyaudio.PyAudio()
    print("--- AUDIO DIAGNOSTIC TOOL (v2) ---")
    
    # 1. List devices
    print("\n1. Available Input Devices:")
    default_idx = pa.get_default_input_device_info()['index']
    
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if info.get('maxInputChannels', 0) > 0:
            is_default = " (DEFAULT)" if i == default_idx else ""
            print(f"   [{i}] {info['name']}{is_default}")

    # Allow user to pick a device index
    target_idx = default_idx
    if len(sys.argv) > 1:
        try:
            target_idx = int(sys.argv[1])
            print(f"\nTargeting User-Selected Device Index: [{target_idx}]")
        except ValueError:
            print(f"\nInvalid index argument. Using Default: [{target_idx}]")
    else:
        print(f"\nUsing Default Device Index: [{target_idx}]")
        print("Tip: Run 'python debug_audio.py 21' to test a specific index (e.g. Stereo Mix).")

    # 2. Test Stream
    SAMPLE_RATE = 16000
    CHUNK_MS = 30
    CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_MS / 1000)
    
    print(f"\n2. Testing Device [{target_idx}] for 10 seconds...")
    print("   Speak now! I will show Volume (RMS) and VAD (Speech Detection)")
    print("   " + "-"*50)
    print("   {:>10} | {:>10} | {:>10}".format("Time (s)", "Volume", "Is Speech?"))
    print("   " + "-"*50)

    try:
        vad1 = webrtcvad.Vad(1) # Medium sensitivity

        stream = pa.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=SAMPLE_RATE,
            input=True,
            input_device_index=target_idx,
            frames_per_buffer=CHUNK_SIZE
        )

        start_time = time.time()
        last_print_time = 0
        
        while time.time() - start_time < 10:
            data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
            rms = get_rms(data)
            is_speech = vad1.is_speech(data, SAMPLE_RATE)
            
            elapsed = time.time() - start_time
            # Print every 0.5 seconds
            if elapsed - last_print_time > 0.5:
                status = "VOICE" if is_speech else "SILENCE"
                print("   {:>10.1f} | {:>10.4f} | {:>10}".format(
                    elapsed, rms, status
                ))
                last_print_time = elapsed

        stream.stop_stream()
        stream.close()
    except Exception as e:
        print(f"\n❌ Error opening/reading device [{target_idx}]: {e}")
        print("Check if the device is busy or if the sample rate (16000) is supported.")
    finally:
        pa.terminate()

    print("\nDiagnostic Finished.")

if __name__ == "__main__":
    diagnostic()
