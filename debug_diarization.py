import os
from dotenv import load_dotenv
from pyannote.audio import Pipeline

def check_diarization_setup():
    load_dotenv()
    token = os.getenv("HF_TOKEN")
    
    if not token:
        print("Error: HF_TOKEN not found in .env file.")
        return

    print(f"Testing HuggingFace token: {token[:5]}...{token[-5:]}")
    
    try:
        print("Attempting to load 'pyannote/speaker-diarization-3.1'...")
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1", 
            token=token
        )
        print("Success! The model loaded correctly.")
        
    except Exception as e:
        error_msg = str(e)
        print("\nFAILED TO LOAD MODEL")
        print(f"Error Message: {error_msg}")
        
        if "403" in error_msg or "gated" in error_msg.lower():
            print("\nREASON: License not accepted.")
            print("You must accept BOTH of these licenses on HuggingFace:")
            print("1. https://huggingface.co/pyannote/speaker-diarization-3.1")
            print("2. https://huggingface.co/pyannote/segmentation-3.0")
            print("\nMake sure you click 'Acknowledge' or 'Accept' on BOTH pages while logged in.")
        elif "401" in error_msg:
            print("\nREASON: Invalid Token.")
            print("Double check your HF_TOKEN in .env. Ensure there are no quotes or extra spaces.")
        else:
            print("\nREASON: System/Network error.")
            print(f"Details: {error_msg}")

if __name__ == "__main__":
    check_diarization_setup()
