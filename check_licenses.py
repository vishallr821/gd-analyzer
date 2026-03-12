import os
import sys
from dotenv import load_dotenv
from pyannote.audio import Pipeline
import logging

# Suppress warnings for cleaner output
logging.getLogger("pyannote").setLevel(logging.ERROR)

def check_all_licenses():
    load_dotenv()
    token = os.getenv("HF_TOKEN")
    
    if not token:
        print("❌ Error: HF_TOKEN not found in .env file.")
        return

    models = [
        "pyannote/speaker-diarization-3.1",
        "pyannote/segmentation-3.0",
        "pyannote/speaker-diarization-community-1"
    ]

    print("--- HUGGINGFACE LICENSE CHECK ---")
    print(f"Token: {token[:5]}...{token[-5:]}\n")
    
    all_pass = True
    for model in models:
        print(f"Checking {model}...", end=" ", flush=True)
        try:
            # We use Pipeline.from_pretrained for the main model, 
            # for others we'll just check if we can access the repo
            from huggingface_hub import hf_hub_download
            
            # Try to just get the config or a small file
            if "community" in model:
                hf_hub_download(repo_id=model, filename="plda/xvec_transform.npz", token=token)
            elif "segmentation" in model:
                hf_hub_download(repo_id=model, filename="pytorch_model.bin", token=token)
            else:
                Pipeline.from_pretrained(model, token=token)
            
            print("✅ GRANTED")
        except Exception as e:
            all_pass = False
            print("❌ DENIED")
            if "403" in str(e) or "gated" in str(e).lower():
                print(f"   👉 ACCESS REQUIRED: Visit https://huggingface.co/{model} and accept the license.")
            else:
                print(f"   👉 ERROR: {e}")

    if all_pass:
        print("\n🎉 ALL LICENSES VERIFIED! You can now run 'python -m streamlit run ui/app.py'")
    else:
        print("\n⚠️  Some licenses are missing. The app will NOT work until you accept ALL of them.")

if __name__ == "__main__":
    check_all_licenses()
