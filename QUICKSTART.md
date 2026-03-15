# GD Analyzer — Quick Start Guide

## Prerequisites
- Python 3.10+
- Microphone connected
- [HuggingFace account](https://huggingface.co) with accepted model licenses (see Step 3)
- OpenAI or Grok API key

---

## Step 1 — Clone & create environment

```bash
git clone <repo-url>
cd gd_analyzer

# conda (recommended)
conda create -n gd-analyzer python=3.10 -y
conda activate gd-analyzer

# or venv
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS / Linux
```

## Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Linux/macOS only:** Install PortAudio before the above step.
> ```bash
> sudo apt install portaudio19-dev   # Ubuntu
> brew install portaudio             # macOS
> ```

## Step 3 — Accept HuggingFace model licenses

1. Create a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
2. Accept licenses for all three models:
   - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
   - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
   - [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)

## Step 4 — Configure environment

```bash
cp .env.example .env
```

Edit `.env` with your keys:

```ini
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxx
LLM_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
LLM_PROVIDER=openai          # openai | grok | local
```

## Step 5 — Run

```bash
python -m streamlit run ui/app.py
```

The app opens at `http://localhost:8501`. Press **Start Session** to begin recording.

---

## Common Issues

| Error | Fix |
|---|---|
| `Failed to load pyannote model` | Check `HF_TOKEN` in `.env` and confirm all 3 licenses are accepted |
| `No audio devices found` | Ensure a microphone is connected |
| `LLM API key invalid` | Verify `LLM_API_KEY` in `.env` |
| `CUDA out of memory` | Set `whisper_model_size: tiny` in `config/settings.yaml` |

For full documentation see [README.md](README.md).
