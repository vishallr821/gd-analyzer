# GD Analyzer

Real-time **Group Discussion Analyzer** — captures microphone audio, performs speaker
diarization and transcription, then uses an LLM to score participants on communication,
leadership, reasoning, and more.

---

## System Requirements

| Requirement | Details |
|---|---|
| **Python** | 3.10 or later |
| **OS** | Windows 10/11, macOS 12+, Ubuntu 20.04+ |
| **GPU** | Optional — CUDA-capable GPU for faster diarization/transcription |
| **PortAudio** | Required for PyAudio on **Linux** (`sudo apt install portaudio19-dev`) and **macOS** (`brew install portaudio`). Pre-bundled on Windows. |
| **RAM** | 4 GB minimum (8 GB recommended with GPU) |

---

## Quick Start (First-Run Guide)

### 1. Create a virtual environment

```bash
# Using conda (recommended)
conda create -n gd-analyzer python=3.10 -y
conda activate gd-analyzer

# Or using venv
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. HuggingFace Token & Model License

The diarization engine uses pyannote.audio models hosted on HuggingFace:

1. Create a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
2. **Accept the model license** at [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1).
3. Also accept [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0).
4. Finally, accept the [community PLDA model](https://huggingface.co/pyannote/speaker-diarization-community-1).

> ⚠️ **Both steps are required.** Without accepting the licenses, the model will fail to download.

### 4. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env`:

```ini
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxx
LLM_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
LLM_PROVIDER=openai
```

| Variable | Required | Description |
|---|---|---|
| `HF_TOKEN` | ✅ | HuggingFace token for pyannote models |
| `LLM_API_KEY` | ✅ | API key for LLM provider (OpenAI, Grok) |
| `LLM_PROVIDER` | ✅ | `openai`, `grok`, or `local` |

### 5. Run the application

```bash
python -m streamlit run ui/app.py
```

---

## Configuration

All tunable parameters live in `config/settings.yaml`. Environment variables override YAML values.

| Section | Key Parameters |
|---|---|
| **Audio** | `sample_rate`, `chunk_duration_ms`, `vad_aggressiveness` |
| **Diarization** | `diarization_batch_seconds`, `max_speakers`, `min_speakers` |
| **Transcription** | `whisper_model_size` (tiny/base/small/medium/large-v3), `confidence_threshold` |
| **LLM** | `llm_provider`, `llm_model_name`, `llm_batch_word_count`, `llm_temperature` |
| **UI** | `poll_interval_seconds`, `transcript_scroll_height_px` |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        Streamlit UI (ui/app.py)                  │
│    ┌─────────────┐  ┌────────────────┐  ┌─────────────────────┐  │
│    │ Speaker List │  │ Transcript View│  │ Chart + Scorecard   │  │
│    └──────┬───────┘  └───────┬────────┘  └──────────┬──────────┘  │
│           └──────────────────┼───────────────────────┘            │
│                              │ polls every 1.5s                  │
└──────────────────────────────┼───────────────────────────────────┘
                               │
                    ┌──────────▼──────────┐
                    │ SessionOrchestrator  │
                    │  (core/orchestrator) │
                    └──────────┬──────────┘
                               │
         ┌─────────────────────┼─────────────────────┐
         │                     │                     │
   ┌─────▼──────┐     ┌───────▼────────┐    ┌───────▼────────┐
   │  Thread 1   │     │   Thread 2     │    │   Thread 3     │
   │  AUDIO      │     │  DIARIZATION   │    │  ANALYSIS      │
   │             │     │                │    │                │
   │ AudioCapture│     │ Diarizer +     │    │ PromptBuilder  │
   │ → VAD       │     │ Transcriber +  │    │ → LLMClient    │
   │ → 12s buffer│────▶│ Aligner        │───▶│ → ResponseParser│
   │             │queue│ → Utterances   │queue│ → Scorecard    │
   └─────────────┘     └────────────────┘    └────────────────┘
```

**Data flow:** Mic PCM → VAD filter → 12s buffer (queue) → diarize + transcribe →
align → Utterances (queue) → accumulate 300 words → LLM → scored JSON.

---

## Project Structure

```
gd_analyzer/
├── core/             # Audio capture, VAD, diarization, transcription, alignment, orchestrator
├── analysis/         # LLM client, prompt builder, response scorer
├── models/           # Pydantic data models & settings
├── ui/               # Streamlit frontend (components, state)
├── utils/            # Structured logging
├── config/           # YAML settings & prompt templates
├── tests/            # Pytest suite & fixtures
├── reports/          # Auto-generated JSON session reports
├── logs/             # JSON-formatted session log files
└── requirements.txt
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```

---

## Known Limitations

- **CPU-only**: Expect 3–5 second latency per diarization buffer on CPU.
  With a CUDA GPU, processing is near real-time.
- **Speaker count**: Tested with up to 6 speakers. Performance may degrade beyond that.
- **Language**: Default language is English (`en`). Change `transcription_language`
  in `settings.yaml` for other languages.
- **Microphone**: Only one input device is used at a time. Multi-device mixing
  is not supported.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'pyaudio'` | **Linux/Mac:** Install PortAudio first (`sudo apt install portaudio19-dev` or `brew install portaudio`), then `pip install pyaudio`. **Windows:** `pip install pyaudio` should work directly. |
| `RuntimeError: Failed to load pyannote diarization model` | Ensure `HF_TOKEN` is set in `.env` and you have accepted BOTH model licenses on HuggingFace (speaker-diarization-3.1 **and** segmentation-3.0). |
| `streamlit: command not found` | Run with `python -m streamlit run ui/app.py` instead, or ensure your virtualenv is activated. |
| `CUDA out of memory` | Reduce `whisper_model_size` to `tiny` or `base` in `settings.yaml`. |
| `No audio devices found` | Check that a microphone is connected. Run `python -c "import pyaudio; p=pyaudio.PyAudio(); print([p.get_device_info_by_index(i) for i in range(p.get_device_count())])"` to list devices. |
| `LLM API key invalid` | Verify `LLM_API_KEY` in `.env`. For Grok, use the X.AI API key. |
| Log files too large | Logs are in `logs/session_{date}.log`. Delete old files as needed. |

---

## License

Private — all rights reserved.
