# Find Merkato — Bilingual AI Assistant (ML Component)

**Find Merkato** is a market discovery and pedestrian navigation system for Addis Ababa's Merkato.  
This directory (`ai-assistant/`) contains the Machine Learning and AI foundation for the bilingual (**Amharic** and **English**) voice assistant.

> **Status:** Initial ML project foundation, configuration, data validation/splitting pipelines, evaluation metrics, and model/service interfaces. Models are **not** pre-trained or evaluated yet; run the dataset preparation and training pipelines after installing dependencies.

---

## 1. Project Overview

The ML component supports an AI-powered bilingual voice assistant capable of understanding spoken Amharic and English user queries about Merkato shops, products, landmarks, and pedestrian routes.

Planned capabilities:
1. **Automatic Speech Recognition (ASR):** Transcribe spoken Amharic and English queries into text (Whisper / wav2vec 2.0 experimentation).
2. **Bilingual Intent Classification:** Classify transcribed queries into 8 domain-specific intents using multilingual Transformers (`xlm-roberta-base` / `bert-base-multilingual-cased`).
3. **Text-to-Speech (TTS):** Synthesize spoken responses in Amharic and English (interface placeholder ready for future backend integration).
4. **Prediction API:** Serve intent classification (and future speech endpoints) via FastAPI for the Find Merkato backend.

---

## 2. AI Assistant Architecture

```text
Spoken Audio (Amharic / English)
        │
        ▼
[ SpeechToTextService ]  (Whisper / wav2vec 2.0, 16 kHz mono)
        │  transcribed text
        ▼
[ IntentPredictionService ]  (Fine-tuned XLM-RoBERTa / mBERT)
        │  {"text", "language", "intent", "confidence"}
        ▼
Find Merkato Backend & Navigation Engine (external)
        │  response text
        ▼
[ TextToSpeechService ]  (Placeholder interface for Amharic/English TTS)
```

Supported intents (8 classes):
1. `search_product`
2. `search_shop`
3. `get_directions`
4. `alternative_route`
5. `search_landmark`
6. `market_information`
7. `greeting`
8. `unknown`

---

## 3. Technologies and Dependencies

- **Language:** Python 3.11+
- **Deep Learning & NLP:** PyTorch, Hugging Face `transformers`, `datasets`, `evaluate`, `accelerate`, `sentencepiece`
- **Audio Processing:** `librosa`, `soundfile`, `torchaudio`, `jiwer` (WER/CER)
- **Data Science & Visualization:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`
- **API & Configuration:** `fastapi`, `uvicorn`, `pydantic`, `PyYAML`, `python-dotenv`
- **Development & Testing:** `pytest`, `pytest-cov`, `httpx`, `notebook`, `ipykernel`, `ruff`

Runtime dependencies are defined in `requirements.txt` and `pyproject.toml`; development dependencies are separated in `requirements-dev.txt`.

---

## 4. Project Folder Structure

```text
ai-assistant/
├── datasets/
│   ├── raw/
│   │   ├── dataset_et/             # Local cache for Dataset.ET (gitignored)
│   │   ├── fleurs/                 # Local cache for Google FLEURS (gitignored)
│   │   └── intents/                # Raw bilingual JSONL intent examples
│   ├── processed/
│   │   ├── speech/{train,validation,test}/
│   │   └── intents/{train,validation,test}.jsonl
│   ├── samples/                    # Small local audio test samples
│   └── manifests/                  # Cleaned speech metadata manifests
├── notebooks/                      # Exploratory & experiment notebooks (01–05)
├── src/find_merkato_ai/
│   ├── data/                       # Loaders, cleaning, audio validation, splitting
│   ├── models/                     # Intent classifier model wrapper
│   ├── training/                   # Intent classifier training pipeline
│   ├── evaluation/                 # Accuracy/P/R/F1/CM & WER/CER evaluation
│   ├── services/                   # ASR, intent prediction, TTS interfaces
│   ├── api/                        # FastAPI prediction service
│   └── utils/                      # YAML config loader and structured logging
├── configs/                        # dataset_config.yaml, model_config.yaml, training_config.yaml
├── tests/                          # Pytest unit test suite
├── reports/{dataset,model}/        # Dataset inspection and evaluation outputs
├── checkpoints/                    # Saved model checkpoints (gitignored)
├── logs/                           # Runtime and training logs (gitignored)
├── scripts/                        # CLI scripts for download, prep, training
├── .env.example
├── .gitignore
├── requirements.txt
├── requirements-dev.txt
└── pyproject.toml
```

---

## 5. Python Environment Setup

Ensure **Python 3.11 or newer** is installed, then navigate to `ai-assistant/`:

### Windows (PowerShell)
```powershell
cd ai-assistant
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### Linux / macOS
```bash
cd ai-assistant
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Copy `.env.example` to `.env` and adjust settings (such as `HF_TOKEN` if needed):

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**Linux / macOS:**
```bash
cp .env.example .env
```

---

## 6. Dependency Installation

Install runtime and development dependencies plus the editable local package:

```bash
pip install -r requirements-dev.txt
pip install -e .
```

To install only production/runtime dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

---

## 7. Dataset Download Instructions

Large speech datasets are **not** downloaded automatically during setup. Download them explicitly when ready using `scripts/download_datasets.py`:

```bash
# Inspect/stream metadata without downloading full audio archives
python scripts/download_datasets.py --dataset all --streaming

# Download Dataset.ET (Amharic speech)
python scripts/download_datasets.py --dataset dataset_et

# Download Google FLEURS (am_et and en_us)
python scripts/download_datasets.py --dataset fleurs
```

---

## 8. Dataset Preparation Instructions

### Speech Datasets
- **Dataset.ET (`snapwre/amharic-speech`, v0.2.0):** Official `train`, `validation`, and `test` splits are preserved as published (never randomly re-split). Speaker (`speaker_id`) and prompt (`prompt`) metadata are preserved.
- **Google FLEURS (`google/fleurs`, `am_et` & `en_us`):** Each language subset's published splits are inspected independently using `inspect_hf_speech_splits` rather than assuming identical split structure to Dataset.ET.

### Bilingual Intent Dataset
Clean, validate, and split `datasets/raw/intents/bilingual_intents.jsonl` using a leakage-aware 70/15/15 split (`paraphrase_group` and `speaker_id` kept intact within splits):

```bash
python scripts/prepare_datasets.py
```

Outputs:
- `datasets/processed/intents/train.jsonl`
- `datasets/processed/intents/validation.jsonl`
- `datasets/processed/intents/test.jsonl`
- `reports/dataset/intent_dataset_report.json`

---

## 9. How to Run Tests

Run the unit test suite from `ai-assistant/`:

```bash
pytest
```

With coverage:

```bash
pytest --cov=find_merkato_ai --cov-report=term-missing
```

---

## 10. How to Train the Intent Classifier

After preparing the intent splits (`datasets/processed/intents/*.jsonl`) and reviewing `configs/model_config.yaml` and `configs/training_config.yaml`:

```bash
python scripts/run_training.py
```

This trains the configured multilingual Transformer (`xlm-roberta-base` by default), saves the best checkpoint to `checkpoints/intent_classifier/best_model/`, and runs test evaluation.

---

## 11. How to Evaluate the Model

Evaluation runs automatically after `scripts/run_training.py` (unless `--skip-eval` is passed), or can be invoked from Python via `find_merkato_ai.evaluation.evaluate_intent.run_evaluation_from_config()`.

Metrics computed and saved to `reports/model/`:
- Overall **Accuracy**, **Precision**, **Recall**, **F1-score**, and **Confusion Matrix**
- Separate **Amharic (`am`)** and **English (`en`)** metric breakdowns
- ASR **WER** and **CER** helpers in `find_merkato_ai.evaluation.metrics.compute_asr_metrics`

---

## 12. How to Run the Future Prediction API

Once a trained intent classifier checkpoint exists at `INTENT_MODEL_PATH` (or `checkpoints/intent_classifier/best_model`):

```bash
uvicorn find_merkato_ai.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Endpoints:
- `GET /health` — Service health status
- `POST /predict-intent` — Predict intent (`{"text": "Where can I buy berbere?", "language": "en"}`)
- `POST /transcribe` — Placeholder (`501`) for future ASR endpoint
- `POST /synthesize` — Placeholder (`501`) for future TTS endpoint

---

## 13. Dataset Sources and Licenses

| Dataset | Source | Role | Notes / License |
| --- | --- | --- | --- |
| **Dataset.ET (Amharic Speech v0.2.0)** | [snapwre/amharic-speech](https://huggingface.co/datasets/snapwre/amharic-speech) | Primary Amharic ASR | 16,866 recordings, ~51.5 hrs, 493 speakers. Check Hugging Face dataset card for license terms. |
| **Google FLEURS** | [google/fleurs](https://huggingface.co/datasets/google/fleurs) | Multilingual ASR (`am_et`, `en_us`) | CC BY 4.0 (verify dataset card on Hugging Face). |
| **Custom Bilingual Intent Dataset** | `datasets/raw/intents/bilingual_intents.jsonl` | Intent classification | Team-curated Amharic & English Merkato utterances across 8 intents. |

---

## 14. Team Contribution Guidelines

1. **Branching:** Create feature branches from `main` (e.g., `feat/asr-whisper-baseline`, `data/expand-amharic-intents`).
2. **Never commit large artifacts:** Raw audio, Hugging Face caches, `.env`, and model checkpoints are gitignored—keep them local.
3. **Configuration over hardcoding:** Add hyperparameters and paths to `configs/*.yaml` rather than hardcoding in Python modules.
4. **Code quality & tests:** Add type hints, docstrings, logging (`get_logger`), and unit tests under `tests/`. Run `pytest` and `ruff check src tests scripts` before opening a PR.
5. **Expand intent data safely:** Add new examples to `datasets/raw/intents/bilingual_intents.jsonl` with `paraphrase_group` tags when adding paraphrases, then re-run `python scripts/prepare_datasets.py`.
