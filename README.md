# Kafka-Duplex

Research prototype for an action-conditioned full-duplex speech model. The model listens in 200ms chunks, explicitly predicts turn-taking actions (`LISTEN` / `SPEAK` / `BACKCHANNEL`), and conditionally generates agent speech — making turn-taking a first-class prediction target rather than an emergent behavior.

## Key Idea

Traditional duplex models rely on silence tokens to implicitly manage turn-taking. Kafka-Duplex instead adds an explicit 3-way action head to the LM backbone, then conditions speech generation on the predicted action. This validates whether explicit action-conditioned duplex generation works at small scale.

## Architecture

```
User Audio → CosyVoice Encoder (frozen) → SmolLM2-360M + Action Head → CosyVoice Decoder (frozen) → Agent Audio
```

- **~360M** trainable parameters (SmolLM2-360M backbone + action head)
- **200ms chunks** with 10 speech tokens per chunk
- **3 actions**: `LISTEN`, `SPEAK`, `BACKCHANNEL`
- Frozen CosyVoice encoder/decoder for speech tokenization

## Setup

```bash
git clone https://github.com/Pranavharshans/Kafka-Duplex.git
cd Kafka-Duplex

# Create virtual environment
python -m venv .venv
source .venv/bin/activate
pip install torch torchaudio transformers
```

Copy and edit the runtime config:
```bash
cp configs/runtime.example.env configs/runtime.env
```

## Usage

### Probe speech tokens
```bash
python scripts/probe_cosyvoice_tokens.py --input-wav <file.wav>
```

### Run mocked duplex loop
```bash
python scripts/run_mock_duplex.py
```

### Train Stage 1 (from Hugging Face dataset)
```bash
bash scripts/run_stage1_from_hf.sh
```

### Run offline duplex inference
```bash
python scripts/run_offline_duplex_audio.py --input-wav <file.wav>
```

## Project Structure

```
Kafka-Duplex/
├── kafka_duplex/          # Core library
│   ├── stage1.py          # Stage 1 model definition
│   ├── token_interface.py # Token encoding/decoding
│   ├── audio.py           # Audio I/O utilities
│   ├── codec.py           # CosyVoice codec interface
│   ├── chunks.py          # 200ms chunk assembler/parser
│   └── schema.py          # Token, action, and chunk schema
├── models/
│   └── stage1_model.py    # SmolLM2 + action head architecture
├── training/
│   ├── stage1_train.py    # Training loop
│   └── stage1_dataset.py  # Dataset builder
├── inference/
│   ├── mock_duplex.py     # Mocked duplex loop
│   └── offline_duplex_audio.py  # Real audio duplex inference
├── scripts/               # Dataset build, eval, upload scripts
├── configs/               # Runtime and training configs
├── eval/                  # Evaluation utilities
├── data/                  # Dataset manifests
├── ARCHITECTURE.md        # Full architecture spec and PRD
└── PHASES.md              # Implementation phase tracker
```

## Training Targets

| Metric | Target |
|--------|--------|
| Trainable Parameters | ~360M |
| Turn-taking latency | 200-400ms |
| Chunk size | 200ms |
| Training cost | ~$60-80 cloud |
| Training time | ~45-55 GPU-hours |
| Inference hardware | 8GB+ GPU (12GB+ recommended) |

## Docs

- [ARCHITECTURE.md](ARCHITECTURE.md) — Full system design, model architecture, and PRD
- [PHASES.md](PHASES.md) — Implementation phase tracker with completion status
