# CLAUDE.md — Kafka-Duplex

Research prototype: action-conditioned full-duplex speech model with explicit turn-taking control.

## Architecture

- SmolLM2-360M backbone + 3-way action head (`LISTEN` / `SPEAK` / `BACKCHANNEL`)
- Frozen CosyVoice encoder/decoder for speech tokenization
- 200ms chunks, 10 speech tokens per chunk

## Key modules

- `kafka_duplex/schema.py` — canonical token, action, and chunk schema
- `kafka_duplex/chunks.py` — 200ms chunk assembler/parser
- `kafka_duplex/codec.py` — CosyVoice codec interface
- `kafka_duplex/stage1.py` — Stage 1 model forward pass
- `models/stage1_model.py` — SmolLM2 + action head architecture
- `training/stage1_train.py` — training loop
- `inference/mock_duplex.py` — mocked duplex loop (no real audio)
- `inference/offline_duplex_audio.py` — real audio duplex inference

## Quick commands

```bash
python scripts/probe_cosyvoice_tokens.py --input-wav <file.wav>
python scripts/run_mock_duplex.py
bash scripts/run_stage1_from_hf.sh
python scripts/run_offline_duplex_audio.py --input-wav <file.wav>
```

## Docs

- `ARCHITECTURE.md` — full system design and PRD
- `PHASES.md` — implementation phase tracker
