# AGENTS.md

This file provides guidance to Codex (Codex.ai/code) when working with code in this repository.

## Project Overview

Senselab is a Python package for processing and analyzing behavioral data (primarily voice/speech, but also text and video) using reproducible pipelines. It uses uv for dependency management and supports Python 3.11 to 3.14; `.python-version` pins the development interpreter.

## Build and Development Commands

```bash
# Install dependencies (full development setup)
uv sync --all-extras --group dev --group docs

# Install pre-commit hooks (required before committing)
uv run pre-commit install

# Run all tests with coverage
uv run pytest

# Run a single test file
uv run pytest src/tests/audio/tasks/preprocessing_test.py

# Run a specific test function
uv run pytest src/tests/audio/tasks/preprocessing_test.py::test_function_name -v

# Type checking
uv run mypy .

# Linting
uv run ruff check
uv run ruff check --fix  # auto-fix issues

# Spell checking
uv run codespell

# Generate documentation locally
uv run pdoc src/senselab -t docs_style/pdoc-theme --docformat google
```

## Architecture

### Module Structure

```
src/senselab/
├── audio/           # Audio processing (largest module)
│   ├── data_structures/  # Audio, AudioClassificationResult
│   ├── tasks/            # Processing operations by capability
│   └── workflows/        # audio_analysis, triage, health_measurements, explore_conversation
├── video/           # Video processing
│   ├── data_structures/  # Video, Pose
│   └── tasks/            # facial_analysis, scene_description, pose_estimation, target_speaker_extraction, input_output
├── text/            # Text processing
│   └── tasks/            # conversation_analysis, decision_model, embeddings_extraction, pii_detection, sentiment_analysis
└── utils/           # Shared utilities
    ├── data_structures/  # SenselabDataset, DeviceType, SenselabModel, Language
    └── tasks/            # batching, dimensionality_reduction, pooling, etc.
```

### Key Design Patterns

**Data Containers**: `Audio` and `Video` classes use lazy loading (private `_waveform`/`_frames` with property accessors). All data structures are Pydantic v2 models.

**Model Abstraction**: `SenselabModel` is the base class with provider-specific subclasses (`HFModel`, `SpeechBrainModel`, `PyannoteAudioModel`, etc.) that validate model IDs on instantiation.

**Task Organization**: Each task module has an `api.py` with public functions and backend-specific implementations (e.g., `huggingface.py`, `speechbrain.py`). Functions accept data objects, model specs, device, and return typed results.

**Device Handling**: `DeviceType` enum (CPU, CUDA, MPS) with dtype mapping for cross-platform compatibility.

### Audio Tasks

Key audio processing capabilities in `audio/tasks/`:
- `speech_to_text/` - ASR transcription
- `speaker_verification/`, `speaker_embeddings/`, `speaker_diarization/`
- `speech_enhancement/`, `voice_activity_detection/`
- `voice_cloning/`, `text_to_speech/`
- `forced_alignment/`, `features_extraction/`
- `classification/` - includes speech emotion recognition
- `preprocessing/` - resample, filter, normalize
- `data_augmentation/`, `quality_control/`

## Code Style

- Google-style docstrings (enforced by ruff with `convention = "google"`)
- Line length: 120 characters
- Type hints required (mypy with pydantic plugin)
- Tests located in `src/tests/` mirroring the package structure
- Test files must be named `*_test.py`

## System Requirements

- macOS requires ARM64 (Apple Silicon); Intel Macs are not supported
- FFmpeg shared libraries (version below 8) for `torchcodec`; see System Requirements in README.md
- Docker required for some video models (MediaPipe-based estimators)
- CUDA libraries for GPU support, matching the version the installed PyTorch wheels expect; check the host and `torch.version.cuda` rather than assuming a version
- HuggingFace token (`HF_TOKEN` env var) for many models
