"""This module provides a factory for managing Hugging Face ASR pipelines.

To ensure correct functionality, call `transcribe_audios_with_transformers` serially or,
if you need to process multiple audios in parallel, pass the entire list of audios to the
function at once, rather than calling the function with one audio at a time.
"""

import time
from typing import Any, Dict, List, Optional, Union, cast

from transformers import Pipeline, pipeline

from senselab.audio.data_structures import Audio
from senselab.audio.tasks.speech_to_text.token_confidence import (
    capture_token_confidence,
    merge_confidence_blocks,
    whisper_token_ids,
)
from senselab.utils.data_structures import (
    DeviceType,
    HFModel,
    Language,
    ScriptLine,
    _select_device_and_dtype,
)
from senselab.utils.data_structures.logging import logger
from senselab.utils.data_structures.model import get_huggingface_token
from senselab.utils.dependencies import load_hf_resilient

_LONGEST_PROMPT = 4  # Whisper's start, language, task and no-timestamps tokens


def _most_new_tokens(model: Any) -> int:  # noqa: ANN401 — a transformers Whisper model
    """Return the most tokens a Whisper model can generate for one window."""
    positions = model.config.max_target_positions
    previous_text = positions // 2 if getattr(model.generation_config, "condition_on_prev_tokens", False) else 0
    return positions - _LONGEST_PROMPT - previous_text


def _attach_token_confidence(script_lines: List[ScriptLine], confidences: List[Dict[str, Any]]) -> None:
    """Attach captured per-token confidence onto the emitted `ScriptLine`s, in place.

    Alignment rules, in order:

    1. **One block per line** — the batch case; assign 1:1.
    2. **Single line, many blocks** — Whisper long-form calls ``generate`` once per
       30 s window, so one transcript accumulates several blocks. Merge them:
       concatenate the entropies, average the log-probabilities, and keep the
       least no-speech probability (speech in one window is speech in the recording).
    3. **Anything else** — counts we can't map confidently; leave the fields
       ``None`` rather than risk attributing one audio's confidence to another.
    """
    if not confidences:
        return

    if len(confidences) == len(script_lines):
        for line, block in zip(script_lines, confidences):
            _set_confidence(line, block)
        return

    if len(script_lines) == 1:
        _set_confidence(script_lines[0], merge_confidence_blocks(confidences))
        return

    logger.debug(
        f"Token confidence not attached: {len(confidences)} generate call(s) for "
        f"{len(script_lines)} transcript(s) — no unambiguous mapping."
    )


def _set_confidence(line: ScriptLine, block: Dict[str, Any]) -> None:
    """Copy one confidence block onto a `ScriptLine`."""
    line.avg_logprob = block.get("avg_logprob")
    line.no_speech_prob = block.get("no_speech_prob")
    line.token_entropy = block.get("token_entropy")


class HuggingFaceASR:
    """Factory for creating and caching Hugging Face ASR pipelines.

    Pipelines are cached per *(model, revision, timestamps level, generation limits,
    chunk length, batch size, device)* so repeated calls with the same settings reuse
    the initialized pipeline.
    """

    _pipelines: Dict[str, Pipeline] = {}

    @classmethod
    def _get_hf_asr_pipeline(
        cls,
        model: HFModel,
        return_timestamps: Union[str, bool, None],
        max_new_tokens: int,
        chunk_length_s: Optional[int],
        batch_size: int,
        device: Optional[DeviceType] = None,
    ) -> Pipeline:
        """Get or create a Hugging Face ASR pipeline.

        Args:
            model (HFModel): The Hugging Face model.
            return_timestamps (Optional[str]): The level of timestamp details.
            max_new_tokens (int): The maximum number of new tokens.
            chunk_length_s (int, optional): The length of audio chunks in seconds, or ``None`` to leave it
                to each call.
            batch_size (int): The batch size for processing.
            device (Optional[DeviceType]): The device to run the model on.

        Returns:
            Pipeline: The ASR pipeline.
        """
        device, _ = _select_device_and_dtype(
            user_preference=device, compatible_devices=[DeviceType.CUDA, DeviceType.CPU]
        )
        key = (
            f"{model.path_or_uri}-{model.revision}-{return_timestamps}-"
            f"{max_new_tokens}-{chunk_length_s}-{batch_size}-{device.value}"
        )
        if key not in cls._pipelines:
            # `return_timestamps` is handled differently per model family in
            # transformers' AutomaticSpeechRecognitionPipeline:
            #   * CTC models accept only "char" or "word" (False raises).
            #   * Whisper accepts True / False / "word" / "segment".
            #   * Other generative seq2seq (e.g., IBM Granite Speech 3.3)
            #     accept None/False but raise on any timestamp request.
            # When the caller asked for return_timestamps=False, the safest
            # path across all three is to OMIT the kwarg and let each
            # pipeline class default to its no-timestamps mode.
            # NOTE: ``revision`` is deliberately NOT passed here. ``load_hf_resilient``
            # resolves the requested ref to an immutable commit SHA once and injects
            # ``revision=<sha>`` (no ``local_files_only`` — it would leak into
            # ``pipeline``'s generate kwargs), so huggingface_hub's commit-hash
            # shortcut loads from cache with no per-call Hub version check (the 429
            # source). ``token`` here is used for resolution and forwarded to ``pipeline``.
            pipeline_kwargs: Dict[str, Any] = {
                "task": "automatic-speech-recognition",
                "model": model.path_or_uri,
                "max_new_tokens": max_new_tokens,
                "batch_size": batch_size,
                "device": device.value,
                "token": get_huggingface_token(),
            }
            if chunk_length_s is not None:
                pipeline_kwargs["chunk_length_s"] = chunk_length_s
            if return_timestamps is not False:
                pipeline_kwargs["return_timestamps"] = return_timestamps
            cls._pipelines[key] = cast(
                Pipeline,
                load_hf_resilient(
                    pipeline,
                    repo_id=str(model.path_or_uri),
                    revision=model.revision or "main",
                    **pipeline_kwargs,  # type: ignore[arg-type]
                ),
            )
        return cls._pipelines[key]

    @classmethod
    def transcribe_audios_with_transformers(
        cls,
        audios: List[Audio],
        model: Optional[HFModel] = None,
        language: Optional[Language] = None,
        return_timestamps: Union[str, bool, None] = "word",
        max_new_tokens: Optional[int] = None,
        chunk_length_s: Optional[int] = None,
        batch_size: int = 1,
        device: Optional[DeviceType] = None,
    ) -> List[ScriptLine]:
        """Transcribe a list of `Audio` objects with a cached HF ASR pipeline.

        Initializes (or reuses) a Transformers ASR pipeline and decodes all inputs
        in one call. Output keys are normalized (``"timestamp"`` → ``"timestamps"``)
        before converting to `ScriptLine`.

        Requirements:
            - **Mono** input (shape `[1, T]`). Stereo is rejected.
            - Sampling rate must match the model’s **expected sampling rate**
              (read from the pipeline’s `feature_extractor.sampling_rate`).

        Args:
            audios (list[Audio]):
                Audio objects to transcribe (mono, correct sampling rate).
            model (HFModel, optional):
                HF model to use. Defaults to ``HFModel("openai/whisper-tiny")``.
            language (Language, optional):
                Language hint (lowercased and passed via `generate_kwargs` when supported).
            return_timestamps (str | bool | None, optional):
                Timestamp granularity. Defaults to ``"word"``. Pass ``False``
                to skip timestamp output entirely (required for HF ASR models
                that don't natively produce timestamps, e.g., IBM Granite
                Speech 3.3 — the underlying pipeline raises if you ask for
                timestamps it cannot produce).
            max_new_tokens (int, optional):
                Decoder limit per chunk or window. Defaults to ``128``, and for a Whisper
                model without chunking to the most the model allows. Without chunking, a
                warning is logged when a window reaches the limit without an end token.
            chunk_length_s (int, optional):
                Chunk length (seconds) of the pipeline's chunking; ``0`` turns it off.
                Defaults to ``0`` for Whisper models, which then decode long audio
                with their own sequential long-form algorithm, and to ``30`` for other
                models. Without chunking, if any input of a Whisper model is over
                30 s, the inputs are decoded one at a time. ``30`` brings back chunked
                decoding of Whisper, which a checkpoint without ``no_timestamps_token_id``
                needs for long audio.
            batch_size (int, optional):
                Pipeline batch size. Defaults to ``1``.
                Note: large values can degrade timestamp quality for long audios
                (see HF issue discussions).
            device (DeviceType, optional):
                Inference device; supports ``CPU`` and ``CUDA`` here. If ``None``,
                the backend will choose ``CUDA`` if available, otherwise ``CPU``.

        Returns:
            list[ScriptLine]: One transcript per input audio (order-preserving).

        Raises:
            ValueError:
                If inputs are not mono or their sampling rate mismatches the model.
            RuntimeError | OSError:
                Any underlying HF/Transformers loading or runtime error.

        Example (default model, CPU):
            >>> from pathlib import Path
            >>> from senselab.audio.data_structures import Audio
            >>> a1 = Audio(filepath=Path("sample1.wav").resolve())
            >>> lines = HuggingFaceASR.transcribe_audios_with_transformers([a1])
            >>> lines[0].text

        Example (small Whisper, CUDA, word timestamps):
            >>> from pathlib import Path
            >>> from senselab.audio.data_structures import Audio
            >>> from senselab.utils.data_structures import HFModel, DeviceType, Language
            >>> a1 = Audio(filepath=Path("sample1.wav").resolve())
            >>> mdl = HFModel(path_or_uri="openai/whisper-small", revision="main")
            >>> lines = HuggingFaceASR.transcribe_audios_with_transformers(
            ...     [a1],
            ...     model=mdl,
            ...     language=Language.EN,
            ...     return_timestamps="word",
            ...     chunk_length_s=30,
            ...     batch_size=1,
            ...     device=DeviceType.CUDA,
            ... )
            >>> lines[0].timestamps
        """
        if model is None:
            model = HFModel(path_or_uri="openai/whisper-tiny")

        def _audio_to_huggingface_dict(audio: Audio) -> Dict:
            """Convert an Audio object to a dictionary that can be used by the transformers pipeline.

            Args:
                audio (Audio): The audio object.

            Returns:
                Dict: The dictionary representation of the audio object.
            """
            return {
                "array": audio.waveform.squeeze().numpy(),
                "sampling_rate": audio.sampling_rate,
            }

        def _rename_key_recursive(
            obj: Union[Dict, List, object], old_key: str, new_key: str
        ) -> Union[Dict, List, object]:
            """Recursively rename keys in a dictionary."""
            if isinstance(obj, dict):
                for key in list(obj.keys()):
                    if key == old_key:
                        obj[new_key] = obj.pop(old_key)
                    elif isinstance(obj[key], (dict, list)):
                        obj[key] = _rename_key_recursive(obj[key], old_key, new_key)
            elif isinstance(obj, list):
                obj = [_rename_key_recursive(item, old_key, new_key) for item in obj]
            return obj

        def _sanitize_timestamps_recursive(obj: Union[Dict, List, object]) -> Union[Dict, List, object]:
            """Clamp backend timestamp artifacts to a valid non-negative range."""
            if isinstance(obj, dict):
                if "timestamps" in obj and isinstance(obj["timestamps"], (list, tuple)) and len(obj["timestamps"]) == 2:
                    start, end = obj["timestamps"]
                    if start is not None:
                        start = max(0.0, float(start))
                    if end is not None:
                        end = max(0.0, float(end))
                    if start is not None and end is not None and end < start:
                        end = start
                    obj["timestamps"] = [start, end]
                for key, value in list(obj.items()):
                    if isinstance(value, (dict, list)):
                        obj[key] = _sanitize_timestamps_recursive(value)
            elif isinstance(obj, list):
                obj = [_sanitize_timestamps_recursive(item) for item in obj]
            return obj

        # Take the start time of the pipeline initialization
        start_time_pipeline = time.time()
        # Get the Hugging Face pipeline
        pipe = HuggingFaceASR._get_hf_asr_pipeline(
            model=model,
            return_timestamps=return_timestamps,
            max_new_tokens=128 if max_new_tokens is None else max_new_tokens,
            chunk_length_s=chunk_length_s,
            batch_size=batch_size,
            device=device,
        )

        # Take the end time of the pipeline initialization
        end_time_pipeline = time.time()
        # Print the time taken for initialize the hugging face ASR pipeline
        elapsed_time_pipeline = end_time_pipeline - start_time_pipeline
        logger.info(f"Time taken to initialize the hugging face ASR pipeline: {elapsed_time_pipeline:.2f} seconds")

        feature_extractor = getattr(pipe, "feature_extractor", None)
        if feature_extractor is None:
            raise ValueError("Internal error: The Hugging Face pipeline does not have a feature extractor.")

        # Retrieve the expected sampling rate from the Hugging Face model
        expected_sampling_rate = cast(int, getattr(feature_extractor, "sampling_rate", None))
        if expected_sampling_rate is None:
            raise ValueError("Internal error: The Hugging Face model does not specify an expected sampling rate.")

        # Check that all audio objects are mono
        for audio in audios:
            if audio.waveform.shape[0] != 1:
                raise ValueError(f"Stereo audio is not supported. Got {audio.waveform.shape[0]} channels")
            if audio.sampling_rate != expected_sampling_rate:
                raise ValueError(
                    f"Incorrect sampling rate. Expected {expected_sampling_rate}, got {audio.sampling_rate}"
                )

        is_whisper = getattr(pipe, "type", None) == "seq2seq_whisper"
        call_kwargs: Dict[str, Any] = {}
        if chunk_length_s is None and not is_whisper:
            call_kwargs["chunk_length_s"] = 30
        sequential = is_whisper and not chunk_length_s
        generate_kwargs: Dict[str, Any] = {"num_beams": 1}
        if language:
            generate_kwargs["language"] = f"{language.name.lower()}"
        if sequential and max_new_tokens is None:
            generate_kwargs["max_new_tokens"] = _most_new_tokens(pipe.model)
        # Whisper's sequential long-form decoding takes inputs longer than the feature extractor's window.
        is_long = [sequential and audio.waveform.shape[-1] > feature_extractor.n_samples for audio in audios]
        # The pipeline cannot stack input features of different lengths into one batch.
        groups = [[i] for i in range(len(audios))] if any(is_long) else [list(range(len(audios)))]

        # Take the start time of the transcription
        start_time_transcription = time.time()
        no_speech_token_id, special_token_ids = whisper_token_ids(pipe)
        script_lines: List[ScriptLine] = []
        at_limit: Optional[List[int]] = [] if is_whisper else None
        for group in groups:
            # Long-form decoding predicts timestamps even when the caller wants none.
            text_only_long = not return_timestamps and any(is_long[i] for i in group)
            # Run the pipeline, observing the decoder's own per-token confidence as it
            # goes (FR-017). The pipeline discards generate's scores before postprocess,
            # so the seam wraps `model.generate` rather than passing `output_scores`
            # through `generate_kwargs` — see token_confidence.py for why.
            with capture_token_confidence(
                pipe,
                no_speech_token_id=no_speech_token_id,
                special_token_ids=special_token_ids,
                at_limit=at_limit,
            ) as token_confidences:
                transcriptions = pipe(
                    [_audio_to_huggingface_dict(audios[i]) for i in group],
                    generate_kwargs=dict(generate_kwargs),
                    **call_kwargs,
                    **({"return_timestamps": True} if text_only_long else {}),
                )
            if text_only_long:
                for transcription in transcriptions:
                    transcription.pop("chunks", None)

            # Rename the "timestamp" key to "timestamps"
            transcriptions = _rename_key_recursive(transcriptions, "timestamp", "timestamps")
            # Whisper can emit tiny negative timestamps (for example -0.02s) on short clips.
            # Clamp them here so ScriptLine keeps enforcing non-negative times.
            transcriptions = _sanitize_timestamps_recursive(transcriptions)

            # Convert the pipeline output to ScriptLine objects
            lines = [ScriptLine.from_dict(cast(Dict[str, Any], t)) for t in cast(List, transcriptions)]
            _attach_token_confidence(lines, token_confidences)
            script_lines.extend(lines)

        if at_limit:
            logger.warning(
                f"{len(at_limit)} decoding window(s) reached max_new_tokens without an end token; "
                "speech after that point may be missing."
            )

        # Take the end time of the transcription
        end_time_transcription = time.time()
        # Print the time taken for transcribing the audios
        elapsed_time_transcription = end_time_transcription - start_time_transcription
        logger.info(f"Time taken for transcribing the audios: {elapsed_time_transcription:.2f} seconds")

        return script_lines
