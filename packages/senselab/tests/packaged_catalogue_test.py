"""The packaged catalogue: it loads, every Phase 2 model is pinned, and every license derives from its expression."""

from importlib import resources

import pytest
from senselab._api import generated  # noqa: F401 - importing it declares every backend
from senselab_core.kernel.declare import MODEL_RATE, REGISTRY
from senselab_core.runtime.catalogue import Catalogue

PHASE_2_MODELS = (
    "openai/whisper-large-v3-turbo",
    "nyralabs/CrisperWhisper2.0_turbo",
    "pyannote/speaker-diarization-community-1",
    "speechbrain/spkrec-ecapa-voxceleb",
    "google/gemma-4-31B-it-qat-w4a16-ct",
)
CLASSIFY_MODELS = ("MIT/ast-finetuned-audioset-10-10-0.4593", "superb/wav2vec2-base-superb-er", "jh4574/yamnet")
TEXT_CLASSIFY_MODELS = (
    "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "j-hartmann/emotion-english-distilroberta-base",
)
TEXT_EMBEDDINGS_MODELS = (
    "google/embeddinggemma-2",
    "ibm-granite/granite-embedding-small-english-r2",
    "sentence-transformers/all-MiniLM-L6-v2",
    "Qwen/Qwen3-Embedding-0.6B",
    "microsoft/harrier-oss-v1-270m",
)
PHASE_4_MODELS = ("facebook/wav2vec2-base", "openai/whisper-large-v3")
AFFECT_MODEL = "3loi/SER-Odyssey-Baseline-WavLM-Multi-Attributes"
VIDEO_MODELS = ("facebook/vjepa2-vitl-fpc64-256", "facebook/vjepa2-vitg-fpc64-256")
LOCALIZE_MODEL = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
GLIMMER_MODEL = "meta-models/Muse-Glimmer-1.5-30B"
DESCRIBE_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
PEOPLE_MODEL = "facebook/sam3"
FACE_MODELS = (
    "metrika-labs/FaceDetector-medium",
    "akhaliq/RetinaFace-R50",
    "litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range",
    "litert-community/MediaPipe-FaceLandmarker",
    "py-feat/face_multitask_v2",
    "py-feat/retinaface_r34",
    "opencv/face_detection_yunet",
    "opencv/face_recognition_sface",
    "https://raw.githubusercontent.com/sb-ai-lab/EmotiEffLib/8de2d590c5d6174cd6c381848db64da54daff46f/"
    "models/affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx",
)
POSE_MODELS = (
    "https://www.kaggle.com/api/v1/models/google/movenet/TfLite/singlepose-thunder-tflite-float16/1/download/4.tflite",
    "litert-community/MediaPipe-PoseLandmarker-Heavy",
    "Tau-J/RTMPose",
)
ENHANCE_MODEL = "speechbrain/sepformer-wham16k-enhancement"
FRCRN_MODEL = "alibabasglab/FRCRN_SE_16K"
SEPARATE_MODEL = "alibabasglab/MossFormer2_SS_16K"
KNN_VC_RELEASE = "https://github.com/bshall/knn-vc/releases/download/v0.1"
CONVERT_VOICE_MODELS = tuple(
    f"{KNN_VC_RELEASE}/{name}.pt" for name in ("prematch_g_02500000", "g_02500000", "WavLM-Large")
)
SCENE_QUALITY_MODEL = "pyannote/brouhaha"
NEMO_MODELS = (
    "nvidia/diar_sortformer_4spk-v1",
    "nvidia/diar_streaming_sortformer_4spk-v2",
    "nvidia/canary-qwen-2.5b",
)
NEMO_TOKENIZER = "Qwen/Qwen3-1.7B"
TURN_TAKING_MODEL, BACKCHANNEL_MODEL = "maai-kyoto/vap_en_kyoto", "maai-kyoto/vap_bc_en"
JAPANESE_SPLITTER = "nagisa==0.2.11/nagisa/data/nagisa_v001.model"
FACE_CASCADE = "opencv-python-headless==4.14.0.94/cv2/data/haarcascade_frontalface_default.xml"
PITCH_MODEL = "torchfcpe==0.0.4/torchfcpe/assets/fcpe_c_v001.pt"
TURN_TAKING_ENCODER = "https://dl.fbaipublicfiles.com/librilight/CPC_checkpoints/60k_epoch4-d0f474de.pt"
QWEN_MODELS = ("Qwen/Qwen3-ASR-1.7B", "drivendata/pasketti-word")
CLAIRIC_MODELS = ("Cloudflare/clairic", "Cloudflare/clairic-flash")
CLEF_MODELS = ("Cloudflare/clef", "Cloudflare/clef-flash")
ROLE_MODELS = ("AlexXu811/whisper-child-adult", "coml/VTC-2")
SYNTAX_MODELS = (
    "https://github.com/explosion/spacy-models/releases/download/"
    "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl",
    "stanfordnlp/stanza-en",
)
SPEECH_PROBABILITY_MODEL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/"
    "src/silero_vad/data/silero_vad.onnx"
)
ACTIVE_SPEAKER_MODEL = (
    "https://raw.githubusercontent.com/Junhua-Liao/LR-ASD/1b6dcd2d8fc2895683de6508ec6294ec47d388ca/"
    "weight/pretrain_AVA.model"
)
ALIGN_MODELS = (
    "Qwen/Qwen3-ForcedAligner-0.6B",
    "facebook/mms-1b-all",
    "drivendata/pasketti-phonetic",
)


def _packaged() -> Catalogue:
    return Catalogue.load(resources.files("senselab").joinpath("data", "catalogue.yaml").read_text("utf-8"))


SOURCES = (
    "3loi",
    "AlexXu811",
    "Cloudflare",
    "MIT",
    "Qwen",
    "Tau-J",
    "akhaliq",
    "alibabasglab",
    "cardiffnlp",
    "coml",
    "dl.fbaipublicfiles.com",
    "drivendata",
    "facebook",
    "github.com",
    "google",
    "ibm-granite",
    "j-hartmann",
    "jh4574",
    "litert-community",
    "maai-kyoto",
    "meta-models",
    "metrika-labs",
    "microsoft",
    "nvidia",
    "nyralabs",
    "openai",
    "opencv",
    "py-feat",
    "pyannote",
    "raw.githubusercontent.com",
    "sentence-transformers",
    "speechbrain",
    "stanfordnlp",
    "superb",
    "www.kaggle.com",
)
"""The owners and hosts the packaged models come from, sorted."""


@pytest.mark.contract
def test_packaged_catalogue_loads() -> None:
    """Every Phase 2 and 4 model is an entry pinned by identity; each task has a default; the hubs are allowlisted."""
    catalogue = _packaged()
    assert {e.id for e in catalogue.entries} == set(
        PHASE_2_MODELS
        + PHASE_4_MODELS
        + VIDEO_MODELS
        + CLASSIFY_MODELS
        + TEXT_CLASSIFY_MODELS
        + (
            ENHANCE_MODEL,
            FRCRN_MODEL,
            SEPARATE_MODEL,
            *CONVERT_VOICE_MODELS,
            SCENE_QUALITY_MODEL,
            LOCALIZE_MODEL,
            GLIMMER_MODEL,
            DESCRIBE_MODEL,
            PEOPLE_MODEL,
            AFFECT_MODEL,
        )
        + SYNTAX_MODELS
        + TEXT_EMBEDDINGS_MODELS
        + FACE_MODELS
        + POSE_MODELS
        + NEMO_MODELS
        + (NEMO_TOKENIZER,)
        + (TURN_TAKING_MODEL, BACKCHANNEL_MODEL, TURN_TAKING_ENCODER, PITCH_MODEL, JAPANESE_SPLITTER, FACE_CASCADE)
        + QWEN_MODELS
        + CLAIRIC_MODELS
        + CLEF_MODELS
        + ALIGN_MODELS
        + ROLE_MODELS
        + (ACTIVE_SPEAKER_MODEL, SPEECH_PROBABILITY_MODEL, "nvidia/gliner-PII")
    )
    for task in ("audio.speech_to_text", "audio.embeddings", "text.pii_spans"):
        assert catalogue.default(task).id in PHASE_2_MODELS
    assert catalogue.entry("openai/whisper-large-v3-turbo").license.commercial_use == "yes"
    assert catalogue.entry("nyralabs/CrisperWhisper2.0_turbo").license.commercial_use == "no"
    assert catalogue.entry("pyannote/speaker-diarization-community-1").license.gated
    for model in PHASE_4_MODELS:
        assert catalogue.entry(model).license.commercial_use == "yes"
        assert catalogue.entry(model).tasks == ("audio.embeddings",)
    assert catalogue.default("video.embeddings").id == VIDEO_MODELS[0]
    for model in VIDEO_MODELS:
        assert catalogue.entry(model).license.commercial_use == "yes"
        assert catalogue.entry(model).tasks == ("video.embeddings",)
    assert catalogue.default("video.localize_events").id == LOCALIZE_MODEL
    assert catalogue.entry(LOCALIZE_MODEL).license.commercial_use == "yes"
    for model in CLASSIFY_MODELS:
        assert catalogue.entry(model).license.commercial_use == "yes"
        assert catalogue.entry(model).tasks == ("audio.classify",)
    assert catalogue.default("audio.classify").id == CLASSIFY_MODELS[0]
    assert catalogue.default("text.classify").id == TEXT_CLASSIFY_MODELS[0]
    assert catalogue.default("text.embeddings").id == TEXT_EMBEDDINGS_MODELS[0]
    for model in TEXT_EMBEDDINGS_MODELS:
        assert catalogue.entry(model).license.commercial_use == "yes"
    assert [catalogue.entry(m).license.commercial_use for m in TEXT_CLASSIFY_MODELS] == ["yes", "unknown"]
    assert catalogue.entry(ENHANCE_MODEL).license.commercial_use == "yes"
    assert catalogue.default("audio.enhance").id == FRCRN_MODEL
    assert catalogue.entry(ENHANCE_MODEL).tasks == ("audio.enhance",)
    assert catalogue.entry(FRCRN_MODEL).backends == ("clearvoice",)
    assert catalogue.entry(FRCRN_MODEL).license.expression == "Apache-2.0"
    assert catalogue.default("audio.separate").id == SEPARATE_MODEL
    assert [catalogue.entry(m).license.commercial_use for m in CONVERT_VOICE_MODELS] == ["yes"] * 3
    assert catalogue.default("audio.convert_voice").id == CONVERT_VOICE_MODELS[0]
    assert catalogue.entry(SCENE_QUALITY_MODEL).license.commercial_use == "unknown"
    assert catalogue.entry(SCENE_QUALITY_MODEL).license.gated
    assert catalogue.default("audio.scene_quality").id == SCENE_QUALITY_MODEL
    assert catalogue.entry("nvidia/diar_sortformer_4spk-v1").license.commercial_use == "no"
    assert catalogue.entry("nvidia/canary-qwen-2.5b").license.commercial_use == "yes"
    assert catalogue.entry("Qwen/Qwen3-ASR-1.7B").license.commercial_use == "yes"
    assert catalogue.entry("drivendata/pasketti-word").license.commercial_use == "unknown"
    assert catalogue.entry("facebook/mms-1b-all").license.commercial_use == "no"
    assert catalogue.default("video.face_boxes").id == "metrika-labs/FaceDetector-medium"
    assert catalogue.default("video.face_embeddings").id == "opencv/face_recognition_sface"
    assert catalogue.default("video.track_people").id == PEOPLE_MODEL and catalogue.entry(PEOPLE_MODEL).license.gated
    assert catalogue.default("audio.diarize").id == "nvidia/diar_streaming_sortformer_4spk-v2"
    assert catalogue.default("audio.speech_to_text").id == "openai/whisper-large-v3-turbo"
    assert [e.id for e in catalogue.entries if e.tasks == ("audio.align",)] == list(ALIGN_MODELS)
    assert catalogue.default("audio.speaker_roles").id == ROLE_MODELS[0]
    assert [catalogue.entry(m).license.commercial_use for m in ROLE_MODELS] == ["yes", "no"]
    assert catalogue.default("video.active_speaker").id == ACTIVE_SPEAKER_MODEL
    assert catalogue.entry(ACTIVE_SPEAKER_MODEL).license.expression == "MIT"
    assert catalogue.default("text.syntax").id == SYNTAX_MODELS[0]
    assert catalogue.entry(SYNTAX_MODELS[0]).license.commercial_use == "yes"
    assert catalogue.sources() == SOURCES


@pytest.mark.contract
def test_every_declared_backend_of_an_entry_serves_it() -> None:
    """A catalogue entry names no backend that declares models and omits the entry."""
    for entry in _packaged().entries:
        for task in entry.tasks:
            declared = (
                {b.name: b for b in REGISTRY.backends(task)} if task in {t.name for t in REGISTRY.tasks()} else {}
            )
            for name in entry.backends:
                if name in declared and declared[name].models:
                    assert entry.id in declared[name].models, (entry.id, name)


@pytest.mark.logic
def test_every_model_whose_backend_takes_its_rate_states_one() -> None:
    """`describe` and a pipeline can then say the rate without loading the model."""
    asks = {(b.task, b.name) for t in REGISTRY.tasks() for b in REGISTRY.backends(t.name) if b.audio_rate == MODEL_RATE}
    heard = [e for e in _packaged().entries if {(t, b) for t in e.tasks for b in e.backends} & asks]
    assert heard and [e.id for e in heard if e.input is None or "audio_rate" not in e.input.targets()] == []
