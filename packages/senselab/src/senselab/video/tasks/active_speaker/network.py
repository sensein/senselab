"""The active-speaker network of the `pretrain_AVA.model` checkpoint, in plain torch.

The architecture is that of the original `model/Model.py`, `model/Encoder.py` and
`model/Classifier.py`, with the audio-visual head of `loss.py` (`lossAV.FC`). It is for
inference only: weights come from `fill_from_state_dict`, and `score_track` runs the
frontends, the audio-visual backend and the head under `torch.no_grad()`.
"""

import math
from collections.abc import Mapping

import numpy
import torch
from torch import nn

from senselab.video.tasks.active_speaker.features import align_features, average_duration_scores
from senselab.video.tasks.active_speaker.settings import ActiveSpeakerSettings

VISUAL_MEAN = 0.4161
"""The mean the original `forward_visual_frontend` subtracts, after dividing by 255."""
VISUAL_STD = 0.1688
"""The value the original `forward_visual_frontend` divides by, after subtracting `VISUAL_MEAN`."""


class AudioBlock(nn.Module):
    """Two convolutions along the mel axis, then two along time, each with a norm and a ReLU."""

    def __init__(self, in_channels: int, out_channels: int, kernel_1: int, kernel_2: int) -> None:
        """Build the block, doubling `in_channels` to `out_channels` across the two mel convolutions."""
        super().__init__()
        self.relu = nn.ReLU()
        padding_1 = int((kernel_1 - 1) / 2)
        padding_2 = int((kernel_2 - 1) / 2)
        self.m_1 = nn.Conv2d(
            in_channels, out_channels // 2, kernel_size=(kernel_1, 1), padding=(padding_1, 0), bias=False
        )
        self.m_norm_1 = nn.BatchNorm2d(out_channels // 2, momentum=0.01, eps=0.001)
        self.m_2 = nn.Conv2d(
            out_channels // 2, out_channels, kernel_size=(kernel_2, 1), padding=(padding_2, 0), bias=False
        )
        self.m_norm_2 = nn.BatchNorm2d(out_channels, momentum=0.01, eps=0.001)
        self.t_1 = nn.Conv2d(out_channels, out_channels, kernel_size=(1, kernel_1), padding=(0, padding_1), bias=False)
        self.t_norm_1 = nn.BatchNorm2d(out_channels, momentum=0.01, eps=0.001)
        self.t_2 = nn.Conv2d(out_channels, out_channels, kernel_size=(1, kernel_2), padding=(0, padding_2), bias=False)
        self.t_norm_2 = nn.BatchNorm2d(out_channels, momentum=0.01, eps=0.001)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return `x` through the mel convolutions, then the time convolutions."""
        x = self.relu(self.m_norm_1(self.m_1(x)))
        x = self.relu(self.m_norm_2(self.m_2(x)))
        x = self.relu(self.t_norm_1(self.t_1(x)))
        x = self.relu(self.t_norm_2(self.t_2(x)))
        return x


class VisualBlock(nn.Module):
    """Two 3-D convolutions over space, then two over time, each with a norm and a ReLU."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_1: int, kernel_2: int, is_down: bool = False
    ) -> None:
        """Build the block, downsampling space by 2 in the first convolution when `is_down`."""
        super().__init__()
        self.relu = nn.ReLU()
        padding_1 = int((kernel_1 - 1) / 2)
        padding_2 = int((kernel_2 - 1) / 2)
        stride = (1, 2, 2) if is_down else (1, 1, 1)
        self.s_1 = nn.Conv3d(
            in_channels,
            out_channels // 2,
            kernel_size=(1, kernel_1, kernel_1),
            stride=stride,
            padding=(0, padding_1, padding_1),
            bias=False,
        )
        self.s_norm_1 = nn.BatchNorm3d(out_channels // 2, momentum=0.01, eps=0.001)
        self.s_2 = nn.Conv3d(
            out_channels // 2,
            out_channels,
            kernel_size=(1, kernel_2, kernel_2),
            padding=(0, padding_2, padding_2),
            bias=False,
        )
        self.s_norm_2 = nn.BatchNorm3d(out_channels, momentum=0.01, eps=0.001)
        self.t_1 = nn.Conv3d(
            out_channels, out_channels, kernel_size=(kernel_1, 1, 1), padding=(padding_1, 0, 0), bias=False
        )
        self.t_norm_1 = nn.BatchNorm3d(out_channels, momentum=0.01, eps=0.001)
        self.t_2 = nn.Conv3d(
            out_channels, out_channels, kernel_size=(kernel_2, 1, 1), padding=(padding_2, 0, 0), bias=False
        )
        self.t_norm_2 = nn.BatchNorm3d(out_channels, momentum=0.01, eps=0.001)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return `x` through the spatial convolutions, then the time convolutions."""
        x = self.relu(self.s_norm_1(self.s_1(x)))
        x = self.relu(self.s_norm_2(self.s_2(x)))
        x = self.relu(self.t_norm_1(self.t_1(x)))
        x = self.relu(self.t_norm_2(self.t_2(x)))
        return x


class VisualEncoder(nn.Module):
    """Three visual blocks with two spatial pools, then a max pool over space per frame."""

    def __init__(self) -> None:
        """Build the three blocks of widths 32, 64 and 128."""
        super().__init__()
        self.block1 = VisualBlock(1, 32, 5, 3, is_down=True)
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.block2 = VisualBlock(32, 64, 5, 3)
        self.pool2 = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.block3 = VisualBlock(64, 128, 5, 3)
        self.maxpool = nn.AdaptiveMaxPool2d((1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return `x` `(batch, 1, frames, height, width)` as `(batch, frames, 128)`."""
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.block3(x)
        x = x.transpose(1, 2)
        batch, frames, channels, width, height = x.shape
        x = self.maxpool(x.reshape(batch * frames, channels, width, height))
        result: torch.Tensor = x.view(batch, frames, channels)
        return result


class AudioEncoder(nn.Module):
    """Three audio blocks with two time pools, then a mean over the mel axis per frame."""

    def __init__(self) -> None:
        """Build the three blocks of widths 32, 64 and 128."""
        super().__init__()
        self.block1 = AudioBlock(1, 32, 5, 3)
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 1, 3), stride=(1, 1, 2), padding=(0, 0, 1))
        self.block2 = AudioBlock(32, 64, 5, 3)
        self.pool2 = nn.MaxPool3d(kernel_size=(1, 1, 3), stride=(1, 1, 2), padding=(0, 0, 1))
        self.block3 = AudioBlock(64, 128, 5, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return `x` `(batch, 1, mel, frames)` as `(batch, frames, 128)`, one per four MFCC frames."""
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.block3(x)
        x = torch.mean(x, dim=2, keepdim=True)
        result: torch.Tensor = x.squeeze(2).transpose(1, 2)
        return result


class Fusion(nn.Module):
    """Gate the concatenation of two `(batch, frames, channel)` embeddings, per frame."""

    def __init__(self, channel: int) -> None:
        """Build the per-frame gate over `channel` joined channels."""
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.attention = nn.Conv1d(channel, channel, kernel_size=1, padding=0, bias=False)
        self.bn = nn.BatchNorm1d(channel, momentum=0.01, eps=0.001)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """Return `x1` and `x2` joined and gated by a sigmoid over their joined channels."""
        joined = torch.cat((x1, x2), dim=2)
        identity = joined.transpose(1, 2)
        weight = self.sigmoid(self.bn(self.attention(identity)))
        result: torch.Tensor = (identity * weight).transpose(1, 2)
        return result


class Detector(nn.Module):
    """Two one-directional GRUs over time, one each way, fused with `Fusion`."""

    def __init__(self, channel: int) -> None:
        """Build the two GRUs of hidden width `channel // 4` and the fusion of their outputs."""
        super().__init__()
        self.gru_forward = nn.GRU(
            input_size=channel, hidden_size=channel // 4, num_layers=1, bidirectional=False, bias=True, batch_first=True
        )
        self.gru_backward = nn.GRU(
            input_size=channel, hidden_size=channel // 4, num_layers=1, bidirectional=False, bias=True, batch_first=True
        )
        self.drop = nn.Dropout(0.5)
        self.attention = Fusion(channel // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the forward and backward GRU outputs of `x` fused, one row per frame."""
        x1, _ = self.gru_forward(self.drop(x))
        x2, _ = self.gru_backward(self.drop(torch.flip(x, dims=[1])))
        result: torch.Tensor = self.attention(x1, torch.flip(x2, dims=[1]))
        return result


class ActiveSpeakerNetwork(nn.Module):
    """The audio and visual encoders, the fusion and detector, and the two heads.

    `head` is the audio-visual head of the original `lossAV.FC`, and `visual_head` is
    `lossV.FC`; both are held so a checkpoint loads completely, but scoring uses `head`
    only. The initial weights are those of a fresh torch module: load a checkpoint with
    `fill_from_state_dict` before scoring.
    """

    def __init__(self) -> None:
        """Build the encoders, the fusion and detector, and the two heads."""
        super().__init__()
        self.visual_encoder = VisualEncoder()
        self.audio_encoder = AudioEncoder()
        self.fusion = Fusion(256)
        self.detector = Detector(256)
        self.head = nn.Linear(128, 2)
        self.visual_head = nn.Linear(128, 2)

    def forward_visual_frontend(self, x: torch.Tensor) -> torch.Tensor:
        """Return the visual embedding of `x` `(batch, frames, height, width)`, pixel values 0 to 255."""
        batch, frames, width, height = x.shape
        x = x.view(batch, 1, frames, width, height)
        x = (x / 255 - VISUAL_MEAN) / VISUAL_STD
        result: torch.Tensor = self.visual_encoder(x)
        return result

    def forward_audio_frontend(self, x: torch.Tensor) -> torch.Tensor:
        """Return the audio embedding of `x` `(batch, MFCC frames, 13)`, one row per four MFCC frames."""
        result: torch.Tensor = self.audio_encoder(x.unsqueeze(1).transpose(2, 3))
        return result

    def forward_audio_visual_backend(self, audio: torch.Tensor, visual: torch.Tensor) -> torch.Tensor:
        """Return the fused and detected embeddings of `audio` and `visual`, reshaped to `(-1, 128)`."""
        return torch.reshape(self.detector(self.fusion(audio, visual)), (-1, 128))

    def forward_visual_backend(self, visual: torch.Tensor) -> torch.Tensor:
        """Return the visual embedding reshaped to `(-1, 128)`, as the original visual backend does."""
        return torch.reshape(visual, (-1, 128))

    def forward(self, audio_feature: torch.Tensor, visual_feature: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the audio-visual backend output and the visual backend output."""
        visual = self.forward_visual_frontend(visual_feature)
        audio = self.forward_audio_frontend(audio_feature)
        return self.forward_audio_visual_backend(audio, visual), self.forward_visual_backend(visual)


def _checkpoint_name(name: str) -> str:
    """Return the name of `name` of `ActiveSpeakerNetwork` in the `pretrain_AVA.model` file."""
    prefixes = {
        "visual_encoder.": "model.visualEncoder.",
        "audio_encoder.": "model.audioEncoder.",
        "fusion.": "model.fusion.",
        "detector.": "model.detector.",
        "head.": "lossAV.FC.",
        "visual_head.": "lossV.FC.",
    }
    for ours, theirs in prefixes.items():
        if name.startswith(ours):
            return theirs + name[len(ours) :]
    raise ValueError(f"no checkpoint name for {name!r}")


def fill_from_state_dict(model: ActiveSpeakerNetwork, state_dict: Mapping[str, torch.Tensor]) -> ActiveSpeakerNetwork:
    """Fill `model` from the checkpoint state dict `state_dict`, and return `model`.

    Checkpoint names are mapped to the names of `ActiveSpeakerNetwork`, a leading
    `module.` is dropped as the original loader drops it, and every tensor of the model
    is filled exactly once. A tensor that is missing, or a tensor of the state dict that
    maps to no part of the model, is refused, naming it; a tensor of the wrong shape is
    refused by `load_state_dict`, naming it.
    """
    expected = {_checkpoint_name(name): name for name in model.state_dict()}
    if len(expected) != len(model.state_dict()):
        raise ValueError("two parts of the network have the same checkpoint name")
    mapped: dict[str, torch.Tensor] = {}
    extra: list[str] = []
    for name, tensor in state_dict.items():
        target = expected.get(name.removeprefix("module."))
        if target is None:
            extra.append(name)
        elif target in mapped:
            raise ValueError(f"{name!r} fills {target!r} a second time")
        else:
            mapped[target] = tensor
    missing = [name for name, target in expected.items() if target not in mapped]
    if extra or missing:
        parts = []
        if missing:
            parts.append(f"missing tensors: {', '.join(sorted(missing))}")
        if extra:
            parts.append(f"extra tensors: {', '.join(sorted(extra))}")
        raise ValueError("; ".join(parts))
    model.load_state_dict(mapped, strict=True)
    return model


def score_track(
    model: ActiveSpeakerNetwork,
    audio_features: numpy.ndarray,
    video_features: numpy.ndarray,
    *,
    settings: ActiveSpeakerSettings,
) -> numpy.ndarray:
    """Return one score per video frame of one track, as the original `evaluate_network` does.

    The features are cut with `align_features`, then scored in chunks of each duration
    of `settings.durations_s` seconds: `duration * audio_frames_per_second` audio
    features and `duration * video_fps` video frames, with a shorter last chunk. Each
    chunk runs the audio and visual frontends, the audio-visual backend, and `head`.
    The score of a frame is the class 1 output of `head` for it, a logit, not a
    probability: the original calls a face speaking when the score is 0 or more. The
    result is the unrounded mean of the scores of the durations. It holds one score per
    video frame kept by `align_features`: none when the audio has fewer than
    `audio_frames_per_video_frame` features, and fewer than the input video frames when
    the sound is shorter than the picture, one for each whole video frame the sound
    covers. A chunk whose audio features are not `audio_frames_per_video_frame` for each
    of its video frames is refused with a `ValueError`, before the model runs.
    """
    audio, video = align_features(audio_features, video_features, settings=settings)
    model.eval()
    device = next(model.parameters()).device
    per_duration: list[numpy.ndarray] = []
    with torch.no_grad():
        for duration in settings.durations_s:
            batch_size = int(math.ceil(len(video) / (duration * settings.video_fps)))
            scores: list[float] = []
            for index in range(batch_size):
                audio_chunk = audio[
                    index * duration * settings.audio_frames_per_second : (index + 1)
                    * duration
                    * settings.audio_frames_per_second
                ]
                video_chunk = video[index * duration * settings.video_fps : (index + 1) * duration * settings.video_fps]
                if len(audio_chunk) != len(video_chunk) * settings.audio_frames_per_video_frame:
                    raise ValueError(
                        f"chunk {index} of duration {duration} s has {len(audio_chunk)} audio features "
                        f"for {len(video_chunk)} video frames; expected "
                        f"{settings.audio_frames_per_video_frame} audio features per video frame"
                    )
                input_audio = torch.FloatTensor(audio_chunk).unsqueeze(0).to(device)
                input_video = torch.FloatTensor(video_chunk).unsqueeze(0).to(device)
                output = model.forward_audio_visual_backend(
                    model.forward_audio_frontend(input_audio),
                    model.forward_visual_frontend(input_video),
                )
                scores.extend(model.head(output)[:, 1].detach().cpu().numpy().tolist())
            per_duration.append(numpy.array(scores, dtype=numpy.float64))
    return average_duration_scores(per_duration, settings=settings)
