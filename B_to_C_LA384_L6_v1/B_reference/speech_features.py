"""Frozen CPU WavLM / wav2vec 2.0 features. Default: forward each WAV, then pad FEATURES.

extract(paths, layer=12) -> (float32 [B,L,768], bool [B,L]).
Layers are one-based Transformer block numbers, restricted to 1, 6, 12.
No waveform padding is used by this interface. Inputs must be 16 kHz mono.
"""
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoFeatureExtractor, WavLMModel, Wav2Vec2Model


def pad_features(tensors):
    """Shared padding for live extraction and cache reads; True means valid frame."""
    tensors = list(tensors)
    if not tensors:
        raise ValueError("At least one feature tensor is required")
    dimension = tensors[0].shape[-1]
    if any(t.ndim != 2 or t.shape[0] < 1 or t.shape[1] != dimension for t in tensors):
        raise ValueError("Expected nonempty [valid_frames, D] tensors with matching D")
    with torch.inference_mode(False):
        features = pad_sequence([t.detach().clone() for t in tensors],
                                batch_first=True, padding_value=0.0)
        lengths = torch.tensor([t.shape[0] for t in tensors], device=features.device)
        frame_mask = torch.arange(features.shape[1], device=features.device)[None, :] < lengths[:, None]
    return features, frame_mask


class SpeechFeatures:
    LAYERS = (1, 6, 12)

    CHECKPOINTS = {
        "wavlm": ("microsoft/wavlm-base", WavLMModel),
        "wav2vec2": ("facebook/wav2vec2-base", Wav2Vec2Model),
    }

    def __init__(self, model="wavlm"):
        if model not in self.CHECKPOINTS:
            raise ValueError("model must be 'wavlm' or 'wav2vec2'")
        self.model_name = model
        self.checkpoint, model_class = self.CHECKPOINTS[model]
        self.processor = AutoFeatureExtractor.from_pretrained(self.checkpoint, local_files_only=True)
        self.model, self.loading_info = model_class.from_pretrained(
            self.checkpoint, local_files_only=True, output_loading_info=True)
        # Missing encoder weights must never silently become randomly initialized features.
        if any(self.loading_info.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Incomplete pretrained encoder: {self.loading_info}")
        unexpected = self.loading_info.get("unexpected_keys", ())
        head_prefixes = ("quantizer.", "project_hid.", "project_q.")
        if any(not key.startswith(head_prefixes) for key in unexpected):
            raise RuntimeError(f"Unexpected non-pretraining-head weights: {unexpected}")
        self.model.cpu()
        self.model.requires_grad_(False)
        self.model.eval()
        if self.model.config.num_hidden_layers != 12 or self.model.config.hidden_size != 768:
            raise ValueError("Expected a 12-layer, 768-dimensional base encoder")

    def frame_length(self, samples):
        length = int(samples)
        for kernel, stride in zip(self.model.config.conv_kernel, self.model.config.conv_stride):
            length = (length - kernel) // stride + 1
        return length

    def read(self, path):
        waveform, rate = sf.read(Path(path), dtype="float32")
        if rate != 16000 or waveform.ndim != 1:
            raise ValueError(f"{path}: expected 16 kHz mono WAV")
        if self.frame_length(waveform.size) < 1 or not np.isfinite(waveform).all():
            raise ValueError(f"{path}: too short (minimum 400 samples) or nonfinite")
        return waveform

    @torch.inference_mode()
    def forward_one(self, path):
        waveform = self.read(path)
        inputs = self.processor(waveform, sampling_rate=16000, return_tensors="pt")
        return self.model(input_values=inputs.input_values, output_hidden_states=True,
                          return_dict=True)

    @classmethod
    def check_layers(cls, layers):
        layers = tuple(layers)
        if not layers or any(type(layer) is not int or layer not in cls.LAYERS for layer in layers):
            raise ValueError("Choose Transformer layers 1, 6, or 12")
        return layers

    @torch.inference_mode()
    def extract_layers(self, paths, layers=(1, 6, 12)):
        layers = self.check_layers(layers)
        paths = list(paths)
        if not paths:
            raise ValueError("At least one WAV is required")
        rows = {layer: [] for layer in layers}
        for path in paths:
            output = self.forward_one(path)
            if len(output.hidden_states) != 13:
                raise RuntimeError("Expected input state + 12 Transformer output states")
            for layer in layers:
                rows[layer].append(output.hidden_states[layer][0])
        return {layer: pad_features(tensors) for layer, tensors in rows.items()}

    def extract(self, paths, layer=12):
        """Return features and True-for-valid mask, using per-WAV forward then padding."""
        return self.extract_layers(paths, (layer,))[layer]
