"""Qwen2.5-VL prefill-time visual token compression.

This module keeps the public wrapper contract used by the LLaVA adapters:

    model = sketching(model)

The wrapped model is still the original ``Qwen2_5_VLForConditionalGeneration``
instance.  Only its generation input preparation is changed.  Video features
are encoded once, sketch-selected before the language model prefill, and then
passed to the original Hugging Face generation implementation as compact
``inputs_embeds``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from importlib import import_module
from types import MethodType
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F


_VISUAL_INPUT_KEYS = (
    "pixel_values",
    "pixel_values_videos",
    "image_grid_thw",
    "video_grid_thw",
    "second_per_grid_ts",
)


@dataclass
class Qwen25VLCompactInputs:
    """Inputs required by decoder-only generation after visual compression."""

    input_ids: torch.LongTensor
    inputs_embeds: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.LongTensor
    rope_deltas: torch.LongTensor
    original_input_ids: torch.LongTensor
    original_video_tokens: int
    retained_video_tokens: int
    original_temporal_tokens: int
    compressed_temporal_tokens: int
    event_count: int


@dataclass
class FrameCompressionResult:
    """Frame-level features and event ranges after adjacent-frame merging."""

    features: torch.Tensor
    event_ranges: list[tuple[int, int]]


@dataclass
class VideoTokenSelection:
    """Selected embeddings and their coordinates for one video."""

    placeholder_positions: torch.LongTensor
    all_placeholder_positions: torch.LongTensor
    features: torch.Tensor
    frame_indices: torch.LongTensor
    spatial_indices: torch.LongTensor
    llm_grid_h: int
    llm_grid_w: int
    second_per_grid_t: float
    original_frames: int
    compressed_frames: int
    event_count: int


def _get_anchor_selector():
    version = str(os.environ.get("VERSION", "V6"))
    module = import_module(f".sketching{version}", __package__)
    return module.sketch_anchor_indicesMH


def _detect_event_ranges(
    frame_features: torch.Tensor,
    tau: float,
    ema: float,
    max_window: int,
) -> list[tuple[int, int]]:
    """Port the coarse event-boundary rule from SigLip ``compression``."""

    if frame_features.ndim != 3:
        raise ValueError(
            f"Expected frame features [T, S, D], got {tuple(frame_features.shape)}"
        )
    if not 0 <= ema <= 1:
        raise ValueError(f"EMA must be in [0, 1], got {ema}")
    if max_window <= 1:
        raise ValueError(f"M/max_window must be greater than 1, got {max_window}")

    num_frames = frame_features.shape[0]
    if num_frames <= 1:
        return [(0, num_frames - 1)]

    event_ranges = []
    start_idx = 0
    # Normalize one frame at a time. Keeping a normalized copy of the complete
    # [T, S, D] tensor would add a large peak for 768-frame inputs.
    reference = F.normalize(frame_features[0], p=2, dim=-1)
    running_similarity = torch.ones((), device=frame_features.device)

    for frame_idx in range(1, num_frames):
        current = F.normalize(frame_features[frame_idx], p=2, dim=-1)
        current_similarity = F.cosine_similarity(
            reference, current, dim=-1
        ).mean()
        running_similarity = (
            ema * current_similarity + (1 - ema) * running_similarity
        )
        if (
            float(running_similarity.item()) < tau
            or frame_idx - start_idx + 1 >= max_window
        ):
            event_ranges.append((start_idx, frame_idx - 1))
            start_idx = frame_idx
            reference = current
            running_similarity = torch.ones((), device=frame_features.device)

    event_ranges.append((start_idx, num_frames - 1))
    return event_ranges


def _merge_middle_frames(
    features: torch.Tensor,
    tau: torch.Tensor,
) -> torch.Tensor:
    """Port SigLip ``fine_segment`` adjacent-frame weighted merging."""

    if features.shape[0] < 2:
        return features

    normalized = F.normalize(features, p=2, dim=-1)
    similarities = F.cosine_similarity(
        normalized[:-1], normalized[1:], dim=-1
    ).mean(dim=-1)

    merged = []
    frame_idx = 0
    num_frames = features.shape[0]
    while frame_idx < num_frames - 1:
        current_similarity = similarities[frame_idx]
        if frame_idx + 1 < num_frames - 1:
            next_similarity = similarities[frame_idx + 1]
            should_merge = bool(
                (current_similarity > tau).item()
                and (current_similarity > next_similarity).item()
            )
        else:
            next_similarity = torch.zeros_like(current_similarity)
            should_merge = bool((current_similarity > tau).item())

        if should_merge:
            if float(next_similarity.item()) != 0:
                weight = current_similarity / (
                    current_similarity + next_similarity
                )
            else:
                weight = torch.ones_like(current_similarity)
            merged.append(
                weight.to(features.dtype) * features[frame_idx]
                + (1 - weight.to(features.dtype)) * features[frame_idx + 1]
            )
            frame_idx += 2
        else:
            merged.append(features[frame_idx])
            frame_idx += 1

    # This mirrors the LLaVA loop while also preserving an unpaired final
    # frame, which the original implementation can otherwise drop.
    if frame_idx == num_frames - 1:
        merged.append(features[frame_idx])

    return torch.stack(merged, dim=0)


def _merge_frames_in_events(
    frame_features: torch.Tensor,
    event_ranges: list[tuple[int, int]],
) -> FrameCompressionResult:
    """Keep event endpoints and merge similar adjacent middle frames."""

    output_features = []
    output_ranges = []
    cursor = 0

    for start, end in event_ranges:
        event_length = end - start + 1
        if event_length == 1:
            event_features = frame_features[start : start + 1]
        elif event_length == 2:
            event_features = frame_features[start : end + 1]
        else:
            middle = frame_features[start + 1 : end]
            normalized_start = F.normalize(
                frame_features[start], p=2, dim=-1
            )
            normalized_end = F.normalize(
                frame_features[end], p=2, dim=-1
            )
            endpoint_similarity = F.cosine_similarity(
                normalized_start, normalized_end, dim=-1
            ).mean()
            merged_middle = _merge_middle_frames(
                middle, tau=endpoint_similarity
            )
            event_features = torch.cat(
                (
                    frame_features[start : start + 1],
                    merged_middle,
                    frame_features[end : end + 1],
                ),
                dim=0,
            )

        output_features.append(event_features)
        output_ranges.append(
            (cursor, cursor + event_features.shape[0] - 1)
        )
        cursor += event_features.shape[0]

    return FrameCompressionResult(
        features=torch.cat(output_features, dim=0),
        event_ranges=output_ranges,
    )


@torch.no_grad()
def compress_video_frames(
    frame_features: torch.Tensor,
    tau: Optional[float] = None,
    ema: Optional[float] = None,
    max_window: Optional[int] = None,
    passes: Optional[int] = None,
) -> FrameCompressionResult:
    """Run post-visual frame-level compression one or more times."""

    tau = float(os.environ.get("T", 0.6)) if tau is None else tau
    ema = float(os.environ.get("EMA", 0.9)) if ema is None else ema
    max_window = (
        int(os.environ.get("M", 8)) if max_window is None else max_window
    )
    passes = (
        int(os.environ.get("FRAME_COMPRESS_PASSES", 1))
        if passes is None
        else passes
    )
    if passes <= 0:
        raise ValueError(f"FRAME_COMPRESS_PASSES must be positive, got {passes}")

    result = FrameCompressionResult(
        features=frame_features,
        event_ranges=[(0, frame_features.shape[0] - 1)],
    )
    for _ in range(passes):
        event_ranges = _detect_event_ranges(
            result.features,
            tau=tau,
            ema=ema,
            max_window=max_window,
        )
        result = _merge_frames_in_events(
            result.features,
            event_ranges=event_ranges,
        )
    return result


def _align_anchor_count(
    anchor_idx: torch.LongTensor,
    features: torch.Tensor,
    target_n: int,
) -> torch.LongTensor:
    """Return sorted, unique anchors with exactly ``target_n`` entries.

    Existing sketch implementations normally return at least ``target_n``
    unique indices.  The norm-based refill is a defensive path which avoids
    duplicating a sequence position if a future selector returns fewer.
    """

    device = features.device
    anchor_idx = torch.unique(anchor_idx.reshape(-1), sorted=False)

    if anchor_idx.numel() > target_n:
        step = anchor_idx.numel() / target_n
        selected = torch.floor(
            torch.arange(target_n, device=device, dtype=torch.float32) * step
        ).long()
        anchor_idx = anchor_idx[selected]
    elif anchor_idx.numel() < target_n:
        selected_mask = torch.zeros(features.shape[1], dtype=torch.bool, device=device)
        selected_mask[anchor_idx] = True
        remaining = torch.where(~selected_mask)[0]
        needed = target_n - anchor_idx.numel()
        if needed:
            remaining_norms = features[0, remaining].float().norm(dim=-1)
            refill = remaining[torch.topk(remaining_norms, k=needed).indices]
            anchor_idx = torch.cat((anchor_idx, refill), dim=0)

    return torch.sort(anchor_idx).values


@torch.no_grad()
def select_video_tokens(
    features: torch.Tensor,
    retain_ratio: float,
    num_heads: int,
) -> torch.LongTensor:
    """Select local indices from one flattened Qwen video feature sequence."""

    if features.ndim != 2:
        raise ValueError(f"Expected video features [N, D], got {tuple(features.shape)}")
    if not 0 < retain_ratio <= 1:
        raise ValueError(f"RETAIN_RATIO must be in (0, 1], got {retain_ratio}")

    num_tokens, hidden_size = features.shape
    target_n = max(1, round(num_tokens * retain_ratio))
    if target_n >= num_tokens:
        return torch.arange(num_tokens, device=features.device)
    if hidden_size % num_heads != 0:
        raise ValueError(
            f"Qwen hidden size {hidden_size} must be divisible by "
            f"num_attention_heads={num_heads}"
        )

    beta = int(os.environ.get("SKETCH_TOPK", 2))
    if beta <= 0:
        raise ValueError(f"SKETCH_TOPK must be positive, got {beta}")
    clusters = max(1, math.ceil(target_n / beta))
    anchors = _get_anchor_selector()(
        features=features.unsqueeze(0),
        m=clusters,
        num_heads=num_heads,
    )
    return _align_anchor_count(anchors[0], features.unsqueeze(0), target_n)


@torch.no_grad()
def select_event_video_tokens(
    frame_features: torch.Tensor,
    event_ranges: list[tuple[int, int]],
    retain_ratio: float,
    num_heads: int,
) -> tuple[torch.Tensor, torch.LongTensor, torch.LongTensor]:
    """Sketch each event independently using the LLaVA per-event budget."""

    _, spatial_tokens, hidden_size = frame_features.shape
    selected_features = []
    selected_frame_indices = []
    selected_spatial_indices = []

    for start, end in event_ranges:
        event = frame_features[start : end + 1]
        flattened = event.reshape(-1, hidden_size)
        anchors = select_video_tokens(
            flattened,
            retain_ratio=retain_ratio,
            num_heads=num_heads,
        )
        selected_features.append(flattened[anchors])
        selected_frame_indices.append(anchors // spatial_tokens + start)
        selected_spatial_indices.append(anchors % spatial_tokens)

    return (
        torch.cat(selected_features, dim=0),
        torch.cat(selected_frame_indices, dim=0),
        torch.cat(selected_spatial_indices, dim=0),
    )


def _scatter_visual_features(
    inputs_embeds: torch.Tensor,
    input_ids: torch.LongTensor,
    token_id: int,
    visual_features: torch.Tensor,
    modality: str,
) -> None:
    mask = input_ids == token_id
    token_count = int(mask.sum().item())
    feature_count = visual_features.shape[0]
    if token_count != feature_count:
        raise ValueError(
            f"{modality} features and placeholder tokens do not match: "
            f"tokens={token_count}, features={feature_count}"
        )
    inputs_embeds[mask] = visual_features.to(
        device=inputs_embeds.device,
        dtype=inputs_embeds.dtype,
    )


@torch.no_grad()
def build_compact_inputs(
    model,
    model_kwargs: Dict[str, Any],
    retain_ratio: Optional[float] = None,
) -> Optional[Qwen25VLCompactInputs]:
    """Encode and compact a batch containing Qwen video placeholders.

    ``None`` means that the normal Hugging Face generation path should be used
    (for example, a text/image-only request or ``RETAIN_RATIO=1``).
    """

    input_ids = model_kwargs.get("input_ids")
    pixel_values_videos = model_kwargs.get("pixel_values_videos")
    video_grid_thw = model_kwargs.get("video_grid_thw")
    if input_ids is None or pixel_values_videos is None or video_grid_thw is None:
        return None

    if input_ids.ndim != 2:
        raise ValueError(f"Expected input_ids [B, L], got {tuple(input_ids.shape)}")
    if input_ids.shape[0] != 1:
        raise NotImplementedError(
            "Qwen2.5-VL sketching currently supports batch_size=1 only. "
            "Use --batch_size 1 or unset WRAPPER."
        )

    retain_ratio = (
        float(os.environ.get("RETAIN_RATIO", 0.1))
        if retain_ratio is None
        else retain_ratio
    )
    if not 0 < retain_ratio <= 1:
        raise ValueError(f"RETAIN_RATIO must be in (0, 1], got {retain_ratio}")
    if retain_ratio == 1:
        return None
    event_level = os.environ.get("EVENT_LEVEL", "False").lower() == "true"

    attention_mask = model_kwargs.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)

    # Compute the original Qwen MRoPE positions before any placeholder is
    # removed. Selected visual tokens keep their original temporal/spatial IDs.
    full_position_ids, _ = model.get_rope_index(
        input_ids=input_ids,
        image_grid_thw=model_kwargs.get("image_grid_thw"),
        video_grid_thw=video_grid_thw,
        second_per_grid_ts=model_kwargs.get("second_per_grid_ts"),
        attention_mask=attention_mask,
    )

    video_features = model.visual(
        pixel_values_videos.type(model.visual.dtype),
        grid_thw=video_grid_thw,
    )

    merge_size = model.config.vision_config.spatial_merge_size
    per_video_counts = [
        int(t.item())
        * (int(h.item()) // merge_size)
        * (int(w.item()) // merge_size)
        for t, h, w in video_grid_thw
    ]
    if sum(per_video_counts) != video_features.shape[0]:
        raise ValueError(
            "video_grid_thw is inconsistent with Qwen visual output: "
            f"grid tokens={sum(per_video_counts)}, features={video_features.shape[0]}"
        )

    video_positions = torch.where(input_ids[0] == model.config.video_token_id)[0]
    if video_positions.numel() != video_features.shape[0]:
        raise ValueError(
            "Video placeholder positions are inconsistent with visual output: "
            f"positions={video_positions.numel()}, features={video_features.shape[0]}"
        )

    num_heads = model.config.num_attention_heads
    video_selections = []
    feature_offset = 0
    position_offset = 0
    total_original_frames = 0
    total_compressed_frames = 0
    total_event_count = 0
    second_per_grid_ts = model_kwargs.get("second_per_grid_ts")

    for video_idx, (token_count, grid) in enumerate(
        zip(per_video_counts, video_grid_thw)
    ):
        grid_t, grid_h, grid_w = (int(value.item()) for value in grid)
        llm_grid_h = grid_h // merge_size
        llm_grid_w = grid_w // merge_size
        spatial_tokens = llm_grid_h * llm_grid_w
        local_features = video_features[feature_offset : feature_offset + token_count]
        frame_features = local_features.reshape(
            grid_t, spatial_tokens, local_features.shape[-1]
        )

        if event_level:
            compressed = compress_video_frames(frame_features)
            # Match LLaVA's budget correction after frame-level pruning:
            # RETAIN_RATIO is defined against the original visual-token count,
            # so surviving frames receive a proportionally larger ratio.
            adjusted_retain_ratio = min(
                retain_ratio * grid_t / compressed.features.shape[0],
                1.0,
            )
            (
                selected_features,
                selected_frame_indices,
                selected_spatial_indices,
            ) = select_event_video_tokens(
                compressed.features,
                event_ranges=compressed.event_ranges,
                retain_ratio=adjusted_retain_ratio,
                num_heads=num_heads,
            )
            compressed_frames = compressed.features.shape[0]
            event_count = len(compressed.event_ranges)
        else:
            local_anchors = select_video_tokens(
                local_features,
                retain_ratio=retain_ratio,
                num_heads=num_heads,
            )
            selected_features = local_features[local_anchors]
            selected_frame_indices = local_anchors // spatial_tokens
            selected_spatial_indices = local_anchors % spatial_tokens
            compressed_frames = grid_t
            event_count = 1

        local_positions = video_positions[
            position_offset : position_offset + token_count
        ]
        if event_level:
            # Merged frames no longer have a one-to-one source placeholder.
            # Use a compact prefix of the interchangeable video placeholders
            # and rebuild their MRoPE coordinates below.
            placeholder_positions = local_positions[: selected_features.shape[0]]
        else:
            placeholder_positions = local_positions[local_anchors]
        if second_per_grid_ts is None:
            second_per_grid_t = 1.0
        else:
            value = second_per_grid_ts[video_idx]
            second_per_grid_t = (
                float(value.item()) if isinstance(value, torch.Tensor) else float(value)
            )

        video_selections.append(
            VideoTokenSelection(
                placeholder_positions=placeholder_positions,
                all_placeholder_positions=local_positions,
                features=selected_features,
                frame_indices=selected_frame_indices,
                spatial_indices=selected_spatial_indices,
                llm_grid_h=llm_grid_h,
                llm_grid_w=llm_grid_w,
                second_per_grid_t=second_per_grid_t,
                original_frames=grid_t,
                compressed_frames=compressed_frames,
                event_count=event_count,
            )
        )
        feature_offset += token_count
        position_offset += token_count
        total_original_frames += grid_t
        total_compressed_frames += compressed_frames
        total_event_count += event_count

    # All VideoTokenSelection.features tensors are compact copies. Drop views
    # into the full visual output before constructing LLM embeddings so CUDA
    # can reuse that storage.
    del video_features, local_features, frame_features, selected_features
    if event_level:
        del compressed

    selected_absolute_positions = torch.cat(
        [selection.placeholder_positions for selection in video_selections]
    )
    keep_mask = input_ids[0] != model.config.video_token_id
    keep_mask[selected_absolute_positions] = True
    keep_indices = torch.where(keep_mask)[0]

    compact_input_ids = input_ids[:, keep_indices]
    compact_inputs_embeds = model.model.embed_tokens(compact_input_ids)
    compact_attention_mask = attention_mask[:, keep_indices]
    compact_position_ids = full_position_ids[:, :, keep_indices].clone()

    # Build only compact LLM embeddings. In particular, do not materialize a
    # full [original_prompt_length, hidden_size] embedding alongside the
    # 768-frame visual output.
    pixel_values = model_kwargs.get("pixel_values")
    if pixel_values is not None:
        image_features = model.visual(
            pixel_values.type(model.visual.dtype),
            grid_thw=model_kwargs.get("image_grid_thw"),
        )
        _scatter_visual_features(
            compact_inputs_embeds,
            compact_input_ids,
            model.config.image_token_id,
            image_features,
            "Image",
        )

    for selection in video_selections:
        compact_slots = torch.searchsorted(
            keep_indices, selection.placeholder_positions
        )
        compact_inputs_embeds[0, compact_slots] = selection.features.to(
            device=compact_inputs_embeds.device,
            dtype=compact_inputs_embeds.dtype,
        )

    # Rebuild the sparse video MRoPE coordinates. Frame-level merging creates
    # a new temporal order, while selected spatial tokens keep their 2D grid
    # coordinates. Tokens after each video are shifted so following text starts
    # immediately after the compressed visual range.
    if event_level:
        cumulative_position_shift = torch.zeros(
            (), dtype=input_ids.dtype, device=input_ids.device
        )
        tokens_per_second = model.config.vision_config.tokens_per_second
        for selection in video_selections:
            compact_slots = torch.searchsorted(
                keep_indices, selection.placeholder_positions
            )
            original_video_max = (
                full_position_ids[
                    :, 0, selection.all_placeholder_positions
                ].max()
                - cumulative_position_shift
            )
            base_position = (
                full_position_ids[
                    :, 0, selection.all_placeholder_positions[0]
                ].min()
                - cumulative_position_shift
            )

            temporal_positions = torch.floor(
                selection.frame_indices.float()
                * selection.second_per_grid_t
                * tokens_per_second
            ).to(dtype=input_ids.dtype)
            height_positions = (
                selection.spatial_indices // selection.llm_grid_w
            ).to(dtype=input_ids.dtype)
            width_positions = (
                selection.spatial_indices % selection.llm_grid_w
            ).to(dtype=input_ids.dtype)

            compact_position_ids[0, 0, compact_slots] = (
                base_position + temporal_positions
            )
            compact_position_ids[1, 0, compact_slots] = (
                base_position + height_positions
            )
            compact_position_ids[2, 0, compact_slots] = (
                base_position + width_positions
            )

            compressed_video_max = compact_position_ids[
                :, 0, compact_slots
            ].max()
            position_shift = torch.clamp(
                original_video_max - compressed_video_max, min=0
            )
            later_tokens = (
                keep_indices > selection.all_placeholder_positions[-1]
            )
            compact_position_ids[:, :, later_tokens] -= position_shift
            cumulative_position_shift += position_shift

    valid_positions = compact_position_ids[:, 0, compact_attention_mask[0].bool()]
    max_position = valid_positions.max()
    compact_sequence_length = torch.tensor(
        compact_input_ids.shape[1],
        dtype=input_ids.dtype,
        device=input_ids.device,
    )
    rope_deltas = (
        max_position.to(dtype=input_ids.dtype).reshape(1, 1)
        + 1
        - compact_sequence_length
    )

    return Qwen25VLCompactInputs(
        input_ids=compact_input_ids,
        inputs_embeds=compact_inputs_embeds,
        attention_mask=compact_attention_mask,
        position_ids=compact_position_ids,
        rope_deltas=rope_deltas,
        original_input_ids=input_ids,
        original_video_tokens=sum(per_video_counts),
        retained_video_tokens=selected_absolute_positions.numel(),
        original_temporal_tokens=total_original_frames,
        compressed_temporal_tokens=total_compressed_frames,
        event_count=total_event_count,
    )


def _restore_original_prompt_prefix(
    generated,
    original_input_ids: torch.LongTensor,
    compact_prompt_length: int,
):
    """Keep lmms-eval's existing ``out_ids[len(in_ids):]`` contract."""

    sequences = generated.sequences if hasattr(generated, "sequences") else generated
    if sequences.ndim != 2:
        raise ValueError(f"Expected generated sequences [B, L], got {sequences.shape}")

    batch_size = original_input_ids.shape[0]
    if sequences.shape[0] % batch_size != 0:
        raise ValueError("Generated batch cannot be aligned with the original prompt batch")
    repeat = sequences.shape[0] // batch_size
    original_prefix = original_input_ids.repeat_interleave(repeat, dim=0)
    continuation = sequences[:, compact_prompt_length:]
    restored = torch.cat((original_prefix, continuation), dim=1)

    if hasattr(generated, "sequences"):
        generated.sequences = restored
        return generated
    return restored


def _sketching_prepare_inputs_for_generation(
    self,
    input_ids,
    past_key_values=None,
    attention_mask=None,
    inputs_embeds=None,
    cache_position=None,
    position_ids=None,
    use_cache=True,
    pixel_values=None,
    pixel_values_videos=None,
    image_grid_thw=None,
    video_grid_thw=None,
    second_per_grid_ts=None,
    **kwargs,
):
    model_inputs = self._sketching_original_prepare_inputs_for_generation(
        input_ids=input_ids,
        past_key_values=past_key_values,
        attention_mask=attention_mask,
        inputs_embeds=inputs_embeds,
        cache_position=cache_position,
        position_ids=position_ids,
        use_cache=use_cache,
        pixel_values=pixel_values,
        pixel_values_videos=pixel_values_videos,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        second_per_grid_ts=second_per_grid_ts,
        **kwargs,
    )

    prefill_position_ids = getattr(
        self, "_sketching_prefill_position_ids", None
    )
    is_prefill = (
        cache_position is not None
        and cache_position.numel() > 0
        and int(cache_position[0].item()) == 0
    )
    if is_prefill and prefill_position_ids is not None:
        model_inputs["position_ids"] = prefill_position_ids
    return model_inputs


@torch.no_grad()
def _sketching_generate(self, *args, **kwargs):
    if args:
        # lmms-eval calls generate with keyword inputs. Keeping positional calls
        # untouched avoids changing the generic transformers API unexpectedly.
        return self._sketching_original_generate(*args, **kwargs)

    compact = build_compact_inputs(self, kwargs)
    if compact is None:
        return self._sketching_original_generate(**kwargs)

    num_beams = kwargs.get("num_beams", 1)
    num_return_sequences = kwargs.get("num_return_sequences", 1)
    if num_beams != 1 or num_return_sequences != 1:
        raise NotImplementedError(
            "Qwen2.5-VL sketching currently supports num_beams=1 and "
            "num_return_sequences=1 only."
        )

    compact_kwargs = dict(kwargs)
    for key in _VISUAL_INPUT_KEYS:
        compact_kwargs.pop(key, None)
    compact_kwargs.update(
        input_ids=compact.input_ids,
        inputs_embeds=compact.inputs_embeds,
        attention_mask=compact.attention_mask,
    )

    self._sketching_prefill_position_ids = compact.position_ids
    self.rope_deltas = compact.rope_deltas
    try:
        generated = self._sketching_original_generate(**compact_kwargs)
    finally:
        self._sketching_prefill_position_ids = None

    if os.environ.get("SKETCH_LOG_STATS", "1") == "1":
        print(
            "[Qwen2.5-VL Sketching] temporal tokens: "
            f"{compact.original_temporal_tokens} -> "
            f"{compact.compressed_temporal_tokens}; "
            f"events: {compact.event_count}; video tokens: "
            f"{compact.original_video_tokens} -> "
            f"{compact.retained_video_tokens}; "
            f"prompt tokens: {compact.original_input_ids.shape[1]} -> "
            f"{compact.input_ids.shape[1]}"
        )

    return _restore_original_prompt_prefix(
        generated,
        original_input_ids=compact.original_input_ids,
        compact_prompt_length=compact.input_ids.shape[1],
    )


def apply_qwen2_5_vl_sketching(model):
    """Patch one Qwen2.5-VL model instance and return that same instance."""

    if getattr(model, "_sketching_qwen2_5_vl_wrapped", False):
        return model

    model_type = getattr(model.config, "model_type", None)
    if model_type != "qwen2_5_vl":
        raise TypeError(
            "apply_qwen2_5_vl_sketching expected model_type='qwen2_5_vl', "
            f"got {model_type!r}"
        )

    model._sketching_original_generate = model.generate
    model._sketching_original_prepare_inputs_for_generation = (
        model.prepare_inputs_for_generation
    )
    model.prepare_inputs_for_generation = MethodType(
        _sketching_prepare_inputs_for_generation, model
    )
    model.generate = MethodType(_sketching_generate, model)
    model._sketching_prefill_position_ids = None
    model._sketching_qwen2_5_vl_wrapped = True

    print("################################")
    print("#### Qwen2.5-VL Sketching ######")
    print("################################")
    print("Prefill visual-token compression enabled; INNER compression disabled.")
    return model
