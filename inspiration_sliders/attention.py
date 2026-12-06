"""Paper K/V interpolation for Klein joint and single-stream attention.

The projection and attention paths are extracted from the research processors;
selection, rank matching, and weighted repetition retain their original arithmetic.
"""

from contextlib import contextmanager

import torch
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.attention_dispatch import dispatch_attention_fn


def _attention(query, key, value, attention_mask, backend, parallel_config):
    """Avoid full attention matrices on pre-Ampere GPUs such as the T4."""
    if query.is_cuda and torch.cuda.get_device_capability(query.device)[0] < 8:
        query, key, value = (tensor.to(torch.float16) for tensor in (query, key, value))
        if attention_mask is not None and attention_mask.is_floating_point():
            attention_mask = attention_mask.to(torch.float16)
        backend = '_native_efficient'
    return dispatch_attention_fn(
        query, key, value, attn_mask=attention_mask, backend=backend, parallel_config=parallel_config,
    )


class AttentionManager:
    """Keep reference features and original-source scores for one denoising step."""

    def __init__(
        self, src_token_indices, insp_token_indices, magnitude, noisy_latent_seq_len,
        threshold=0.5, repetition_ratio=3.0,
    ):
        self.src_token_indices = src_token_indices
        self.insp_token_indices = insp_token_indices
        self.magnitude = magnitude
        self.threshold = threshold
        self.repetition_ratio = repetition_ratio
        self.noisy_latent_seq_len = noisy_latent_seq_len
        self.current_text_seq_len = 0
        self.mode = 'normal'
        self.reference = {}
        self.source_scores = {}

    def clear_cache(self):
        """Discard per-step features before processing the next timestep."""
        self.reference.clear()
        self.source_scores.clear()

    def should_apply(self, is_joint, layer_idx):
        """Apply the paper method in every joint and single block."""
        return self.mode != 'normal'


def _upsample_repeat(features, n_target, scores, max_ratio):
    """Expand features from n_b to n_target by score-weighted duplication.

    Each of the n_b features starts with 1 copy. The remaining (n_target - n_b)
    copies are allocated proportionally to each feature's correlation score,
    using a min/max weight ratio of ``max_ratio`` before integer allocation.

    Args:
        features: [B, n_b, heads, dim] — cached K, V, or Q features (descending score order).
        n_target: int — desired output length (n_a).
        scores:   [B, n_b] — correlation scores in descending order.
        max_ratio: float — ratio between largest and smallest allocation weights (≥ 1.0).

    Returns:
        [B, n_target, heads, dim] — expanded features.
    """
    n_b = features.shape[1]
    n_extra = n_target - n_b
    if n_extra <= 0:
        return features[:, :n_target]

    # Map scores to weights in [1, max_ratio] so the lowest-scored feature
    # gets weight 1 and the highest gets weight max_ratio.
    # Allocate in float64: low-precision quotas can lose more than one copy per
    # donor, which the largest-remainder correction cannot recover.
    s = scores[0].to(dtype=torch.float64)  # [n_b] (batch dim is always 1)
    s_min, s_max = s.min(), s.max()
    if (s_max - s_min) < 1e-8:
        weights = torch.ones_like(s)
    else:
        weights = 1.0 + (max_ratio - 1.0) * (s - s_min) / (s_max - s_min)

    # Allocate extra copies proportionally, with integer rounding
    raw_alloc = weights / weights.sum() * n_extra
    alloc = raw_alloc.floor().long()
    remainder = n_extra - alloc.sum().item()
    if remainder > 0:
        fracs = raw_alloc - alloc.to(dtype=raw_alloc.dtype)
        top_frac_idx = fracs.argsort(descending=True)[:remainder]
        alloc[top_frac_idx] += 1

    repeat_counts = (alloc + 1)  # +1 for the original copy
    allocated = int(repeat_counts.sum().item())
    if allocated != n_target:
        raise RuntimeError(f'Repeat allocation produced {allocated} tokens; expected {n_target} from {n_b} donors.')
    return features.repeat_interleave(repeat_counts, dim=1)


def _context_scores(subject_query, key, offset):
    """Normalize the subject's query-to-context relevance scores."""
    scores = torch.matmul(subject_query.transpose(1, 2), key[:, offset:].transpose(1, 2).transpose(-1, -2))
    scores = (scores / key.shape[-1] ** 0.5).mean(dim=2).mean(dim=1)
    minimum = scores.min(dim=-1, keepdim=True).values
    maximum = scores.max(dim=-1, keepdim=True).values
    return (scores - minimum) / (maximum - minimum + 1e-8)


def _apply_manipulation(query, key, value, encoder_query, encoder_key, encoder_value,
                        image_rotary_emb, manager, layer_idx, tsl, is_joint):
    """Select and interpolate context K/V after normalization, before RoPE."""
    cache_key = (is_joint, layer_idx)
    offset = tsl + manager.noisy_latent_seq_len
    text_query = encoder_query if is_joint else query[:, :tsl]
    if manager.mode in ('cache_insp', 'score_src'):
        indices = manager.insp_token_indices if manager.mode == 'cache_insp' else manager.src_token_indices
        score = _context_scores(text_query[:, indices], key, offset)
        if manager.mode == 'score_src':
            manager.source_scores[cache_key] = score.detach()
        else:
            selected = score > manager.threshold
            count = int(selected.sum().item())
            ranked = score.masked_fill(~selected, -1).argsort(descending=True)[:, :count]
            index = (ranked + offset)[..., None, None].expand(-1, -1, key.shape[2], key.shape[3])
            manager.reference[cache_key] = (
                key.gather(1, index).detach(), value.gather(1, index).detach(), score.gather(1, ranked).detach(),
            )
    elif manager.mode == 'manipulate':
        score = manager.source_scores.get(cache_key)
        if score is None:
            score = _context_scores(text_query[:, manager.src_token_indices], key, offset)
        selected = score > manager.threshold
        ref_k, ref_v, ref_scores = manager.reference[cache_key]
        n_source, n_reference = int(selected.sum().item()), ref_k.shape[1]
        if n_source and n_reference and manager.magnitude > 0:
            if n_reference < n_source and manager.repetition_ratio != -1:
                ref_k = _upsample_repeat(ref_k, n_source, ref_scores, manager.repetition_ratio)
                ref_v = _upsample_repeat(ref_v, n_source, ref_scores, manager.repetition_ratio)
            count = min(n_source, ref_k.shape[1])
            ranked = score.masked_fill(~selected, -1).argsort(descending=True)[:, :count] + offset
            index = ranked[..., None, None].expand(-1, -1, key.shape[2], key.shape[3])
            for tensor, reference in ((key, ref_k), (value, ref_v)):
                replacement = reference[:, :count]
                if manager.magnitude < 1:
                    replacement = torch.lerp(tensor.gather(1, index), replacement, manager.magnitude)
                tensor.scatter_(1, index, replacement)
    if encoder_query is not None:
        query = torch.cat([encoder_query, query], dim=1)
        key = torch.cat([encoder_key, key], dim=1)
        value = torch.cat([encoder_value, value], dim=1)
    if image_rotary_emb is not None:
        query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
        key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
    return query, key, value


class JointAttentionProcessor:
    _attention_backend = None
    _parallel_config = None

    def __init__(self, manager: AttentionManager, layer_idx: int):
        self.manager = manager
        self.layer_idx = layer_idx

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
        if attn.fused_projections:
            query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
            if encoder_hidden_states is not None and hasattr(attn, "to_added_qkv"):
                encoder_query, encoder_key, encoder_value = attn.to_added_qkv(encoder_hidden_states).chunk(3, dim=-1)
            else:
                encoder_query = encoder_key = encoder_value = None
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)
            encoder_query = encoder_key = encoder_value = None
            if encoder_hidden_states is not None and attn.added_kv_proj_dim is not None:
                encoder_query = attn.add_q_proj(encoder_hidden_states)
                encoder_key = attn.add_k_proj(encoder_hidden_states)
                encoder_value = attn.add_v_proj(encoder_hidden_states)

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if encoder_query is not None:
            encoder_query = encoder_query.unflatten(-1, (attn.heads, -1))
            encoder_key = encoder_key.unflatten(-1, (attn.heads, -1))
            encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))
            encoder_query = attn.norm_added_q(encoder_query)
            encoder_key = attn.norm_added_k(encoder_key)

        if self.manager.should_apply(is_joint=True, layer_idx=self.layer_idx):
            query, key, value = _apply_manipulation(
                query, key, value, encoder_query, encoder_key, encoder_value,
                image_rotary_emb, self.manager, self.layer_idx, tsl=0, is_joint=True
            )
        else:
            if encoder_query is not None:
                query = torch.cat([encoder_query, query], dim=1)
                key = torch.cat([encoder_key, key], dim=1)
                value = torch.cat([encoder_value, value], dim=1)
            if image_rotary_emb is not None:
                query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
                key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        hidden_states = _attention(
            query, key, value, attention_mask, self._attention_backend, self._parallel_config,
        )
        hidden_states = hidden_states.flatten(2, 3).to(query.dtype)

        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = hidden_states.split_with_sizes(
                [encoder_hidden_states.shape[1], hidden_states.shape[1] - encoder_hidden_states.shape[1]], dim=1,
            )
            hidden_states = attn.to_out[0](hidden_states.contiguous())
            hidden_states = attn.to_out[1](hidden_states)
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states.contiguous())
            return hidden_states, encoder_hidden_states
        else:
            return hidden_states


class SingleAttentionProcessor:
    _attention_backend = None
    _parallel_config = None

    def __init__(self, manager: AttentionManager, layer_idx: int):
        self.manager = manager
        self.layer_idx = layer_idx

    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None, **kwargs):
        hidden_states_proj = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp_hidden_states = torch.split(
            hidden_states_proj, [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor], dim=-1,
        )
        query, key, value = qkv.chunk(3, dim=-1)

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if self.manager.should_apply(is_joint=False, layer_idx=self.layer_idx):
            tsl = self.manager.current_text_seq_len
            query, key, value = _apply_manipulation(
                query, key, value, None, None, None,
                image_rotary_emb, self.manager, self.layer_idx, tsl=tsl, is_joint=False
            )
        else:
            if image_rotary_emb is not None:
                query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
                key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        attn_output = _attention(
            query, key, value, attention_mask, self._attention_backend, self._parallel_config,
        )
        attn_output = attn_output.flatten(2, 3).to(query.dtype)

        mlp_hidden_states = attn.mlp_act_fn(mlp_hidden_states)
        hidden_states = torch.cat([attn_output, mlp_hidden_states], dim=-1)
        hidden_states = attn.to_out(hidden_states)
        return hidden_states


@contextmanager
def installed_processors(pipe, manager):
    """Install paper processors temporarily, restoring originals even on failure."""
    originals = []
    try:
        for blocks, processor_type in (
            (pipe.transformer.transformer_blocks, JointAttentionProcessor),
            (pipe.transformer.single_transformer_blocks, SingleAttentionProcessor),
        ):
            for index, block in enumerate(blocks):
                originals.append((block.attn, block.attn.processor))
                block.attn.set_processor(processor_type(manager, index))
        yield
    finally:
        for attention, processor in originals:
            attention.set_processor(processor)
        manager.clear_cache()
