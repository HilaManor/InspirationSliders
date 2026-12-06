"""Klein-only denoising loop for the paper's reference-inspired editing method."""

import gc
from pathlib import Path
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import Flux2KleinPipeline
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps
from diffusers.utils.torch_utils import randn_tensor

from . import MODEL_ID
from .attention import AttentionManager, installed_processors


def _execution_device(pipe):
    """Disk weights live on meta; computation still belongs on the selected GPU."""
    return getattr(pipe, '_disk_execution_device', None) or pipe._execution_device


def load_pipeline(device='cuda', offload=False):
    """Load one Klein model, using standard Hugging Face authentication."""
    target = torch.device(device)
    if offload and target.type != 'cuda':
        raise ValueError('Offloading requires a CUDA execution device.')
    if offload == 'disk':
        from accelerate import disk_offload
        from diffusers import Flux2Transformer2DModel
        from transformers import Qwen3ForCausalLM

        folder = Path(tempfile.mkdtemp(prefix='inspiration-sliders-offload-'))
        print(f'Disk offloading weights to {folder}', flush=True)
        components = {}
        for name, model_class in [('text_encoder', Qwen3ForCausalLM), ('transformer', Flux2Transformer2DModel)]:
            model = model_class.from_pretrained(
                MODEL_ID, subfolder=name, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            )
            disk_offload(model, offload_dir=folder / name, execution_device=target)
            components[name] = model
            del model
            gc.collect()
        pipe = Flux2KleinPipeline.from_pretrained(
            MODEL_ID, **components, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        )
        pipe.vae.to(target)
        pipe._disk_execution_device = target
    else:
        pipe = Flux2KleinPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
        if offload:
            pipe.enable_model_cpu_offload(gpu_id=target.index or 0, device='cuda')
        else:
            pipe.to(device)
    return pipe


def preprocess_image(pipe, image):
    """Apply native Klein context preprocessing and return tensor and dimensions."""
    processor = pipe.image_processor
    processor.check_image_input(image)
    if image.width * image.height > 1024 * 1024:
        image = processor._resize_to_target_area(image, 1024 * 1024)
    multiple = pipe.vae_scale_factor * 2
    width = image.width // multiple * multiple
    height = image.height // multiple * multiple
    if not width or not height:
        raise ValueError(f'Input dimensions must be at least {multiple} pixels on each side.')
    return processor.preprocess(image, height=height, width=width, resize_mode='crop'), width, height


def mix_prompt_embeddings(source, reference, src_token_indices, insp_token_indices, magnitude):
    """Align prefix, subject span, and suffix before full prompt interpolation.

    The subject span covers the matched phrase, including repeated occurrences.
    A contiguous phrase follows the research implementation exactly.
    """
    src_indices = src_token_indices
    insp_indices = insp_token_indices
    src_boundaries = (0, min(src_indices), max(src_indices) + 1, source.shape[1])
    insp_boundaries = (0, min(insp_indices), max(insp_indices) + 1, reference.shape[1])
    aligned = source.clone()
    for segment in range(3):
        start, end = src_boundaries[segment:segment + 2]
        ref_start, ref_end = insp_boundaries[segment:segment + 2]
        if start == end:
            continue
        if ref_start == ref_end:
            raise ValueError('Cannot align an empty reference prompt segment to the source prompt.')
        values = reference[:, ref_start:ref_end]
        if end - start != ref_end - ref_start:
            values = F.interpolate(
                values.transpose(1, 2).float(), size=end - start, mode='linear', align_corners=False,
            ).transpose(1, 2).to(source.dtype)
        aligned[:, start:end] = values
    return torch.lerp(source, aligned, magnitude)


def generate(
    pipe, src_im, insp_im, src_prompt, insp_prompt, src_token_indices, insp_token_indices,
    steps, start_t_idx, magnitude, seed, threshold=0.5, repetition_ratio=3.0, force_three_passes=False,
):
    """Generate one edit with fresh attention state and reproducible initial noise."""
    for update in generate_stream(
        pipe, src_im, insp_im, src_prompt, insp_prompt, src_token_indices, insp_token_indices,
        steps, start_t_idx, magnitude, seed, threshold, repetition_ratio, force_three_passes,
    ):
        if not isinstance(update, tuple):
            image = update
    return image


@torch.inference_mode()
def generate_stream(
    pipe, src_im, insp_im, src_prompt, insp_prompt, src_token_indices, insp_token_indices,
    steps, start_t_idx, magnitude, seed, threshold=0.5, repetition_ratio=3.0, force_three_passes=False,
):
    """Yield completed/total denoising steps, followed by the decoded PIL image."""
    device = _execution_device(pipe)
    pipe._guidance_scale = 1.0
    pipe._current_timestep = None
    pipe._interrupt = False
    pipe._attention_kwargs = None
    try:
        src_tensor, width, height = preprocess_image(pipe, src_im)
        insp_tensor, _, _ = preprocess_image(pipe, insp_im)
        encoded = []
        for prompt in (src_prompt, insp_prompt):
            encoded.append(pipe.encode_prompt(
                prompt=prompt, device=device, num_images_per_prompt=1,
                max_sequence_length=512, text_encoder_out_layers=(9, 18, 27),
            ))
        (src_embeds, src_text_ids), (insp_embeds, insp_text_ids) = encoded
        dtype = src_embeds.dtype
        generator = torch.Generator(device=device).manual_seed(seed)
        # Match the research runner's unpacked noise layout, without workspace caches.
        channels = pipe.transformer.config.in_channels // 4
        latent_h = 2 * (height // (pipe.vae_scale_factor * 2))
        latent_w = 2 * (width // (pipe.vae_scale_factor * 2))
        noise = randn_tensor(
            (1, channels * 4, latent_h // 2, latent_w // 2),
            generator=torch.Generator(device=device).manual_seed(seed), device=device, dtype=dtype,
        )
        src_image_latents, src_image_ids = pipe.prepare_image_latents(
            images=[src_tensor], batch_size=1, generator=generator, device=device, dtype=pipe.vae.dtype,
        )
        insp_image_latents, insp_image_ids = pipe.prepare_image_latents(
            images=[insp_tensor], batch_size=1, generator=generator, device=device, dtype=pipe.vae.dtype,
        )
        latents, latent_ids = pipe.prepare_latents(
            1, channels, height, width, dtype, device, generator, noise,
        )
        sigmas = np.linspace(1.0, 1 / steps, steps)
        if getattr(pipe.scheduler.config, 'use_flow_sigmas', False):
            sigmas = None
        mu = compute_empirical_mu(image_seq_len=latents.shape[1], num_steps=steps)
        timesteps, _ = retrieve_timesteps(pipe.scheduler, steps, device, sigmas=sigmas, mu=mu)
        pipe.scheduler.set_begin_index(0)
        pipe._num_timesteps = len(timesteps)
        manager = AttentionManager(
            src_token_indices, insp_token_indices, magnitude, latents.shape[1], threshold, repetition_ratio,
        )
        output_embeds = src_embeds
        if src_prompt != insp_prompt:
            output_embeds = mix_prompt_embeddings(
                src_embeds, insp_embeds, src_token_indices, insp_token_indices, magnitude,
            )

        def forward(mode, embeddings, text_ids, context_latents, context_ids, timestep):
            manager.mode = mode
            manager.current_text_seq_len = embeddings.shape[1]
            with pipe.transformer.cache_context('cond'):
                prediction = pipe.transformer(
                    hidden_states=torch.cat([latents, context_latents], dim=1).to(pipe.transformer.dtype),
                    timestep=timestep.expand(latents.shape[0]).to(latents.dtype) / 1000,
                    guidance=None, encoder_hidden_states=embeddings, txt_ids=text_ids,
                    img_ids=torch.cat([latent_ids, context_ids], dim=1),
                    joint_attention_kwargs=None, return_dict=False,
                )[0]
            return prediction[:, :latents.shape[1]]

        with installed_processors(pipe, manager), pipe.progress_bar(total=len(timesteps)) as progress:
            for index, timestep in enumerate(timesteps):
                pipe._current_timestep = timestep
                manager.clear_cache()
                if index < start_t_idx:
                    prediction = forward('normal', src_embeds, src_text_ids, src_image_latents, src_image_ids, timestep)
                else:
                    forward('cache_insp', insp_embeds, insp_text_ids, insp_image_latents, insp_image_ids, timestep)
                    if src_prompt != insp_prompt or force_three_passes:
                        forward('score_src', src_embeds, src_text_ids, src_image_latents, src_image_ids, timestep)
                    prediction = forward(
                        'manipulate', output_embeds, src_text_ids, src_image_latents, src_image_ids, timestep,
                    )
                latents = pipe.scheduler.step(prediction, timestep, latents, return_dict=False)[0]
                progress.update()
                yield index + 1, len(timesteps)
        unpacked = pipe._unpack_latents_with_ids(latents, latent_ids, latent_h // 2, latent_w // 2)
        mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(unpacked)
        std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps).to(unpacked)
        decoded = pipe.vae.decode(pipe._unpatchify_latents(unpacked * std + mean), return_dict=False)[0]
        image = pipe.image_processor.postprocess(decoded, output_type='pil')[0]
        yield image
    finally:
        pipe._current_timestep = None
        pipe.maybe_free_model_hooks()
