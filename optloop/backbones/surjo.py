"""OptLoop adapter for Surjo-Image (multi-pass per-depth profiling + Euler sampling)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

from ..dp import fit_fixed_overhead, quantize_latencies
from ..profile import OptLoopProfile, measure_step_latencies, profile_velocity_tables
from ..sampler import OptLoopSchedule, euler_sample_with_schedule


def load_surjo(
    weights_dir: str | Path,
    *,
    repo_dir: str | Path | None = None,
    device: str = "cuda",
) -> tuple[Any, Any, Any, Any, Any]:
    """Load frozen Surjo-Image components (model, tokenizer, text encoder, VAE, dtype)."""
    import torch
    from diffusers import AutoencoderKLFlux2
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    if repo_dir is not None:
        repo_str = str(Path(repo_dir).resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

    from modeling_surjo_image_preview import SurjoImagePreviewDiT

    weights = Path(weights_dir)
    torch_device = torch.device(device)
    use_amp = torch_device.type == "cuda"
    dtype = torch.float32
    if use_amp:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    model = (
        SurjoImagePreviewDiT.from_pretrained(weights / "model", local_files_only=True, torch_dtype=dtype)
        .to(torch_device)
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(weights / "encoder", local_files_only=True)
    encoder = (
        AutoModelForMaskedLM.from_pretrained(
            weights / "encoder", local_files_only=True, trust_remote_code=True, dtype=dtype
        )
        .to(torch_device)
        .eval()
        .lfm2
    )
    vae = (
        AutoencoderKLFlux2.from_pretrained(weights / "decoder" / "vae", local_files_only=True, torch_dtype=dtype)
        .to(torch_device)
        .eval()
    )
    return model, tokenizer, encoder, vae, dtype


def measure_surjo_latencies(
    model: Any,
    tokenizer: Any,
    encoder: Any,
    dtype: Any,
    *,
    k_max: int = 2,
    warmup: int = 5,
    iters: int = 40,
    prompt: str = "a photo of a dog",
) -> dict[int, float]:
    """Measure per-step Surjo-Image denoiser latency c(k) in ms/image."""
    import torch

    device = next(model.parameters()).device
    enc = tokenizer(["", prompt], padding="max_length", truncation=True, max_length=128, return_tensors="pt").to(device)
    with torch.inference_mode():
        ctx = encoder(**enc).last_hidden_state.to(dtype)
        cmask = enc["attention_mask"].to(dtype)
        z = torch.randn(1, 128, 16, 16, device=device, dtype=dtype)
        t_d = torch.full((2,), 0.5, device=device)

    def _run_step(k: int) -> Any:
        with torch.autocast(device.type, dtype=dtype, enabled=(device.type == "cuda")):
            return model(torch.cat([z, z]), t_d, ctx, ctx_mask=cmask, deepsup=False, loop_iters=k)

    return measure_step_latencies(_run_step, k_max=k_max, warmup=warmup, iters=iters, batch_size=1, device=device)


def profile_surjo(
    model: Any,
    tokenizer: Any,
    encoder: Any,
    dtype: Any,
    prompts: Sequence[str],
    *,
    steps: int = 50,
    k_max: int = 2,
    cfg_scale: float = 3.0,
    max_run: int = 15,
    seeds: Sequence[int] | None = None,
    benchmark_iters: int = 40,
) -> OptLoopProfile:
    """Multi-pass per-depth profiling for Surjo-Image (T=50, K_max=2)."""
    import torch

    device = next(model.parameters()).device
    dt = 1.0 / float(steps)
    seed_list = list(seeds) if seeds is not None else [1000 * idx for idx in range(len(prompts))]
    if len(seed_list) != len(prompts):
        raise ValueError("seeds length must match prompts length")

    step_ms = measure_surjo_latencies(model, tokenizer, encoder, dtype, k_max=k_max, iters=benchmark_iters)
    int_costs = quantize_latencies(step_ms)
    c_fix = fit_fixed_overhead(step_ms)

    def _init_rollout(m: int) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        enc = tokenizer(
            ["", prompts[m]], padding="max_length", truncation=True, max_length=128, return_tensors="pt"
        ).to(device)
        ctx = encoder(**enc).last_hidden_state.to(dtype)
        cmask = enc["attention_mask"].to(dtype)
        gen = torch.Generator(device=device).manual_seed(seed_list[m])
        z0 = torch.randn(1, 128, 16, 16, device=device, generator=gen, dtype=dtype)
        return z0, (ctx, cmask)

    def _step_velocities(
        z: torch.Tensor,
        step_idx: int,
        ctx_pair: tuple[torch.Tensor, torch.Tensor],
    ) -> list[torch.Tensor]:
        ctx, cmask = ctx_pair
        t = torch.full((2,), step_idx * dt, device=device)
        vs: list[torch.Tensor] = []
        for k in range(1, k_max + 1):
            with torch.autocast(device.type, dtype=dtype, enabled=(device.type == "cuda")):
                out = model(torch.cat([z, z]), t, ctx, ctx_mask=cmask, deepsup=False, loop_iters=k)
            u, c = out.float().chunk(2)
            vs.append(u + cfg_scale * (c - u))
        return vs

    def _advance(z: torch.Tensor, v_full: torch.Tensor, _step_idx: int, _ctx: Any) -> torch.Tensor:
        return (z + dt * v_full).to(dtype)

    e_act, e_cache, elapsed = profile_velocity_tables(
        _init_rollout,
        _step_velocities,
        _advance,
        num_prompts=len(prompts),
        steps=steps,
        k_max=k_max,
        max_run=max_run,
    )

    return OptLoopProfile(
        backbone="surjo_image",
        steps=steps,
        k_max=k_max,
        max_run=max_run,
        e_act=e_act,
        e_cache=e_cache,
        int_costs=int_costs,
        step_ms=step_ms,
        c_fix=c_fix,
        num_prompts=len(prompts),
        profiling_seconds=elapsed,
        metadata={
            "cfg_scale": cfg_scale,
            "resolution": 256,
            "profiling_mode": "per_depth_multi_pass",
        },
    )


def sample_surjo(
    model: Any,
    tokenizer: Any,
    encoder: Any,
    vae: Any,
    dtype: Any,
    prompt: str,
    schedule: Sequence[int] | OptLoopSchedule,
    *,
    seed: int = 0,
    cfg_scale: float = 3.0,
) -> Any:
    """Generate one PIL image with Surjo-Image using a static OptLoop schedule."""
    import torch
    from PIL import Image

    device = next(model.parameters()).device
    with torch.inference_mode():
        encoded = tokenizer(
            ["", prompt], padding="max_length", truncation=True, max_length=128, return_tensors="pt"
        ).to(device)
        context = encoder(**encoded).last_hidden_state.to(dtype)
        context_mask = encoded["attention_mask"].to(dtype)
        gen = torch.Generator(device=device).manual_seed(int(seed))
        z0 = torch.randn(1, 128, 16, 16, device=device, generator=gen, dtype=dtype)

        def _velocity(z: torch.Tensor, _step_idx: int, t0: float, k: int) -> torch.Tensor:
            t = torch.full((2,), t0, device=device)
            with torch.autocast(device.type, dtype=dtype, enabled=(device.type == "cuda")):
                out = model(torch.cat([z, z]), t, context, ctx_mask=context_mask, deepsup=False, loop_iters=k)
            u, c = out.float().chunk(2)
            return (u + cfg_scale * (c - u)).to(dtype)

        z = euler_sample_with_schedule(z0, schedule, _velocity).to(dtype)
        mean = vae.bn.running_mean.float().view(1, -1, 1, 1)
        var = vae.bn.running_var.float().view(1, -1, 1, 1)
        latent = (z.float() * torch.sqrt(var + vae.config.batch_norm_eps) + mean).to(dtype)
        unpacked = latent.view(1, 32, 2, 2, 16, 16).permute(0, 1, 4, 2, 5, 3).reshape(1, 32, 32, 32)
        image = (vae.decode(unpacked).sample.clamp(-1, 1) + 1.0) / 2.0
        pixels = (255.0 * image[0].permute(1, 2, 0).float().cpu()).to(torch.uint8).numpy()
        return Image.fromarray(pixels)
