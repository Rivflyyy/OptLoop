"""OptLoop adapter for SDXSv3 (multi-pass per-depth profiling + native flow-matching grid)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..dp import fit_fixed_overhead, quantize_latencies
from ..profile import OptLoopProfile, measure_step_latencies, profile_velocity_tables
from ..sampler import OptLoopSchedule


def load_sdxsv3(
    checkpoint_dir: str | Path,
    *,
    repo_dir: str | Path | None = None,
    device: str = "cuda",
) -> Any:
    """Load a frozen SDXSv3 pipeline using its upstream builder."""
    import torch

    if repo_dir is not None:
        repo_str = str(Path(repo_dir).resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

    from pipeline_sdxsv3 import build_pipeline

    return build_pipeline(str(checkpoint_dir), device=device, dtype=torch.bfloat16)


def measure_sdxsv3_latencies(
    pipe: Any,
    *,
    resolution: int = 1024,
    k_max: int = 2,
    warmup: int = 5,
    iters: int = 25,
    prompt: str = "a photo of a dog",
) -> dict[int, float]:
    """Measure per-step SDXSv3 denoiser latency c(k) (sequential CFG) in ms/image."""
    import torch

    device = next(pipe.transformer.parameters()).device
    dtype = next(pipe.transformer.parameters()).dtype
    cfg_m = pipe.transformer.config
    lat_h, lat_w = resolution // 8, resolution // 8

    with torch.inference_mode():
        pos_emb, pos_mask = pipe.encode_prompt(prompt, device)
        neg_emb, neg_mask = pipe.encode_prompt("", device)
        bsz = pos_emb.shape[0]
        latents = torch.randn((bsz, cfg_m.channels, lat_h, lat_w), device=device, dtype=dtype)
        img = pipe.pack_latents(latents, cfg_m.patch)
        gh, gw = lat_h // cfg_m.patch, lat_w // cfg_m.patch
        pos = pipe.prepare_position_ids(bsz, pos_emb.shape[1], gh, gw, device)
        mask = torch.cat([pos_mask, pos_mask.new_ones(bsz, img.shape[1])], dim=1)
        neg_mask_all = torch.cat([neg_mask, neg_mask.new_ones(bsz, img.shape[1])], dim=1)
        tt = torch.full((bsz,), 0.5, device=device, dtype=dtype)

    def _run_step(k: int) -> Any:
        pipe.transformer.config.loops = k
        _ = pipe.transformer(img, pos_emb, tt, pos, mask)
        return pipe.transformer(img, neg_emb, tt, pos, neg_mask_all)

    try:
        return measure_step_latencies(_run_step, k_max=k_max, warmup=warmup, iters=iters, batch_size=1, device=device)
    finally:
        pipe.transformer.config.loops = k_max


def profile_sdxsv3(
    pipe: Any,
    prompts: Sequence[str],
    *,
    steps: int = 28,
    k_max: int = 2,
    cfg_scale: float = 4.5,
    resolution: int = 1024,
    max_run: int = 10,
    seeds: Sequence[int] | None = None,
    benchmark_iters: int = 25,
) -> OptLoopProfile:
    """Multi-pass per-depth profiling for SDXSv3 on its native shifted flow-matching grid."""
    import torch

    device = next(pipe.transformer.parameters()).device
    dtype = next(pipe.transformer.parameters()).dtype
    cfg_m = pipe.transformer.config
    lat_h, lat_w = resolution // 8, resolution // 8
    seed_list = list(seeds) if seeds is not None else [1000 * idx for idx in range(len(prompts))]
    if len(seed_list) != len(prompts):
        raise ValueError("seeds length must match prompts length")

    step_ms = measure_sdxsv3_latencies(
        pipe, resolution=resolution, k_max=k_max, iters=benchmark_iters
    )
    int_costs = quantize_latencies(step_ms)
    c_fix = fit_fixed_overhead(step_ms)

    def _init_rollout(m: int) -> tuple[torch.Tensor, dict[str, Any]]:
        pos_emb, pos_mask = pipe.encode_prompt(prompts[m], device)
        neg_emb, neg_mask = pipe.encode_prompt("", device)
        bsz = pos_emb.shape[0]
        gen = torch.Generator(device=device).manual_seed(seed_list[m])
        latents = torch.randn((bsz, cfg_m.channels, lat_h, lat_w), generator=gen, device=device, dtype=dtype)
        img = pipe.pack_latents(latents, cfg_m.patch)
        gh, gw = lat_h // cfg_m.patch, lat_w // cfg_m.patch
        pos = pipe.prepare_position_ids(bsz, pos_emb.shape[1], gh, gw, device)
        mask = torch.cat([pos_mask, pos_mask.new_ones(bsz, img.shape[1])], dim=1)
        neg_mask_all = torch.cat([neg_mask, neg_mask.new_ones(bsz, img.shape[1])], dim=1)
        pipe.scheduler.set_timesteps(steps, device=device)
        ctx = {
            "pos_emb": pos_emb,
            "neg_emb": neg_emb,
            "bsz": bsz,
            "pos": pos,
            "mask": mask,
            "neg_mask_all": neg_mask_all,
            "timesteps": list(pipe.scheduler.timesteps),
        }
        return img, ctx

    def _step_velocities(img: torch.Tensor, step_idx: int, ctx: dict[str, Any]) -> list[torch.Tensor]:
        t = ctx["timesteps"][step_idx]
        tt = (t / pipe.scheduler.config.num_train_timesteps).expand(ctx["bsz"]).to(dtype)
        preds: list[torch.Tensor] = []
        for k in range(1, k_max + 1):
            pipe.transformer.config.loops = k
            pp = pipe.transformer(img, ctx["pos_emb"], tt, ctx["pos"], ctx["mask"])
            nn = pipe.transformer(img, ctx["neg_emb"], tt, ctx["pos"], ctx["neg_mask_all"])
            preds.append((nn + cfg_scale * (pp - nn)).float())
        return preds

    def _advance(img: torch.Tensor, pred_full: torch.Tensor, step_idx: int, ctx: dict[str, Any]) -> torch.Tensor:
        t = ctx["timesteps"][step_idx]
        return pipe.scheduler.step(pred_full.to(dtype), t, img, return_dict=False)[0]

    try:
        e_act, e_cache, elapsed = profile_velocity_tables(
            _init_rollout,
            _step_velocities,
            _advance,
            num_prompts=len(prompts),
            steps=steps,
            k_max=k_max,
            max_run=max_run,
        )
    finally:
        pipe.transformer.config.loops = k_max

    return OptLoopProfile(
        backbone="sdxsv3",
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
            "resolution": resolution,
            "profiling_mode": "per_depth_multi_pass",
            "scheduler_grid": "native_shifted_flow_matching",
        },
    )


def sample_sdxsv3(
    pipe: Any,
    prompt: str,
    schedule: Sequence[int] | OptLoopSchedule,
    *,
    seed: int = 0,
    cfg_scale: float = 4.5,
    resolution: int = 1024,
    k_max: int = 2,
) -> Any:
    """Generate one PIL image with SDXSv3 using a static OptLoop schedule."""
    import torch
    from PIL import Image

    seq = schedule.schedule if isinstance(schedule, OptLoopSchedule) else [int(a) for a in schedule]
    steps = len(seq)
    if steps == 0 or seq[0] <= 0:
        raise ValueError("schedule must be non-empty with active step 0 (k > 0)")

    device = next(pipe.transformer.parameters()).device
    dtype = next(pipe.transformer.parameters()).dtype
    cfg_m = pipe.transformer.config
    lat_h, lat_w = resolution // 8, resolution // 8

    with torch.inference_mode():
        pos_emb, pos_mask = pipe.encode_prompt(prompt, device)
        neg_emb, neg_mask = pipe.encode_prompt("", device)
        bsz = pos_emb.shape[0]
        gen = torch.Generator(device=device).manual_seed(int(seed))
        latents = torch.randn((bsz, cfg_m.channels, lat_h, lat_w), generator=gen, device=device, dtype=dtype)
        img = pipe.pack_latents(latents, cfg_m.patch)
        gh, gw = lat_h // cfg_m.patch, lat_w // cfg_m.patch
        pos = pipe.prepare_position_ids(bsz, pos_emb.shape[1], gh, gw, device)
        mask = torch.cat([pos_mask, pos_mask.new_ones(bsz, img.shape[1])], dim=1)
        neg_mask_all = torch.cat([neg_mask, neg_mask.new_ones(bsz, img.shape[1])], dim=1)

        pipe.scheduler.set_timesteps(steps, device=device)
        pred_cached = None
        try:
            for step_index, t in enumerate(pipe.scheduler.timesteps):
                k = seq[step_index]
                if k == 0:
                    if pred_cached is None:
                        raise RuntimeError("Cached prediction missing on skipped step")
                    pred = pred_cached
                else:
                    tt = (t / pipe.scheduler.config.num_train_timesteps).expand(bsz).to(dtype)
                    pipe.transformer.config.loops = k
                    pp = pipe.transformer(img, pos_emb, tt, pos, mask)
                    nn = pipe.transformer(img, neg_emb, tt, pos, neg_mask_all)
                    pred = nn + cfg_scale * (pp - nn)
                    pred_cached = pred
                img = pipe.scheduler.step(pred, t, img, return_dict=False)[0]
        finally:
            pipe.transformer.config.loops = k_max

        latents = pipe.unpack_latents(img, lat_h, lat_w, cfg_m.channels, cfg_m.patch)
        mean = torch.tensor(pipe.vae.config.latents_mean, device=latents.device, dtype=torch.float32).view(1, -1, 1, 1)
        std = torch.tensor(pipe.vae.config.latents_std, device=latents.device, dtype=torch.float32).view(1, -1, 1, 1)
        latents = latents.float() * std + mean
        images = pipe.vae.decode(latents.to(pipe.vae.dtype), return_dict=False)[0]
        images = (images / 2.0 + 0.5).clamp(0.0, 1.0).permute(0, 2, 3, 1).float().cpu().numpy()
        return Image.fromarray((images[0] * 255.0).astype(np.uint8))
