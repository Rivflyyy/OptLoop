"""OptLoop adapter for Looped-DiT (single-pass intermediate-exit profiling + Euler sampling)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

from ..dp import fit_fixed_overhead, quantize_latencies
from ..profile import OptLoopProfile, measure_step_latencies, profile_velocity_tables
from ..sampler import OptLoopSchedule, euler_sample_with_schedule


def load_looped_dit(
    checkpoint: str | Path,
    text_encoder_path: str | Path,
    *,
    repo_dir: str | Path | None = None,
    device: str = "cuda",
) -> tuple[Any, Any, Any]:
    """Load a frozen Looped-DiT model and FLAN-T5 text encoder.

    Args:
        checkpoint: Path to the Looped-DiT checkpoint (e.g. ``looped-dit-b16.pt``).
        text_encoder_path: Path or HuggingFace ID for FLAN-T5 (e.g. ``google/flan-t5-large``).
        repo_dir: Optional directory containing the upstream ``looped_dit`` package.
        device: Target torch device string.

    Returns:
        ``(model, text_encoder, cfg)``.
    """
    import torch

    if repo_dir is not None:
        repo_str = str(Path(repo_dir).resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

    from looped_dit.pipeline import TextEncoder, load_model

    torch_device = torch.device(device)
    model, cfg = load_model(Path(checkpoint), torch_device)
    encoder = TextEncoder(str(text_encoder_path), cfg.prompt_length, torch_device)
    return model, encoder, cfg


def measure_looped_dit_latencies(
    model: Any,
    encoder: Any,
    cfg: Any,
    *,
    k_max: int = 4,
    batch_size: int = 1,
    warmup: int = 10,
    iters: int = 60,
    prompt: str = "a photo of a cat",
) -> dict[int, float]:
    """Measure per-step denoiser latency c(k) in ms/image on the active GPU."""
    import torch

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    ids, mask = encoder.tokenize([prompt] * batch_size)
    text = encoder.encode(ids, mask).to(dtype)
    null_mask = torch.zeros_like(mask)
    branch_text = torch.cat([text, text], dim=0)
    branch_mask = torch.cat([mask, null_mask], dim=0)
    x = torch.randn(2 * batch_size, 3, cfg.image_size, cfg.image_size, device=device, dtype=torch.float32)

    def _run_step(k: int) -> Any:
        with torch.autocast(device.type, dtype=dtype, enabled=(device.type == "cuda" and dtype != torch.float32)):
            return model(x, branch_text, branch_mask, num_loops=k)

    return measure_step_latencies(
        _run_step,
        k_max=k_max,
        warmup=warmup,
        iters=iters,
        batch_size=batch_size,
        device=device,
    )


def profile_looped_dit(
    model: Any,
    encoder: Any,
    cfg: Any,
    prompts: Sequence[str],
    *,
    steps: int = 100,
    k_max: int = 4,
    cfg_scale: float = 6.0,
    max_run: int = 35,
    seeds: Sequence[int] | None = None,
    min_sigma: float = 0.05,
    benchmark_iters: int = 60,
) -> OptLoopProfile:
    """Single-pass Looped-DiT profiling using intermediate exit decoding.

    Runs one full-depth trajectory per calibration prompt, decoding all intermediate
    loop depths ``1..k_max`` in a single forward pass per step.
    """
    import torch

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    ts = [i / float(steps) for i in range(steps + 1)]
    seed_list = list(seeds) if seeds is not None else [1000 * idx for idx in range(len(prompts))]
    if len(seed_list) != len(prompts):
        raise ValueError("seeds length must match prompts length")

    step_ms = measure_looped_dit_latencies(model, encoder, cfg, k_max=k_max, iters=benchmark_iters)
    int_costs = quantize_latencies(step_ms)
    c_fix = fit_fixed_overhead(step_ms)
    exit_loops = tuple(range(1, k_max))

    def _init_rollout(m: int) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        ids, mask = encoder.tokenize([prompts[m]])
        emb = encoder.encode(ids, mask).to(dtype)
        null_mask = torch.zeros_like(mask)
        branch_text = torch.cat([emb, emb], dim=0)
        branch_mask = torch.cat([mask, null_mask], dim=0)
        gen = torch.Generator(device=device).manual_seed(seed_list[m])
        x0 = (
            torch.randn(1, 3, cfg.image_size, cfg.image_size, device=device, generator=gen, dtype=torch.float32)
            * cfg.noise_scale
        )
        return x0, (branch_text, branch_mask)

    def _step_velocities(
        x: torch.Tensor,
        step_idx: int,
        ctx: tuple[torch.Tensor, torch.Tensor],
    ) -> list[torch.Tensor]:
        branch_text, branch_mask = ctx
        s_t = max(1.0 - ts[step_idx], min_sigma)
        bx = torch.cat([x, x], dim=0)
        with torch.autocast(device.type, dtype=dtype, enabled=(device.type == "cuda" and dtype != torch.float32)):
            final, exits = model(bx, branch_text, branch_mask, exit_loops=exit_loops)
        preds = [exits[k] for k in exit_loops] + [final]
        vs: list[torch.Tensor] = []
        for pr in preds:
            pc, pu = pr[:1].float(), pr[1:].float()
            pg = pu + cfg_scale * (pc - pu)
            vs.append((pg - x) / s_t)
        return vs

    def _advance(
        x: torch.Tensor,
        v_full: torch.Tensor,
        step_idx: int,
        _ctx: Any,
    ) -> torch.Tensor:
        return x + (ts[step_idx + 1] - ts[step_idx]) * v_full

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
        backbone="looped_dit_b16",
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
            "image_size": int(cfg.image_size),
            "profiling_mode": "single_pass",
        },
    )


def sample_looped_dit(
    model: Any,
    encoder: Any,
    cfg: Any,
    prompts: Sequence[str],
    schedule: Sequence[int] | OptLoopSchedule,
    *,
    seeds: Sequence[int] | None = None,
    cfg_scale: float = 6.0,
    min_sigma: float = 0.05,
) -> Any:
    """Generate a batch of images with Looped-DiT under a static OptLoop schedule.

    Returns:
        Float tensor ``x_T`` of shape ``[B, 3, H, W]`` in ``[-1, 1]`` range.
    """
    import torch

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    batch_size = len(prompts)
    seed_list = list(seeds) if seeds is not None else list(range(batch_size))
    if len(seed_list) != batch_size:
        raise ValueError("seeds length must match prompts length")

    ids, mask = encoder.tokenize(list(prompts))
    text = encoder.encode(ids, mask).to(dtype)
    null_mask = torch.zeros_like(mask)
    branch_text = torch.cat([text, text], dim=0)
    branch_mask = torch.cat([mask, null_mask], dim=0)

    parts = []
    for seed in seed_list:
        gen = torch.Generator(device=device).manual_seed(int(seed))
        parts.append(
            torch.randn(1, 3, cfg.image_size, cfg.image_size, device=device, generator=gen, dtype=torch.float32)
            * cfg.noise_scale
        )
    x0 = torch.cat(parts, dim=0)

    def _velocity(x: torch.Tensor, _step_idx: int, t0: float, k: int) -> torch.Tensor:
        s_t = max(1.0 - t0, min_sigma)
        bx = torch.cat([x, x], dim=0)
        with torch.autocast(device.type, dtype=dtype, enabled=(device.type == "cuda" and dtype != torch.float32)):
            branch_pred = model(bx, branch_text, branch_mask, num_loops=k)
        pc, pu = branch_pred[:batch_size].float(), branch_pred[batch_size:].float()
        pred = pu + cfg_scale * (pc - pu)
        return (pred - x) / s_t

    return euler_sample_with_schedule(x0, schedule, _velocity).float()
