#!/usr/bin/env python3
"""GPU CLI for profiling and running OptLoop on Looped-DiT, Surjo-Image, or SDXSv3."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from optloop import OptLoopProfile, OptLoopSchedule, solve_joint_markov_dp  # noqa: E402
from optloop.backbones.looped_dit import load_looped_dit, profile_looped_dit, sample_looped_dit  # noqa: E402
from optloop.backbones.sdxsv3 import load_sdxsv3, profile_sdxsv3, sample_sdxsv3  # noqa: E402
from optloop.backbones.surjo import load_surjo, profile_surjo, sample_surjo  # noqa: E402


def _read_prompts(prompts_file: Path | None, inline_prompts: list[str] | None) -> list[str]:
    if prompts_file is not None:
        lines = [ln.strip() for ln in prompts_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            raise ValueError(f"No prompts found in {prompts_file}")
        return lines
    if inline_prompts:
        return list(inline_prompts)
    raise ValueError("Provide either --prompts-file or --prompt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile or generate images with OptLoop.")
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd in ("profile", "generate"):
        sp = sub.add_parser(cmd)
        sp.add_argument("--backbone", choices=("looped_dit", "surjo", "sdxsv3"), required=True)
        sp.add_argument("--repo-dir", type=Path, default=None, help="Directory containing upstream backbone code.")
        sp.add_argument("--checkpoint", type=Path, required=True, help="Model checkpoint or weights directory.")
        sp.add_argument("--text-encoder", type=Path, default=None, help="FLAN-T5 path (required for looped_dit).")
        sp.add_argument("--device", default="cuda")
        sp.add_argument("--prompts-file", type=Path, default=None, help="Text file with one prompt per line.")
        sp.add_argument("--prompt", action="append", default=None, help="Inline prompt (may be repeated).")
        sp.add_argument("--cfg-scale", type=float, default=None, help="Override backbone default CFG scale.")

        if cmd == "profile":
            sp.add_argument("--steps", type=int, default=None)
            sp.add_argument("--max-run", type=int, default=None)
            sp.add_argument("--out", type=Path, required=True, help="Output path for OptLoopProfile JSON.")
        else:
            sp.add_argument("--schedule", type=Path, default=None, help="Pre-solved OptLoopSchedule JSON.")
            sp.add_argument("--profile", type=Path, default=None, help="Solve schedule on the fly from this profile.")
            sp.add_argument("--latency-pct", type=float, default=None, help="Target latency %% when using --profile.")
            sp.add_argument("--seed", type=int, default=0, help="Base random seed.")
            sp.add_argument("--out-dir", type=Path, required=True, help="Directory to save generated PNGs.")

    return parser.parse_args()


def _resolve_schedule(args: argparse.Namespace) -> OptLoopSchedule:
    if args.schedule is not None:
        return OptLoopSchedule.load(args.schedule)
    if args.profile is None or args.latency_pct is None:
        raise ValueError("Provide either --schedule or both --profile and --latency-pct")
    profile = OptLoopProfile.load(args.profile)
    lat_frac = args.latency_pct / 100.0
    res = solve_joint_markov_dp(
        e_act=profile.e_act,
        e_cache=profile.e_cache,
        step_costs=profile.int_costs,
        budget=profile.budget_from_fraction(lat_frac),
        allowed_actions=list(range(0, profile.k_max + 1)),
        max_run=profile.max_run,
    )
    return OptLoopSchedule.from_dp_result(
        profile.backbone, res, int_costs=profile.int_costs, latency_fraction=lat_frac
    )


def main() -> None:
    args = parse_args()
    prompts = _read_prompts(args.prompts_file, args.prompt)

    if args.command == "profile":
        if args.backbone == "looped_dit":
            if args.text_encoder is None:
                raise ValueError("--text-encoder is required for looped_dit")
            model, encoder, cfg = load_looped_dit(
                args.checkpoint, args.text_encoder, repo_dir=args.repo_dir, device=args.device
            )
            prof = profile_looped_dit(
                model,
                encoder,
                cfg,
                prompts,
                steps=args.steps or 100,
                cfg_scale=6.0 if args.cfg_scale is None else args.cfg_scale,
                max_run=35 if args.max_run is None else args.max_run,
            )
        elif args.backbone == "surjo":
            model, tok, enc, _vae, dtype = load_surjo(args.checkpoint, repo_dir=args.repo_dir, device=args.device)
            prof = profile_surjo(
                model,
                tok,
                enc,
                dtype,
                prompts,
                steps=args.steps or 50,
                cfg_scale=3.0 if args.cfg_scale is None else args.cfg_scale,
                max_run=15 if args.max_run is None else args.max_run,
            )
        else:
            pipe = load_sdxsv3(args.checkpoint, repo_dir=args.repo_dir, device=args.device)
            prof = profile_sdxsv3(
                pipe,
                prompts,
                steps=args.steps or 28,
                cfg_scale=4.5 if args.cfg_scale is None else args.cfg_scale,
                max_run=10 if args.max_run is None else args.max_run,
            )
        prof.save(args.out)
        print(f"Saved profile to {args.out} (c_fix={prof.c_fix:.3f}, int_costs={prof.int_costs})")
        return

    # Generate command
    from PIL import Image

    schedule = _resolve_schedule(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.backbone == "looped_dit":
        if args.text_encoder is None:
            raise ValueError("--text-encoder is required for looped_dit")
        model, encoder, cfg = load_looped_dit(
            args.checkpoint, args.text_encoder, repo_dir=args.repo_dir, device=args.device
        )
        seeds = [args.seed + i for i in range(len(prompts))]
        imgs = sample_looped_dit(
            model,
            encoder,
            cfg,
            prompts,
            schedule,
            seeds=seeds,
            cfg_scale=6.0 if args.cfg_scale is None else args.cfg_scale,
        )
        imgs_u8 = ((imgs.clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        for idx, arr in enumerate(imgs_u8):
            out_path = args.out_dir / f"{idx:05d}.png"
            Image.fromarray(arr).save(out_path)
            print(f"Saved {out_path}")
    elif args.backbone == "surjo":
        model, tok, enc, vae, dtype = load_surjo(args.checkpoint, repo_dir=args.repo_dir, device=args.device)
        for idx, prompt in enumerate(prompts):
            im = sample_surjo(
                model,
                tok,
                enc,
                vae,
                dtype,
                prompt,
                schedule,
                seed=args.seed + idx,
                cfg_scale=3.0 if args.cfg_scale is None else args.cfg_scale,
            )
            out_path = args.out_dir / f"{idx:05d}.png"
            im.save(out_path)
            print(f"Saved {out_path}")
    else:
        pipe = load_sdxsv3(args.checkpoint, repo_dir=args.repo_dir, device=args.device)
        for idx, prompt in enumerate(prompts):
            im = sample_sdxsv3(
                pipe,
                prompt,
                schedule,
                seed=args.seed + idx,
                cfg_scale=4.5 if args.cfg_scale is None else args.cfg_scale,
            )
            out_path = args.out_dir / f"{idx:05d}.png"
            im.save(out_path)
            print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
