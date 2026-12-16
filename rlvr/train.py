"""Standalone 4-arm strictly on-policy RLVR training orchestrator.

Locked 16 Dec 2026 factorial design (standalone BF16 on-policy RLVR):
  - ``arm1_rloo``:          k = 1, lambda = 0.0
  - ``arm2_pkpo``:          k = 4 (exact zero-sum LOO PKPO), lambda = 0.0
  - ``arm3_rloo_brevity``:  k = 1, lambda = brevity_lambda (> 0)
  - ``arm4_pkpo_brevity``:  k = 4 (exact zero-sum LOO PKPO), lambda = brevity_lambda (> 0)

Key guarantees:
  - Paired prompt stream per seed across all 4 arms (equal 1/3 Math + 1/3 Coding +
    1/3 4_nums Countdown every step when prompts_per_step is a multiple of 3).
  - Exact on-policy T=0.80, top_p=1.0, top_k=-1 sampling paired with 1/T logit
    scaling in chunked PyTorch backward + per-step vLLM-vs-PyTorch logprob parity.
  - Fixed-constant Dr. GRPO token normalization (no per-sequence 1/L_i inflation).
  - Preemption-safe Spot recovery: atomic checkpoints, atomic JSONL truncation on
    resume, and milestone HF snapshots at 25%, 50%, 75%, and 100% of total_steps.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

# NOTE: Do NOT set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True on the driver process —
# cuMem expandable segments use pidfd_getfd for CUDA IPC weight sync, which fails inside standard
# Docker containers without CAP_SYS_PTRACE. Instead, call torch.cuda.empty_cache() before waking vLLM.
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rlvr._utils.metrics import compute_repetition_rate
from rlvr._utils.metrics import StepNvmlSampler, summarize_response_lengths

from .advantages import (
    RLVR_ARMS,
    compute_rlvr_group_advantages,
    pass_at_k_unbiased,
)
from .config import collect_environment, resolve_git_revision
from .prompting import (
    compute_mode_think_answer_tokens,
    render_and_verify_prompt,
    resolve_e0a_stop_tokens,
    resolve_think_token_ids,
    verify_stop_token_ids,
)
from .rlvr_trainer import RlvrRollout, RlvrTrainer
from .rollout_engine import RlvrRolloutEngine
from .train_data import (
    TRAIN_DOMAINS,
    MultiDomainVerifierPool,
    build_epoch_stream,
    load_jsonl,
    sha256_file,
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def make_step_rollout_seeds(
    *,
    run_seed: int,
    step: int,
    n_prompts: int,
    group_size: int,
) -> list[int]:
    """Deterministic, independent rollout seeds paired across all 4 arms for a given run_seed."""
    out: list[int] = []
    for p_idx in range(n_prompts):
        for r_idx in range(group_size):
            digest = hashlib.blake2b(
                f"rlvr_v1|{run_seed}|{step}|{p_idx}|{r_idx}".encode("utf-8"),
                digest_size=8,
            ).digest()
            out.append(int.from_bytes(digest, "little") & 0x7FFFFFFF)
    return out


def compute_milestone_steps(total_steps: int) -> dict[int, str]:
    """Return step indices (1-based completed count -> label) for 25/50/75/100% milestones."""
    if total_steps <= 0:
        return {}
    out: dict[int, str] = {}
    for pct in (25, 50, 75, 100):
        s = max(1, int(round(total_steps * pct / 100.0)))
        out[s] = f"milestone_{pct:03d}pct"
    return out


def atomic_truncate_jsonl_before_step(path: Path, start_step: int) -> int:
    """Keep strictly records with ``step < start_step`` on preemption resume."""
    if not path.exists():
        return 0
    kept: list[str] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            if int(rec.get("step", -1)) < int(start_step):
                kept.append(s)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for line in kept:
            f.write(line + "\n")
    tmp.replace(path)
    return len(kept)


def append_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()


def get_batch_for_step(
    base_interleaved: list[dict],
    *,
    run_seed: int,
    step: int,
    prompts_per_step: int,
    epoch_cache: dict[int, list[dict]],
) -> tuple[list[dict], int]:
    """Deterministically slice ``prompts_per_step`` prompts for ``step`` with exact 1/3 balance."""
    n_stream = len(base_interleaved)
    if n_stream < prompts_per_step:
        raise ValueError(f"Manifest size {n_stream} < prompts_per_step {prompts_per_step}")
    global_start = int(step) * int(prompts_per_step)
    batch: list[dict] = []
    first_epoch = global_start // n_stream
    for offset in range(prompts_per_step):
        pos = global_start + offset
        ep = pos // n_stream
        idx = pos % n_stream
        if ep not in epoch_cache:
            epoch_cache[ep] = build_epoch_stream(base_interleaved, seed=run_seed, epoch=ep)
        batch.append(epoch_cache[ep][idx])
    return batch, int(first_epoch)


def _summarize_domain_step(
    rollouts: list[RlvrRollout],
    verifications: list[dict],
    think_infos: list[dict],
    group_size: int,
    *,
    cjk_flags: list[bool] | None = None,
    rep4_vals: list[float] | None = None,
) -> dict:
    if not rollouts:
        return {}
    n = len(rollouts)
    lengths = [len(r.response_ids) for r in rollouts]
    len_stats = summarize_response_lengths(lengths)
    rewards = [float(v["reward"]) for v in verifications]
    truncs = [r.finish_reason == "length" for r in rollouts]
    end_thinks = [bool(t["has_end_think"]) for t in think_infos]
    cjks = cjk_flags if cjk_flags is not None else [bool(_CJK_RE.search(r.response_text)) for r in rollouts]
    rep4s = (
        rep4_vals
        if rep4_vals is not None
        else [float(compute_repetition_rate(r.response_ids, n=4)) for r in rollouts]
    )

    by_grp: dict[int, list[int]] = collections.defaultdict(list)
    for r, v in zip(rollouts, verifications, strict=True):
        by_grp[r.group_index].append(1 if v["correct"] else 0)

    p1_list: list[float] = []
    p4_list: list[float] = []
    p8_list: list[float] = []
    for cs in by_grp.values():
        gn = len(cs)
        gc = sum(cs)
        p1_list.append(pass_at_k_unbiased(gn, gc, 1))
        if gn >= 4:
            p4_list.append(pass_at_k_unbiased(gn, gc, 4))
        if gn >= 8:
            p8_list.append(pass_at_k_unbiased(gn, gc, 8))

    return {
        "n_rollouts": n,
        "n_prompts": len(by_grp),
        "pass_at_1": round(statistics.fmean(p1_list), 4) if p1_list else 0.0,
        "pass_at_4": round(statistics.fmean(p4_list), 4) if p4_list else None,
        "pass_at_8": round(statistics.fmean(p8_list), 4) if p8_list else None,
        "reward_mean": round(sum(rewards) / n, 4),
        "trunc_rate": round(sum(truncs) / n, 4),
        "end_think_rate": round(sum(end_thinks) / n, 4),
        "cjk_rate": round(sum(cjks) / n, 4),
        "rep4_mean": round(sum(rep4s) / n, 4),
        "length": {k: round(float(v), 2) for k, v in len_stats.items()},
    }


def run_rlvr_training(args: argparse.Namespace) -> dict:
    if args.arm not in RLVR_ARMS:
        raise ValueError(f"Unsupported arm {args.arm!r}. Expected one of {RLVR_ARMS}")
    if args.prompts_per_step % 3 != 0 and not args.allow_unbalanced_batch:
        raise ValueError(
            f"prompts_per_step={args.prompts_per_step} must be a multiple of 3 for exact 1/3 "
            "equal-domain sampling per step (pass --allow-unbalanced-batch only for tiny smoke tests)."
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    rollouts_path = out_dir / "rollouts.jsonl"

    # Seed Python & PyTorch deterministically
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Load deterministic 3-domain manifest
    manifest_path = Path(args.manifest_path)
    base_interleaved = load_jsonl(manifest_path)
    manifest_sha = sha256_file(manifest_path)

    # Load tokenizer & verify chat template / stop token contract
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=False)
    stop_ids = resolve_e0a_stop_tokens(args.model_path, tokenizer)
    verify_stop_token_ids(stop_ids, prompt_family=args.prompt_family)
    think_open_id, think_close_id = resolve_think_token_ids(tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stop_ids[0]

    # Pre-render and verify every prompt in manifest once (fails loudly on template/length defects)
    prompt_cache: dict[str, tuple[int, ...]] = {}
    for item in base_interleaved:
        cid = str(item["canon_id"])
        if cid in prompt_cache:
            continue
        raw_p = item.get("prompt_text") if item.get("prompt_text") is not None else item["problem"]
        rendered = render_and_verify_prompt(
            tokenizer,
            str(raw_p),
            prompt_family=args.prompt_family,
            system_prompt=None,
            enforce_thinking_prefix=True,
            answer_format=str(item.get("answer_format", "boxed")),
            max_prompt_tokens=args.max_prompt_tokens,
        )
        prompt_cache[cid] = tuple(int(x) for x in rendered.token_ids)

    # Save resolved config & environment provenance
    resolved_cfg = {
        "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_revision": resolve_git_revision(Path(__file__).resolve().parents[1]),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "manifest_size": len(base_interleaved),
        "stop_token_ids": stop_ids,
        "think_open_id": think_open_id,
        "think_close_id": think_close_id,
        "pad_id": pad_id,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    (out_dir / "resolved_config.json").write_text(
        json.dumps(resolved_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "environment.json").write_text(
        json.dumps(collect_environment(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Load BF16 policy model on CUDA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation=args.attn_implementation,
        trust_remote_code=False,
    ).to(device)
    model.config.use_cache = False

    trainer = RlvrTrainer(
        model,
        pad_id=pad_id,
        learning_rate=args.learning_rate,
        sampling_temperature=args.temperature,
        length_norm_constant=args.length_norm_constant,
        gradient_checkpointing=args.gradient_checkpointing,
        gc_threshold_tokens=args.gc_threshold_tokens,
        weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2),
        max_grad_norm=args.max_grad_norm,
        logit_chunk_size=args.logit_chunk_size,
        compile_loss=args.compile_loss,
    )

    start_step = 0
    latest_ckpt = ckpt_root / "latest"
    if args.resume and (latest_ckpt / "trainer_state.pt").exists():
        restored = trainer.load_checkpoint(latest_ckpt)
        start_step = int(restored["step"])
        print(
            f"[RLVR] Resumed {args.arm} (seed={args.seed}) from step={start_step}, "
            f"policy_version={trainer.policy_version}",
            flush=True,
        )
    # Always truncate logs strictly to step < start_step (clears stale rows on fresh runs & preemption tails on resume).
    atomic_truncate_jsonl_before_step(metrics_path, start_step)
    atomic_truncate_jsonl_before_step(rollouts_path, start_step)

    # Initialize Ray + colocated vLLM rollout engine
    import ray

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False)

    max_model_len = int(args.max_prompt_tokens) + int(args.max_new_tokens)
    rollout_engine = RlvrRolloutEngine(
        model=args.model_path,
        max_model_len=max_model_len,
        gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        max_num_seqs=args.vllm_max_num_seqs,
        max_num_batched_tokens=args.vllm_max_num_batched_tokens,
        enable_prefix_caching=True,
        enforce_eager=args.vllm_enforce_eager,
        logprobs_mode="processed_logprobs",
        attention_backend=args.vllm_attention_backend,
        speculative_ngram_tokens=args.speculative_ngram_tokens,
        ngram_prompt_lookup_min=args.ngram_prompt_lookup_min,
        ngram_prompt_lookup_max=args.ngram_prompt_lookup_max,
    )

    # If resumed from checkpoint, sync restored weights into vLLM immediately before first rollout
    if start_step > 0:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        rollout_engine.sync_weights(trainer.model, trainer.policy_version)

    nvml = StepNvmlSampler(enabled=(device.type == "cuda"))
    nvml.start()
    verifier_pool = MultiDomainVerifierPool(max_workers=args.coding_workers)
    milestones = compute_milestone_steps(args.total_steps)
    epoch_cache: dict[int, list[dict]] = {}
    last_metrics: dict = {}

    try:
        for step in range(start_step, args.total_steps):
            t_step0 = time.perf_counter()
            nvml.snapshot_and_reset()

            batch_items, epoch = get_batch_for_step(
                base_interleaved,
                run_seed=args.seed,
                step=step,
                prompts_per_step=args.prompts_per_step,
                epoch_cache=epoch_cache,
            )
            p_ids_list = [prompt_cache[str(it["canon_id"])] for it in batch_items]
            p_cids = [str(it["canon_id"]) for it in batch_items]
            p_doms = [str(it["domain_key"]) for it in batch_items]
            rollout_seeds = make_step_rollout_seeds(
                run_seed=args.seed,
                step=step,
                n_prompts=len(batch_items),
                group_size=args.group_size,
            )

            # 1. Generate strictly on-policy rollouts
            t_roll0 = time.perf_counter()
            rollouts = rollout_engine.generate_groups(
                problem_ids=p_cids,
                domain_keys=p_doms,
                prompt_ids_list=p_ids_list,
                group_size=args.group_size,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                stop_token_ids=stop_ids,
                seeds=rollout_seeds,
                collect_logprobs=True,
            )
            rollout_s = time.perf_counter() - t_roll0

            # Put vLLM into Level-2 sleep to free VRAM for BF16 backward
            rollout_engine.sleep(level=2)
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # 2. Verify rollouts across Math, Coding (sandbox), and Countdown using persistent worker pool
            t_ver0 = time.perf_counter()
            flat_items = [batch_items[r.group_index] for r in rollouts]
            flat_texts = [r.response_text for r in rollouts]
            flat_truncs = [r.finish_reason == "length" for r in rollouts]
            verifications = verifier_pool.verify_batch(
                flat_items,
                flat_texts,
                flat_truncs,
                math_timeout_seconds=args.math_timeout_seconds,
            )
            verify_s = time.perf_counter() - t_ver0

            # 3. Compute exact zero-sum LOO RLVR advantages per prompt group
            n_prompts = len(batch_items)
            g = int(args.group_size)
            all_adv_total: list[float] = [0.0] * len(rollouts)
            all_adv_succ: list[float] = [0.0] * len(rollouts)
            all_adv_brev: list[float] = [0.0] * len(rollouts)
            all_adv_brev_corr: list[float] = [0.0] * len(rollouts)
            all_adv_brev_len: list[float] = [0.0] * len(rollouts)
            all_brev_bonus: list[float] = [0.0] * len(rollouts)
            group_stats: list[dict] = []

            for grp_idx in range(n_prompts):
                idxs = [i for i, r in enumerate(rollouts) if r.group_index == grp_idx]
                g_rewards = [verifications[i]["reward"] for i in idxs]
                g_lengths = [len(rollouts[i].response_ids) for i in idxs]
                adv_info = compute_rlvr_group_advantages(
                    g_rewards,
                    g_lengths,
                    arm=args.arm,
                    max_length=args.max_new_tokens,
                    pkpo_k=args.pkpo_k,
                    brevity_lambda=args.brevity_lambda,
                )
                adv_info["domain_key"] = str(batch_items[grp_idx]["domain_key"])
                group_stats.append(adv_info)
                for pos_in_g, flat_i in enumerate(idxs):
                    all_adv_total[flat_i] = adv_info["total_advantages"][pos_in_g]
                    all_adv_succ[flat_i] = adv_info["succ_advantages"][pos_in_g]
                    all_adv_brev[flat_i] = adv_info["brev_advantages_scaled"][pos_in_g]
                    all_adv_brev_corr[flat_i] = adv_info["brev_corr_advantages_scaled"][pos_in_g]
                    all_adv_brev_len[flat_i] = adv_info["brev_len_advantages_scaled"][pos_in_g]
                    all_brev_bonus[flat_i] = adv_info["brev_bonuses"][pos_in_g]

            # 3b. Optional read-only parameter-space component gradient probe (Step 0, every N steps, final step).
            # Skip automatically on non-brevity arms (lambda == 0.0) where g_brev_corr == g_brev_len == 0 identically.
            grad_probe: dict | None = None
            has_brevity_arm = (
                args.arm in ("arm3_rloo_brevity", "arm4_pkpo_brevity")
                and float(args.brevity_lambda) > 0.0
            )
            do_probe = (
                has_brevity_arm
                and args.grad_probe_every > 0
                and (
                    step == 0
                    or (step + 1) == args.total_steps
                    or ((step + 1) % args.grad_probe_every == 0)
                )
            )
            if do_probe:
                t_gp0 = time.perf_counter()
                grad_probe = trainer.probe_component_gradients(
                    rollouts,
                    all_adv_succ,
                    all_adv_brev_corr,
                    all_adv_brev_len,
                    microbatch_size=args.microbatch_size,
                )
                grad_probe["probe_s"] = round(time.perf_counter() - t_gp0, 3)

            # 4. Exact on-policy BF16 RLVR gradient step
            t_tr0 = time.perf_counter()
            train_out = trainer.step_rlvr(
                rollouts,
                all_adv_total,
                microbatch_size=args.microbatch_size,
            )
            train_s = time.perf_counter() - t_tr0

            # P0 #4: Fail-fast guard against broken vLLM processed_logprobs / 1/T scaling.
            lp_mae = train_out.get("vllm_pt_lp_mae")
            if (
                args.max_logprob_mae > 0.0
                and lp_mae is not None
                and float(lp_mae) > float(args.max_logprob_mae)
            ):
                raise RuntimeError(
                    f"vLLM-vs-PyTorch T={args.temperature} logprob parity violated at step {step}: "
                    f"mae={lp_mae:.6f} > max_logprob_mae={args.max_logprob_mae:.6f} "
                    f"(max_abs={train_out.get('vllm_pt_lp_max_abs')})"
                )

            # 5. Release PyTorch cached activation slabs before waking vLLM & syncing BF16 weights via CUDA IPC
            t_ipc0 = time.perf_counter()
            if step + 1 < args.total_steps:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                rollout_engine.sync_weights(trainer.model, trainer.policy_version)
            ipc_s = time.perf_counter() - t_ipc0

            step_wall_s = time.perf_counter() - t_step0
            nvml_stats = nvml.snapshot_and_reset()

            # 6. Collect rich per-step & per-domain diagnostics (compute CJK & rep4 once per rollout)
            think_infos = [
                compute_mode_think_answer_tokens(
                    list(r.response_ids),
                    r.response_text,
                    prompt_family=args.prompt_family,
                    think_open_tok_id=think_open_id,
                    think_close_tok_id=think_close_id,
                    tokenizer=tokenizer,
                )
                for r in rollouts
            ]
            cjk_flags = [bool(_CJK_RE.search(r.response_text)) for r in rollouts]
            rep4_vals = [float(compute_repetition_rate(r.response_ids, n=4)) for r in rollouts]
            overall_beh = _summarize_domain_step(
                rollouts,
                verifications,
                think_infos,
                g,
                cjk_flags=cjk_flags,
                rep4_vals=rep4_vals,
            )

            total_tok_adv_mass = sum(
                abs(all_adv_total[i]) * len(rollouts[i].response_ids) for i in range(len(rollouts))
            )
            by_domain_beh: dict[str, dict] = {}
            for dom in TRAIN_DOMAINS:
                d_idxs = [i for i, r in enumerate(rollouts) if r.domain_key == dom]
                if d_idxs:
                    d_summary = _summarize_domain_step(
                        [rollouts[i] for i in d_idxs],
                        [verifications[i] for i in d_idxs],
                        [think_infos[i] for i in d_idxs],
                        g,
                        cjk_flags=[cjk_flags[i] for i in d_idxs],
                        rep4_vals=[rep4_vals[i] for i in d_idxs],
                    )
                    d_gs = [gs for gs in group_stats if gs["domain_key"] == dom]
                    nd = len(d_idxs)
                    d_mass = sum(abs(all_adv_total[i]) * len(rollouts[i].response_ids) for i in d_idxs)
                    d_summary["advantages"] = {
                        "informative_succ_frac": round(
                            sum(1 for gs in d_gs if gs["informative_succ"]) / max(len(d_gs), 1), 4
                        ),
                        "informative_total_frac": round(
                            sum(1 for gs in d_gs if gs["informative_total"]) / max(len(d_gs), 1), 4
                        ),
                        "rms_succ": round(math.sqrt(sum(all_adv_succ[i] ** 2 for i in d_idxs) / nd), 6),
                        "rms_brev_corr_scaled": round(
                            math.sqrt(sum(all_adv_brev_corr[i] ** 2 for i in d_idxs) / nd), 6
                        ),
                        "rms_brev_len_scaled": round(
                            math.sqrt(sum(all_adv_brev_len[i] ** 2 for i in d_idxs) / nd), 6
                        ),
                        "rms_total": round(math.sqrt(sum(all_adv_total[i] ** 2 for i in d_idxs) / nd), 6),
                        "effective_tok_weighted_opt_share": round(
                            (d_mass / total_tok_adv_mass) if total_tok_adv_mass > 1e-12 else 0.0, 4
                        ),
                    }
                    by_domain_beh[dom] = d_summary

            n_roll = len(rollouts)
            rms_succ = math.sqrt(sum(a * a for a in all_adv_succ) / max(n_roll, 1))
            rms_brev = math.sqrt(sum(a * a for a in all_adv_brev) / max(n_roll, 1))
            rms_brev_corr = math.sqrt(sum(a * a for a in all_adv_brev_corr) / max(n_roll, 1))
            rms_brev_len = math.sqrt(sum(a * a for a in all_adv_brev_len) / max(n_roll, 1))
            rms_tot = math.sqrt(sum(a * a for a in all_adv_total) / max(n_roll, 1))
            brev_ratio = (rms_brev / rms_succ) if rms_succ > 1e-12 else (None if rms_brev > 1e-12 else 0.0)
            inf_succ_frac = sum(1 for gs in group_stats if gs["informative_succ"]) / max(len(group_stats), 1)
            inf_tot_frac = sum(1 for gs in group_stats if gs["informative_total"]) / max(len(group_stats), 1)

            total_correct_n = sum(int(gs["group_correct"]) for gs in group_stats)
            total_correct_neg_n = sum(int(gs["n_correct_neg_total_adv"]) for gs in group_stats)
            easy_gs = [gs for gs in group_stats if int(gs["group_correct"]) >= 5]
            easy_correct_n = sum(int(gs["group_correct"]) for gs in easy_gs)
            easy_correct_neg_n = sum(int(gs["n_correct_neg_total_adv"]) for gs in easy_gs)
            active_gs = [gs for gs in group_stats if gs["informative_total"]]
            active_group_correct_mean = (
                sum(int(gs["group_correct"]) for gs in active_gs) / float(len(active_gs))
                if active_gs
                else None
            )

            total_resp_toks = int(train_out["total_response_tokens"])
            rec = {
                "step": step,
                "completed_steps": step + 1,
                "epoch": epoch,
                "arm": args.arm,
                "seed": args.seed,
                "brevity_lambda": args.brevity_lambda,
                "pkpo_k": args.pkpo_k if args.arm in ("arm2_pkpo", "arm4_pkpo_brevity") else 1,
                "overall": overall_beh,
                "by_domain": by_domain_beh,
                "advantages": {
                    "rms_succ": round(rms_succ, 6),
                    "rms_brev_scaled": round(rms_brev, 6),
                    "rms_brev_corr_scaled": round(rms_brev_corr, 6),
                    "rms_brev_len_scaled": round(rms_brev_len, 6),
                    "rms_total": round(rms_tot, 6),
                    "brev_to_succ_rms_ratio": round(brev_ratio, 6) if brev_ratio is not None else None,
                    "frac_correct_neg_total_adv": (
                        round(total_correct_neg_n / float(total_correct_n), 4) if total_correct_n > 0 else None
                    ),
                    "frac_correct_neg_total_adv_easy_ge5": (
                        round(easy_correct_neg_n / float(easy_correct_n), 4) if easy_correct_n > 0 else None
                    ),
                    "informative_succ_group_frac": round(inf_succ_frac, 4),
                    "informative_total_group_frac": round(inf_tot_frac, 4),
                    "active_group_correct_mean": (
                        round(active_group_correct_mean, 4) if active_group_correct_mean is not None else None
                    ),
                    "group_correct_counts": [int(gs["group_correct"]) for gs in group_stats],
                },
                "trainer": train_out,
                "grad_probe": grad_probe,
                "timing": {
                    "rollout_s": round(rollout_s, 3),
                    "verify_s": round(verify_s, 3),
                    "train_s": round(train_s, 3),
                    "ipc_sync_s": round(ipc_s, 3),
                    "step_wall_s": round(step_wall_s, 3),
                    "rollout_tok_per_s": round(total_resp_toks / max(rollout_s, 1e-6), 1),
                    "end_to_end_tok_per_s": round(total_resp_toks / max(step_wall_s, 1e-6), 1),
                },
                "gpu": nvml_stats,
            }
            append_jsonl(metrics_path, [rec])
            last_metrics = rec

            # Compact per-rollout audit rows (no full raw text bloat unless --save-rollout-text)
            rollout_rows: list[dict] = []
            for i, (r, v, ti) in enumerate(zip(rollouts, verifications, think_infos, strict=True)):
                it = batch_items[r.group_index]
                row_d = {
                    "step": step,
                    "canon_id": r.problem_id,
                    "domain_key": r.domain_key,
                    "difficulty_stratum": it.get("difficulty_stratum"),
                    "group_index": r.group_index,
                    "rollout_index": r.rollout_index,
                    "seed": r.seed,
                    "prompt_tokens": len(r.prompt_ids),
                    "response_tokens": len(r.response_ids),
                    "think_tokens": ti["think_tokens"],
                    "answer_tokens": ti["answer_tokens"],
                    "has_end_think": ti["has_end_think"],
                    "finish_reason": r.finish_reason,
                    "correct": v["correct"],
                    "reward": v["reward"],
                    "parser_status": v["parser_status"],
                    "brev_bonus": round(all_brev_bonus[i], 6),
                    "adv_succ": round(all_adv_succ[i], 6),
                    "adv_brev_scaled": round(all_adv_brev[i], 6),
                    "adv_brev_corr_scaled": round(all_adv_brev_corr[i], 6),
                    "adv_brev_len_scaled": round(all_adv_brev_len[i], 6),
                    "adv_total": round(all_adv_total[i], 6),
                    "has_cjk": cjk_flags[i],
                    "rep4": round(rep4_vals[i], 5),
                }
                if args.save_rollout_text:
                    row_d["response_text"] = r.response_text
                rollout_rows.append(row_d)
            append_jsonl(rollouts_path, rollout_rows)

            completed = step + 1
            act_ent = train_out["active_mean_entropy_T"]
            print(
                f"[RLVR {args.arm} s={args.seed}] step {completed}/{args.total_steps} | "
                f"p@1={overall_beh['pass_at_1']:.3f} tok={overall_beh['length']['mean']:.0f} "
                f"trunc={overall_beh['trunc_rate']:.2f} cjk={overall_beh['cjk_rate']:.3f} | "
                f"H_T_act={act_ent if act_ent is not None else -1:.3f} "
                f"lp_mae={lp_mae if lp_mae is not None else -1:.4f} "
                f"gnorm={train_out['pre_clip_gradient_norm']:.3f} "
                f"rms_s/bc/bl={rms_succ:.3f}/{rms_brev_corr:.3f}/{rms_brev_len:.3f} | wall={step_wall_s:.1f}s",
                flush=True,
            )

            # 7. Atomic preemption checkpoint & 25/50/75/100% lightweight HF milestones
            extra_state = {
                "arm": args.arm,
                "seed": args.seed,
                "manifest_sha256": manifest_sha,
            }
            if completed in milestones:
                ms_name = milestones[completed]
                # Keep ~21.3 GB optimizer state strictly in checkpoints/latest; milestones store HF weights only.
                trainer.save_checkpoint(
                    ckpt_root / ms_name,
                    step=completed,
                    extra_state=extra_state,
                    tokenizer_to_save=tokenizer,
                    save_optimizer_state=False,
                )
                print(f"[RLVR] Saved {ms_name} at step {completed}", flush=True)

            if args.save_every > 0 and (completed % args.save_every == 0 or completed == args.total_steps):
                trainer.save_checkpoint(
                    latest_ckpt,
                    step=completed,
                    extra_state=extra_state,
                    tokenizer_to_save=tokenizer,
                    save_optimizer_state=True,
                )
    finally:
        verifier_pool.close()
        nvml.close()
        rollout_engine.close()

    summary = {
        "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arm": args.arm,
        "seed": args.seed,
        "total_steps": args.total_steps,
        "final_policy_version": trainer.policy_version,
        "last_step_metrics": last_metrics,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Standalone 4-arm strictly on-policy RLVR trainer.")
    p.add_argument("--arm", type=str, required=True, choices=list(RLVR_ARMS))
    p.add_argument("--model-path", type=str, required=True)
    p.add_argument("--manifest-path", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--prompt-family", type=str, default="deepseek_r1")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--total-steps", type=int, default=200)
    p.add_argument("--prompts-per-step", type=int, default=9)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--pkpo-k", type=int, default=4)
    p.add_argument("--brevity-lambda", type=float, default=0.0)
    p.add_argument("--temperature", type=float, default=0.80)
    p.add_argument("--max-prompt-tokens", type=int, default=4096)
    p.add_argument("--max-new-tokens", type=int, default=12288)
    p.add_argument("--length-norm-constant", type=float, default=4096.0)
    p.add_argument("--learning-rate", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.999)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--microbatch-size", type=int, default=1)
    p.add_argument("--logit-chunk-size", type=int, default=2048)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--gc-threshold-tokens", type=int, default=9216)
    p.add_argument("--compile-loss", action="store_true", default=True)
    p.add_argument("--no-compile-loss", action="store_false", dest="compile_loss")
    p.add_argument("--attn-implementation", type=str, default="sdpa")
    p.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.55)
    p.add_argument("--vllm-max-num-seqs", type=int, default=72)
    p.add_argument("--vllm-max-num-batched-tokens", type=int, default=16384)
    p.add_argument("--vllm-attention-backend", type=str, default="FLASHINFER")
    p.add_argument("--speculative-ngram-tokens", type=int, default=0)
    p.add_argument("--ngram-prompt-lookup-min", type=int, default=2)
    p.add_argument("--ngram-prompt-lookup-max", type=int, default=4)
    p.add_argument("--vllm-enforce-eager", action="store_true", default=False)
    p.add_argument("--no-vllm-enforce-eager", action="store_false", dest="vllm_enforce_eager")
    p.add_argument("--max-logprob-mae", type=float, default=0.05)
    p.add_argument("--grad-probe-every", type=int, default=25)
    p.add_argument("--coding-workers", type=int, default=16)
    p.add_argument("--math-timeout-seconds", type=int, default=10)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save-rollout-text", action="store_true")
    p.add_argument("--allow-unbalanced-batch", action="store_true")
    return p


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_rlvr_training(args)


if __name__ == "__main__":
    main()
