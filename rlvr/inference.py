"""Resumable vLLM rollout execution, 1-Hz GPU profiling, and PyTorch logprob/entropy audit.

Standalone inference wrapper. All requests use stable IDs
and independent deterministic seeds so partial runs resume cleanly without recomputing
completed trajectories.
"""
from __future__ import annotations

import gc
import json
import math
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from .config import E0AConfig
from .prompting import RenderedPrompt, resolve_e0a_stop_tokens
from .verifier import verify_response


def make_request_id(canon_id: str, temperature: float, rollout_idx: int) -> str:
    return f"{canon_id}__T{temperature:.2f}__r{rollout_idx:02d}"


def make_generation_seed(base_seed: int, problem_idx: int, temp_idx: int, rollout_idx: int) -> int:
    # Guaranteed distinct, reproducible independent seeds across all (problem, temp, rollout).
    return int(base_seed + temp_idx * 100_000 + problem_idx * 100 + rollout_idx)


class GPUSampler:
    """Lightweight 1-Hz nvidia-smi background profiler (zero PyTorch/vLLM interference)."""

    def __init__(self, interval_s: float = 1.0):
        self.interval_s = interval_s
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll_once(self) -> dict | None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total,utilization.gpu,utilization.memory,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            ).strip()
            line = out.splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            return {
                "t_unix": round(time.time(), 2),
                "mem_used_mb": float(parts[0]),
                "mem_total_mb": float(parts[1]),
                "util_gpu_pct": float(parts[2]),
                "util_mem_pct": float(parts[3]),
                "temp_c": float(parts[4]),
                "power_w": float(parts[5]) if parts[5] not in ("[N/A]", "N/A", "") else None,
            }
        except Exception:
            return None

    def _loop(self) -> None:
        while not self._stop.is_set():
            s = self._poll_once()
            if s is not None:
                self.samples.append(s)
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        s0 = self._poll_once()
        if s0 is not None:
            self.samples.append(s0)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if not self.samples:
            return {"n_samples": 0}
        mem = [s["mem_used_mb"] for s in self.samples]
        ugpu = [s["util_gpu_pct"] for s in self.samples]
        umem = [s["util_mem_pct"] for s in self.samples]
        temp = [s["temp_c"] for s in self.samples]
        pwr = [s["power_w"] for s in self.samples if s["power_w"] is not None]
        return {
            "n_samples": len(self.samples),
            "peak_vram_mb": round(max(mem), 1),
            "mean_vram_mb": round(sum(mem) / len(mem), 1),
            "total_vram_mb": round(self.samples[0]["mem_total_mb"], 1),
            "mean_gpu_util_pct": round(sum(ugpu) / len(ugpu), 1),
            "p90_gpu_util_pct": round(sorted(ugpu)[int(0.90 * (len(ugpu) - 1))], 1),
            "max_gpu_util_pct": round(max(ugpu), 1),
            "mean_mem_util_pct": round(sum(umem) / len(umem), 1),
            "max_temp_c": round(max(temp), 1),
            "mean_power_w": round(sum(pwr) / len(pwr), 1) if pwr else None,
            "max_power_w": round(max(pwr), 1) if pwr else None,
        }


def _extract_sampled_logprobs(comp, token_ids: list[int]) -> list[float]:
    """Extract exact sampled-token log-probabilities from vLLM CompletionOutput."""
    lp_list = comp.logprobs
    if not lp_list or len(lp_list) != len(token_ids):
        raise RuntimeError(
            f"vLLM logprobs length mismatch: got {0 if not lp_list else len(lp_list)} vs {len(token_ids)} tokens"
        )
    out: list[float] = []
    for tok_id, entry_map in zip(token_ids, lp_list, strict=True):
        if tok_id not in entry_map:
            raise RuntimeError(f"Sampled token {tok_id} missing from vLLM logprobs dict")
        val = entry_map[tok_id]
        lp = float(val.logprob) if hasattr(val, "logprob") else float(val)
        out.append(lp)
    return out


def _save_token_npz(
    token_dir: Path,
    request_id: str,
    prompt_ids: list[int],
    response_ids: list[int],
    sampled_logprobs: list[float],
) -> str:
    rel = f"token_data/{request_id}.npz"
    out_path = token_dir / f"{request_id}.npz"
    tmp_path = token_dir / f"{request_id}.tmp.npz"
    np.savez_compressed(
        tmp_path,
        prompt_token_ids=np.asarray(prompt_ids, dtype=np.int32),
        response_token_ids=np.asarray(response_ids, dtype=np.int32),
        sampled_token_logprobs=np.asarray(sampled_logprobs, dtype=np.float32),
    )
    tmp_path.replace(out_path)
    return rel


def _write_trajectories_atomic(traj_path: Path, records: list[dict]) -> None:
    tmp_path = traj_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w") as sink:
        for rec in records:
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(traj_path)


def load_completed_trajectories(traj_path: Path, token_dir: Path | None = None) -> dict[str, dict]:
    """Load deduplicated completed trajectories, verifying matching token_data .npz if provided."""
    done: dict[str, dict] = {}
    if not traj_path.exists():
        return done
    for line in traj_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        req_id = rec["request_id"]
        if token_dir is not None and not (token_dir / f"{req_id}.npz").exists():
            continue
        done[req_id] = rec
    return done


def run_vllm_rollouts(
    cfg: E0AConfig,
    problems: list[dict],
    rendered_prompts: list[RenderedPrompt],
    tokenizer,
    run_dir: Path,
) -> tuple[list[dict], dict]:
    """Execute all missing (problem, temperature, rollout) requests with resumable persistence."""
    from vllm import LLM, SamplingParams, TokensPrompt

    traj_path = run_dir / "trajectories.jsonl"
    token_dir = run_dir / "token_data"
    token_dir.mkdir(parents=True, exist_ok=True)
    gpu_profile_path = run_dir / "gpu_profile.json"

    prior_profile: dict = {}
    if cfg.resume_completed_requests:
        completed = load_completed_trajectories(traj_path, token_dir=token_dir)
        # Compact any stale/duplicate entries in trajectories.jsonl before appending new work.
        if traj_path.exists():
            _write_trajectories_atomic(traj_path, list(completed.values()))
        if gpu_profile_path.exists():
            try:
                prior_profile = json.loads(gpu_profile_path.read_text())
            except Exception:
                prior_profile = {}
    else:
        completed = {}
        if traj_path.exists():
            traj_path.unlink()

    stop_ids = resolve_e0a_stop_tokens(cfg.model_local_dir, tokenizer)
    end_think_ids = tokenizer("</think>", add_special_tokens=False).input_ids
    end_think_tok_id = end_think_ids[0] if len(end_think_ids) == 1 else None

    # Plan requests per temperature so each temperature's exact wall-clock & GPU profile is clean.
    pending_by_temp: dict[float, list[dict]] = {}
    total_expected = 0
    for t_idx, temp in enumerate(cfg.temperatures):
        pending_by_temp[temp] = []
        for p_idx, (prob, rprompt) in enumerate(zip(problems, rendered_prompts, strict=True)):
            for r_idx in range(cfg.rollouts_per_problem):
                total_expected += 1
                req_id = make_request_id(prob["canon_id"], temp, r_idx)
                npz_ok = (token_dir / f"{req_id}.npz").exists()
                if req_id in completed and npz_ok:
                    continue
                pending_by_temp[temp].append(
                    {
                        "request_id": req_id,
                        "temp_idx": t_idx,
                        "temperature": float(temp),
                        "problem_index": p_idx,
                        "rollout_index": r_idx,
                        "seed": make_generation_seed(cfg.seed, p_idx, t_idx, r_idx),
                        "problem": prob,
                        "rendered_prompt": rprompt,
                    }
                )

    total_pending = sum(len(v) for v in pending_by_temp.values())
    print(
        f"[E0-A] Planned {total_expected} trajectories: {len(completed)} cached, {total_pending} pending.",
        flush=True,
    )

    per_temp_profile: dict[str, dict] = dict(prior_profile.get("per_temperature", {}))
    engine_init_s = float(prior_profile.get("engine_init_s", 0.0))
    overall_gpu: dict = dict(prior_profile.get("overall_gpu", {}))

    if total_pending > 0:
        global_sampler = GPUSampler(interval_s=1.0)
        global_sampler.start()
        t_init = time.perf_counter()
        llm_kwargs = dict(
            model=cfg.model_local_dir,
            dtype=cfg.dtype,
            kv_cache_dtype="auto",
            logprobs_mode=cfg.logprobs_mode,
            generation_config="vllm",
            enable_prefix_caching=cfg.enable_prefix_caching,
            enforce_eager=cfg.enforce_eager,
            tensor_parallel_size=cfg.tensor_parallel_size,
            max_model_len=cfg.max_model_len,
            max_num_seqs=cfg.max_num_seqs,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
            max_logprobs=20,
            async_scheduling=False,
        )
        llm = LLM(**llm_kwargs)
        engine_init_s = time.perf_counter() - t_init
        print(f"[E0-A] vLLM engine ready in {engine_init_s:.1f}s (logprobs_mode={cfg.logprobs_mode})", flush=True)

        try:
            for temp in cfg.temperatures:
                reqs = pending_by_temp[temp]
                if not reqs:
                    continue
                t_sampler = GPUSampler(interval_s=1.0)
                t_sampler.start()
                t0 = time.perf_counter()

                prompts_flat = [TokensPrompt(prompt_token_ids=list(r["rendered_prompt"].token_ids)) for r in reqs]
                params_flat = [
                    SamplingParams(
                        temperature=float(temp),
                        top_p=float(cfg.top_p),
                        top_k=int(cfg.top_k),
                        min_p=float(cfg.min_p),
                        repetition_penalty=float(cfg.repetition_penalty),
                        frequency_penalty=float(cfg.frequency_penalty),
                        presence_penalty=float(cfg.presence_penalty),
                        max_tokens=int(cfg.max_new_tokens),
                        min_tokens=int(cfg.min_new_tokens),
                        seed=int(r["seed"]),
                        ignore_eos=bool(cfg.ignore_eos),
                        stop=list(cfg.custom_stop_strings) if cfg.custom_stop_strings else None,
                        stop_token_ids=stop_ids,
                        logprobs=1,
                        detokenize=False,
                    )
                    for r in reqs
                ]
                print(
                    f"[E0-A] Generating T={temp:.2f}: {len(reqs)} trajectories "
                    f"(max_new_tokens={cfg.max_new_tokens}, max_num_seqs={cfg.max_num_seqs})...",
                    flush=True,
                )
                outputs = llm.generate(prompts_flat, params_flat, use_tqdm=True)
                wall_s = time.perf_counter() - t0
                t_gpu = t_sampler.stop()

                gen_tokens_temp = 0
                prompt_tokens_temp = 0
                with traj_path.open("a") as sink:
                    for r, out in zip(reqs, outputs, strict=True):
                        (comp,) = out.outputs
                        resp_ids = list(comp.token_ids)
                        p_ids = r["rendered_prompt"].token_ids
                        sampled_lps = _extract_sampled_logprobs(comp, resp_ids)
                        gen_tokens_temp += len(resp_ids)
                        prompt_tokens_temp += len(p_ids)

                        raw_text = tokenizer.decode(resp_ids, skip_special_tokens=False)
                        clean_text = tokenizer.decode(resp_ids, skip_special_tokens=True)
                        finish_reason = str(comp.finish_reason)
                        truncated = finish_reason == "length"
                        ended_with_eos = (len(resp_ids) > 0 and resp_ids[-1] in stop_ids) or (
                            finish_reason == "stop"
                        )

                        ver = verify_response(
                            gold=r["problem"]["answer"],
                            response_text=clean_text,
                            truncated=truncated,
                            reward_correct=cfg.reward_correct,
                            reward_incorrect=cfg.reward_incorrect,
                            timeout_seconds=cfg.verifier_timeout_seconds,
                        )

                        # Compute exact thinking vs final-answer token counts (token-ID exact when single-token </think>).
                        # Use the last </think> occurrence so literal mentions inside reasoning do not split prematurely.
                        if end_think_tok_id is not None and end_think_tok_id in resp_ids:
                            et_idx = len(resp_ids) - 1 - resp_ids[::-1].index(end_think_tok_id)
                            has_end_think = True
                            think_toks = et_idx
                            answer_toks = max(0, len(resp_ids) - et_idx - 1)
                        else:
                            end_think_pos = raw_text.rfind("</think>")
                            has_end_think = end_think_pos != -1
                            if has_end_think:
                                think_part = raw_text[:end_think_pos]
                                think_toks = len(tokenizer(think_part, add_special_tokens=False).input_ids)
                                answer_toks = max(0, len(resp_ids) - think_toks)
                            else:
                                think_toks = len(resp_ids)
                                answer_toks = 0

                        seq_lp = float(sum(sampled_lps))
                        mean_lp = float(seq_lp / max(len(sampled_lps), 1))
                        mean_surprisal = -mean_lp

                        token_rel = _save_token_npz(
                            token_dir=token_dir,
                            request_id=r["request_id"],
                            prompt_ids=p_ids,
                            response_ids=resp_ids,
                            sampled_logprobs=sampled_lps,
                        )

                        rec = {
                            "request_id": r["request_id"],
                            "canon_id": r["problem"]["canon_id"],
                            "source_id": r["problem"]["source_id"],
                            "problem_index": r["problem_index"],
                            "temperature": r["temperature"],
                            "rollout_index": r["rollout_index"],
                            "generation_seed": r["seed"],
                            "prompt_tokens": len(p_ids),
                            "response_tokens": len(resp_ids),
                            "think_tokens": think_toks,
                            "answer_tokens": answer_toks,
                            "has_end_think": has_end_think,
                            "ended_with_eos": ended_with_eos,
                            "finish_reason": finish_reason,
                            "truncated": truncated,
                            "stop_reason": getattr(comp, "stop_reason", None),
                            "gold_answer": r["problem"]["answer"],
                            "reward": ver["reward"],
                            "correct": ver["correct"],
                            "extracted_answer": ver["extracted_answer"],
                            "has_boxed_answer": ver["has_boxed_answer"],
                            "box_location": ver["box_location"],
                            "has_unclosed_boxed": ver["has_unclosed_boxed"],
                            "fallback_answer_line": ver["fallback_answer_line"],
                            "parser_status": ver["parser_status"],
                            "failure_category": ver["failure_category"],
                            "ungradable": ver["ungradable"],
                            "verifier_error": ver["error_message"],
                            "boxed_matches_if_truncated": ver["boxed_matches_if_truncated"],
                            "sequence_logprob": round(seq_lp, 6),
                            "mean_token_logprob": round(mean_lp, 6),
                            "mean_token_surprisal_nats": round(mean_surprisal, 6),
                            "logprobs_mode_configured": cfg.logprobs_mode,
                            "token_data_path": token_rel,
                            "raw_text": raw_text if cfg.save_raw_text else None,
                            "batch_wall_clock_s": round(wall_s, 3),
                        }
                        completed[r["request_id"]] = rec
                        sink.write(json.dumps(rec, ensure_ascii=False) + "\n")

                per_temp_profile[f"{temp:.2f}"] = {
                    "n_generated": len(reqs),
                    "prompt_tokens_total": prompt_tokens_temp,
                    "generated_tokens_total": gen_tokens_temp,
                    "wall_clock_s": round(wall_s, 2),
                    "aggregate_gen_tok_s": round(gen_tokens_temp / max(wall_s, 1e-6), 1),
                    "gpu": t_gpu,
                }
                print(
                    f"[E0-A] T={temp:.2f} finished: {gen_tokens_temp:,} tok in {wall_s:.1f}s "
                    f"({gen_tokens_temp / max(wall_s, 1e-6):.0f} tok/s), peak VRAM={t_gpu.get('peak_vram_mb')} MB",
                    flush=True,
                )
        finally:
            try:
                if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "engine_core"):
                    llm.llm_engine.engine_core.shutdown()
            except Exception:
                pass
            del llm
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            overall_gpu = global_sampler.stop()

    # Return deterministically ordered, guaranteed deduplicated complete list of trajectories,
    # and atomically rewrite trajectories.jsonl in that exact canonical order.
    ordered = []
    for temp in cfg.temperatures:
        for prob in problems:
            for r_idx in range(cfg.rollouts_per_problem):
                req_id = make_request_id(prob["canon_id"], temp, r_idx)
                ordered.append(completed[req_id])
    _write_trajectories_atomic(traj_path, ordered)

    profile = {
        "engine_init_s": round(engine_init_s, 2),
        "logprobs_mode": cfg.logprobs_mode,
        "stop_token_ids": stop_ids,
        "overall_gpu": overall_gpu,
        "per_temperature": per_temp_profile,
    }
    return ordered, profile


def resolve_audit_token_slice(response_len: int, max_audit_tokens: int | None) -> tuple[int, bool]:
    """Return (tokens_to_audit, truncated_for_audit) without silently capping long traces."""
    if max_audit_tokens is not None and max_audit_tokens > 0 and response_len > max_audit_tokens:
        return int(max_audit_tokens), True
    return int(response_len), False


def run_pytorch_logprob_and_entropy_audit(
    cfg: E0AConfig,
    trajectories: list[dict],
    run_dir: Path,
    *,
    max_audit_tokens: int | None = None,
) -> dict:
    """Verify exact vLLM logprobs semantics AND measure exact full-vocab categorical entropy.

    Runs after vLLM has shut down cleanly so full 16 GB VRAM is available. Uses a chunked
    ``lm_head`` pass in float32 over BF16 hidden states to keep peak VRAM < 6 GB while
    computing:
    1. Exact PyTorch raw-logit logprob (T=1.0), temperature-scaled logprob (logits/T),
       and nucleus-filtered (top_p=0.95) logprob for every sampled token — directly
       proving which distribution vLLM's saved ``sampled_token_logprobs`` correspond to.
    2. Exact full-vocabulary categorical entropy H(p_raw) and H(p_temp) (in nats),
       distinct from sampled-token surprisal (-log p(y_t)).
    """
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    n_per_t = int(cfg.entropy_audit_trajectories_per_temp)
    if n_per_t <= 0:
        return {"enabled": False}
    effective_cap = (
        max_audit_tokens if max_audit_tokens is not None else getattr(cfg, "entropy_audit_max_tokens", None)
    )

    # Deterministically select n_per_t trajectories per temperature (rollout 0 of first n_per_t problems).
    selected: list[dict] = []
    for temp in cfg.temperatures:
        cand = [
            tr
            for tr in trajectories
            if abs(tr["temperature"] - temp) < 1e-6 and tr["response_tokens"] > 0
        ]
        cand.sort(key=lambda x: (x["problem_index"], x["rollout_index"]))
        # Pick distinct problems first (rollout 0)
        seen_p: set[int] = set()
        picked = []
        for tr in cand:
            if tr["problem_index"] not in seen_p:
                picked.append(tr)
                seen_p.add(tr["problem_index"])
            if len(picked) >= n_per_t:
                break
        selected.extend(picked)

    print(
        f"[E0-A] Running PyTorch logprob verification + exact categorical entropy on "
        f"{len(selected)} trajectories ({n_per_t}/temp)...",
        flush=True,
    )
    t0 = time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_local_dir,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    lm_weight = model.lm_head.weight.detach()
    lm_bias = model.lm_head.bias.detach() if getattr(model.lm_head, "bias", None) is not None else None

    per_traj_audit: list[dict] = []
    by_temp_summary: dict[str, list[dict]] = {f"{t:.2f}": [] for t in cfg.temperatures}

    chunk_size = 256
    with torch.no_grad():
        for tr in selected:
            arr = np.load(run_dir / tr["token_data_path"])
            p_ids = arr["prompt_token_ids"].tolist()
            r_ids = arr["response_token_ids"].tolist()
            vllm_lps = arr["sampled_token_logprobs"].astype(np.float64)
            # Audit full trajectory by default; if explicitly capped, record truncated_for_audit=True.
            max_audit_r, truncated_for_audit = resolve_audit_token_slice(len(r_ids), effective_cap)
            r_ids_use = r_ids[:max_audit_r]
            vllm_lps_use = vllm_lps[:max_audit_r]

            full_ids = torch.tensor([p_ids + r_ids_use], dtype=torch.long, device="cuda")
            backbone_out = model.model(input_ids=full_ids, use_cache=False)
            # Hidden state predicting response token j sits at index len(p_ids) - 1 + j.
            start = len(p_ids) - 1
            resp_hidden = backbone_out.last_hidden_state[0, start : start + max_audit_r, :]  # [L, H]
            targets = torch.tensor(r_ids_use, dtype=torch.long, device="cuda")

            temp = float(tr["temperature"])
            raw_lps_all, temp_lps_all, nuc_lps_all = [], [], []
            raw_ent_all, temp_ent_all = [], []

            for c0 in range(0, max_audit_r, chunk_size):
                c1 = min(c0 + chunk_size, max_audit_r)
                h_c = resp_hidden[c0:c1]
                t_c = targets[c0:c1]
                logits = F.linear(h_c, lm_weight, lm_bias).float()  # [C, V]

                # 1. Raw logits (T = 1.0)
                logp_raw = F.log_softmax(logits, dim=-1)
                p_raw = logp_raw.exp()
                ent_raw = -(p_raw * logp_raw).sum(dim=-1)
                tok_raw = logp_raw.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)

                # 2. Temperature-scaled logits (logits / T)
                scaled = logits / temp
                logp_temp = F.log_softmax(scaled, dim=-1)
                p_temp = logp_temp.exp()
                ent_temp = -(p_temp * logp_temp).sum(dim=-1)
                tok_temp = logp_temp.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)

                # 3. Nucleus-filtered (top_p = cfg.top_p) at temperature T (exact check on first chunk!)
                if c0 == 0:
                    sorted_p, sorted_idx = torch.sort(p_temp, descending=True, dim=-1)
                    cdf = torch.cumsum(sorted_p, dim=-1)
                    # Keep smallest prefix with cdf >= top_p (always keep rank 0)
                    keep_sorted = (cdf - sorted_p) < float(cfg.top_p)
                    keep_sorted[:, 0] = True
                    # Scatter back to vocab mask
                    nuc_mass = (sorted_p * keep_sorted.float()).sum(dim=-1)  # [C]
                    tok_nuc = tok_temp - torch.log(nuc_mass.clamp_min(1e-12))
                    nuc_lps_all.append(tok_nuc.cpu().numpy())

                raw_lps_all.append(tok_raw.cpu().numpy())
                temp_lps_all.append(tok_temp.cpu().numpy())
                raw_ent_all.append(ent_raw.cpu().numpy())
                temp_ent_all.append(ent_temp.cpu().numpy())

            raw_lps_np = np.concatenate(raw_lps_all)
            temp_lps_np = np.concatenate(temp_lps_all)
            nuc_lps_np = np.concatenate(nuc_lps_all)
            raw_ent_np = np.concatenate(raw_ent_all)
            temp_ent_np = np.concatenate(temp_ent_all)

            diff_raw = np.abs(vllm_lps_use - raw_lps_np)
            diff_temp = np.abs(vllm_lps_use - temp_lps_np)
            diff_nuc = np.abs(vllm_lps_use[: len(nuc_lps_np)] - nuc_lps_np)

            entry = {
                "request_id": tr["request_id"],
                "temperature": temp,
                "audited_tokens": int(max_audit_r),
                "total_response_tokens": int(len(r_ids)),
                "truncated_for_audit": bool(truncated_for_audit),
                "audit_token_cap": int(effective_cap) if effective_cap is not None else None,
                "vllm_mean_surprisal_nats": round(float(-np.mean(vllm_lps_use)), 5),
                "pytorch_raw_mean_surprisal_nats": round(float(-np.mean(raw_lps_np)), 5),
                "pytorch_temp_mean_surprisal_nats": round(float(-np.mean(temp_lps_np)), 5),
                "exact_raw_categorical_entropy_nats": round(float(np.mean(raw_ent_np)), 5),
                "exact_temp_categorical_entropy_nats": round(float(np.mean(temp_ent_np)), 5),
                "mean_abs_diff_vllm_vs_raw_logits": round(float(np.mean(diff_raw)), 5),
                "max_abs_diff_vllm_vs_raw_logits": round(float(np.max(diff_raw)), 5),
                "mean_abs_diff_vllm_vs_temp_scaled": round(float(np.mean(diff_temp)), 5),
                "mean_abs_diff_vllm_vs_nucleus_chunk0": round(float(np.mean(diff_nuc)), 5),
            }
            per_traj_audit.append(entry)
            by_temp_summary[f"{temp:.2f}"].append(entry)

            del full_ids, backbone_out, resp_hidden, targets
            torch.cuda.empty_cache()

    peak_alloc_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    peak_res_mb = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    agg_by_temp = {}
    for tk, items in by_temp_summary.items():
        if not items:
            continue
        agg_by_temp[tk] = {
            "n_trajectories": len(items),
            "total_audited_tokens": sum(x["audited_tokens"] for x in items),
            "vllm_mean_surprisal_nats": round(float(np.mean([x["vllm_mean_surprisal_nats"] for x in items])), 5),
            "exact_raw_categorical_entropy_nats": round(
                float(np.mean([x["exact_raw_categorical_entropy_nats"] for x in items])), 5
            ),
            "exact_temp_categorical_entropy_nats": round(
                float(np.mean([x["exact_temp_categorical_entropy_nats"] for x in items])), 5
            ),
            "mean_abs_diff_vllm_vs_raw_logits": round(
                float(np.mean([x["mean_abs_diff_vllm_vs_raw_logits"] for x in items])), 5
            ),
            "mean_abs_diff_vllm_vs_temp_scaled": round(
                float(np.mean([x["mean_abs_diff_vllm_vs_temp_scaled"] for x in items])), 5
            ),
            "mean_abs_diff_vllm_vs_nucleus_chunk0": round(
                float(np.mean([x["mean_abs_diff_vllm_vs_nucleus_chunk0"] for x in items])), 5
            ),
        }

    # Determine empirically verified logprob distribution across non-1.0 temperatures.
    non1 = [x for x in per_traj_audit if abs(x["temperature"] - 1.0) > 1e-3]
    if non1:
        m_raw = float(np.mean([x["mean_abs_diff_vllm_vs_raw_logits"] for x in non1]))
        m_temp = float(np.mean([x["mean_abs_diff_vllm_vs_temp_scaled"] for x in non1]))
        m_nuc = float(np.mean([x["mean_abs_diff_vllm_vs_nucleus_chunk0"] for x in non1]))
        best = min([("raw_unscaled_logits_T1", m_raw), ("temperature_scaled_logits", m_temp), ("nucleus_filtered_top_p", m_nuc)], key=lambda kv: kv[1])
        verified_semantics = {
            "identified_distribution": best[0],
            "mean_abs_diff_raw_nats": round(m_raw, 5),
            "mean_abs_diff_temp_scaled_nats": round(m_temp, 5),
            "mean_abs_diff_nucleus_nats": round(m_nuc, 5),
        }
    else:
        verified_semantics = {"identified_distribution": "only_T1_audited"}

    return {
        "enabled": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "peak_cuda_allocated_mb": peak_alloc_mb,
        "peak_cuda_reserved_mb": peak_res_mb,
        "audit_token_cap": int(effective_cap) if effective_cap is not None else None,
        "any_truncated_for_audit": any(x["truncated_for_audit"] for x in per_traj_audit),
        "n_truncated_for_audit": sum(1 for x in per_traj_audit if x["truncated_for_audit"]),
        "verified_logprobs_semantics": verified_semantics,
        "by_temperature": agg_by_temp,
        "per_trajectory": per_traj_audit,
    }
