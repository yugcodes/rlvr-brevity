"""Standalone strictly on-policy BF16 RLVR trainer (standalone BF16 on-policy RLVR).

Implements exact temperature-scaled REINFORCE with fixed-constant Dr. GRPO token
normalization:
    L(theta) = -(1 / (N_rollouts * L_norm)) * sum_{i=1}^{N} A_i * sum_{t=1}^{L_i} log pi_theta^{(T)}(y_{i,t} | x_i, y_{i,<t})
where:
  - pi_theta^{(T)}(. | context) = softmax(logits / T) matches exact on-policy vLLM
    sampling at temperature T (with top_p=1.0, top_k=-1, min_p=0.0).
  - L_norm is a fixed constant (e.g., 4096) — NOT per-sequence 1/L_i — eliminating
    GRPO's artificial length-inflation bias.
  - Chunked LM-head backward projects response tokens in bounded slices so peak VRAM
    stays small even at 12,288-token trajectories (works identically for tied and
    untied embeddings / lm_head).
  - Computes exact categorical entropy H(pi_theta^{(T)}) and exact vLLM-vs-PyTorch
    log-probability drift during the same chunked pass at zero extra LM-head FLOPs.
"""
from __future__ import annotations

import math
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from rlvr._utils.loss import stable_log_softmax


@dataclass(frozen=True)
class RlvrRollout:
    problem_id: str
    domain_key: str
    group_index: int
    rollout_index: int
    prompt_ids: tuple[int, ...]
    response_ids: tuple[int, ...]
    response_text: str
    finish_reason: str
    policy_version: int
    seed: int
    vllm_logprobs: tuple[float, ...] | None = None

    @property
    def token_ids(self) -> tuple[int, ...]:
        return self.prompt_ids + self.response_ids


def build_response_batch(
    rollouts: Sequence[RlvrRollout],
    pad_id: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return right-padded input_ids, attention_mask, and next-token response_mask."""
    width = max(len(r.token_ids) for r in rollouts)
    input_ids = torch.full((len(rollouts), width), int(pad_id), dtype=torch.long, device=device)
    attention = torch.zeros_like(input_ids, dtype=torch.bool)
    response = torch.zeros_like(input_ids[:, :-1], dtype=torch.bool)
    for row, r in enumerate(rollouts):
        end = len(r.token_ids)
        input_ids[row, :end] = torch.tensor(r.token_ids, dtype=torch.long, device=device)
        attention[row, :end] = True
        response[row, len(r.prompt_ids) - 1 : end - 1] = True
    return input_ids, attention, response


def _supports_hidden_slice(model) -> bool:
    return (
        hasattr(model, "model")
        and hasattr(model, "lm_head")
        and isinstance(getattr(model, "model", None), torch.nn.Module)
        and isinstance(getattr(model, "lm_head", None), torch.nn.Module)
    )


def _accumulate_param_grads(params: Sequence[torch.nn.Parameter], grads: Sequence[Tensor]) -> None:
    for param, grad in zip(params, grads, strict=True):
        g = grad.detach().to(dtype=param.dtype)
        if param.grad is None:
            param.grad = g.clone()
        else:
            param.grad.add_(g)


def _length_sorted_microbatches(
    indices: Sequence[int],
    rollouts: Sequence[RlvrRollout],
    microbatch_size: int | None,
) -> list[list[int]]:
    if not indices:
        return []
    mb = len(indices) if microbatch_size is None else int(microbatch_size)
    if mb <= 0:
        raise ValueError(f"microbatch_size must be positive, got {microbatch_size}")
    ordered = sorted(
        indices,
        key=lambda i: (-(len(rollouts[i].prompt_ids) + len(rollouts[i].response_ids)), i),
    )
    return [ordered[s : min(len(ordered), s + mb)] for s in range(0, len(ordered), mb)]


def _rlvr_chunk_loss_and_stats(
    z_chunk: Tensor,
    tgt_chunk: Tensor,
    coeff_chunk: Tensor,
    inv_temperature: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute exact temperature-scaled RLVR loss, sampled log-probs, and categorical entropy.

    Returns ``(chunk_loss, sampled_logprobs_detached, token_entropies_detached)``.
    """
    scaled = z_chunk * inv_temperature if inv_temperature != 1.0 else z_chunk
    log_p = stable_log_softmax(scaled)
    sampled_lp = log_p.gather(-1, tgt_chunk.unsqueeze(-1)).squeeze(-1)
    chunk_loss = (sampled_lp * coeff_chunk.to(dtype=sampled_lp.dtype)).sum()
    with torch.no_grad():
        probs = log_p.detach().exp()
        ent = -(probs * log_p.detach().clamp_min(-1e30)).sum(dim=-1)
    return chunk_loss, sampled_lp.detach(), ent


def _all_tensors_finite(tensors: Sequence[Tensor], device: torch.device) -> bool:
    if not tensors:
        return True
    by_dtype: dict[torch.dtype, list[Tensor]] = {}
    fallback: list[Tensor] = []
    for t in tensors:
        if t.numel() == 0:
            continue
        if t.is_floating_point() and t.device == device and t.ndim > 0:
            by_dtype.setdefault(t.dtype, []).append(t)
        else:
            fallback.append(t)
    finite = torch.ones((), dtype=torch.bool, device=device)
    for group in by_dtype.values():
        try:
            norms = torch._foreach_norm(group, ord=float("inf"))
            finite &= torch.isfinite(torch.stack(norms)).all()
        except Exception:
            for t in group:
                finite &= torch.isfinite(t).all()
    for t in fallback:
        finite &= torch.isfinite(t).all().to(device)
    return bool(finite.item())


class RlvrTrainer:
    """Strictly on-policy BF16 RLVR trainer with FP32 master weights and chunked LM-head backward."""

    def __init__(
        self,
        model,
        pad_id: int,
        learning_rate: float,
        *,
        sampling_temperature: float = 0.80,
        length_norm_constant: float = 4096.0,
        gradient_checkpointing: bool = False,
        gc_threshold_tokens: int | None = 9216,
        weight_decay: float = 0.0,
        betas: tuple[float, float] = (0.9, 0.999),
        max_grad_norm: float = 1.0,
        logit_chunk_size: int = 2048,
        compile_loss: bool = True,
    ):
        if float(sampling_temperature) <= 0.0:
            raise ValueError(f"sampling_temperature must be > 0, got {sampling_temperature}")
        if float(length_norm_constant) <= 0.0:
            raise ValueError(f"length_norm_constant must be > 0, got {length_norm_constant}")
        if int(logit_chunk_size) <= 0:
            raise ValueError(f"logit_chunk_size must be positive, got {logit_chunk_size}")

        self.model = model
        self.pad_id = int(pad_id)
        self.sampling_temperature = float(sampling_temperature)
        self.inv_temperature = 1.0 / self.sampling_temperature
        self.length_norm_constant = float(length_norm_constant)
        self.max_grad_norm = float(max_grad_norm)
        self.logit_chunk_size = int(logit_chunk_size)
        self.policy_version = 0

        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.gc_threshold_tokens = (
            int(gc_threshold_tokens)
            if (gc_threshold_tokens is not None and int(gc_threshold_tokens) > 0)
            else None
        )
        self._gc_active = False
        if self.gradient_checkpointing:
            self._set_gradient_checkpointing(True)

        self.weights = [p for p in model.parameters() if p.requires_grad]
        self.master_weights = [
            torch.nn.Parameter(p.detach().float().clone()) for p in self.weights
        ]

        self.optimizer_fused = False
        if self.master_weights and self.master_weights[0].is_cuda:
            try:
                self.optimizer = torch.optim.AdamW(
                    self.master_weights,
                    lr=float(learning_rate),
                    betas=betas,
                    weight_decay=float(weight_decay),
                    fused=True,
                )
                self.optimizer_fused = True
            except (RuntimeError, TypeError):
                self.optimizer = torch.optim.AdamW(
                    self.master_weights,
                    lr=float(learning_rate),
                    betas=betas,
                    weight_decay=float(weight_decay),
                    foreach=False,
                )
        else:
            self.optimizer = torch.optim.AdamW(
                self.master_weights,
                lr=float(learning_rate),
                betas=betas,
                weight_decay=float(weight_decay),
                foreach=False,
            )

        self._chunk_fn = _rlvr_chunk_loss_and_stats
        self.compile_loss_active = False
        if compile_loss and self.weights and self.weights[0].is_cuda:
            try:
                self._chunk_fn = torch.compile(_rlvr_chunk_loss_and_stats, dynamic=True)
                self.compile_loss_active = True
            except Exception:
                self._chunk_fn = _rlvr_chunk_loss_and_stats
                self.compile_loss_active = False

    def _set_gradient_checkpointing(self, enabled: bool) -> None:
        if enabled == self._gc_active:
            return
        if enabled:
            if hasattr(self.model, "gradient_checkpointing_enable"):
                try:
                    self.model.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                except TypeError:
                    self.model.gradient_checkpointing_enable()
        else:
            if hasattr(self.model, "gradient_checkpointing_disable"):
                self.model.gradient_checkpointing_disable()
        self._gc_active = enabled

    def _compute_parameter_norm(self) -> float:
        if not self.master_weights:
            return 0.0
        sq = sum(float(m.detach().float().pow(2).sum().item()) for m in self.master_weights)
        return math.sqrt(sq)

    def _step_and_sync(self) -> tuple[float, bool, float, float, float, float, float]:
        device = self.master_weights[0].device
        raw_grads: list[Tensor] = []
        for param, master in zip(self.weights, self.master_weights, strict=True):
            if param.grad is None:
                master.grad = None
            else:
                g = param.grad.detach().float()
                master.grad = g
                # Release BF16 grad immediately after casting to save ~3.6 GB peak VRAM.
                param.grad = None
                raw_grads.append(g)

        if not _all_tensors_finite(raw_grads, device):
            self.model.zero_grad(set_to_none=True)
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("nonfinite gradient detected before optimizer step")

        raw_norm = float(
            torch.nn.utils.clip_grad_norm_(self.master_weights, self.max_grad_norm).item()
        )
        if not math.isfinite(raw_norm):
            self.model.zero_grad(set_to_none=True)
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f"nonfinite gradient norm: {raw_norm}")

        clipped = raw_norm > self.max_grad_norm
        clip_mult = (self.max_grad_norm / raw_norm) if (clipped and raw_norm > 0.0) else 1.0
        post_clip_norm = min(raw_norm, self.max_grad_norm) if clipped else raw_norm

        # Adaptive GPU-vs-CPU FP32 master snapshot with 1 scalar sync (no OOM spike, no 676 sync stalls).
        master_bytes = sum(m.numel() * m.element_size() for m in self.master_weights)
        snapshot_on_gpu = True
        if device.type == "cuda":
            try:
                free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
                cached_free = max(
                    0,
                    int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)),
                )
                snapshot_on_gpu = (int(free_bytes) + cached_free) >= int(1.35 * master_bytes)
            except Exception:
                snapshot_on_gpu = False

        with torch.no_grad():
            prev_masters = [
                m.detach().clone() if snapshot_on_gpu else m.detach().cpu().clone()
                for m in self.master_weights
            ]

        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.model.zero_grad(set_to_none=True)

        with torch.no_grad():
            if snapshot_on_gpu:
                upd_sq_t = torch.zeros((), dtype=torch.float64, device=device)
                param_sq_t = torch.zeros((), dtype=torch.float64, device=device)
                for prev_m, cur_m in zip(prev_masters, self.master_weights, strict=True):
                    upd_sq_t.add_((cur_m.detach() - prev_m).pow(2).sum(dtype=torch.float64))
                    param_sq_t.add_(cur_m.detach().pow(2).sum(dtype=torch.float64))
                upd_sq = float(upd_sq_t.item())
                param_sq = float(param_sq_t.item())
            else:
                upd_sq = 0.0
                param_sq = 0.0
                for prev_m, cur_m in zip(prev_masters, self.master_weights, strict=True):
                    cur_cpu = cur_m.detach().cpu()
                    upd_sq += float((cur_cpu - prev_m).pow(2).sum(dtype=torch.float64).item())
                    param_sq += float(cur_cpu.pow(2).sum(dtype=torch.float64).item())
            del prev_masters

            if all(
                p.device == device and m.device == device
                for p, m in zip(self.weights, self.master_weights, strict=True)
            ):
                torch._foreach_copy_(self.weights, self.master_weights)
            else:
                for param, master in zip(self.weights, self.master_weights, strict=True):
                    param.data.copy_(master.data)

            check_tensors: list[Tensor] = [*self.master_weights, *self.weights]
            for master in self.master_weights:
                st = self.optimizer.state.get(master, {})
                for val in st.values():
                    if isinstance(val, Tensor):
                        check_tensors.append(val)
            if not _all_tensors_finite(check_tensors, device):
                raise FloatingPointError("nonfinite master weight or AdamW state after step")

        update_norm = math.sqrt(upd_sq)
        parameter_norm = math.sqrt(param_sq)
        rel_update_norm = update_norm / max(parameter_norm, 1e-12)
        self.policy_version += 1
        return (
            raw_norm,
            clipped,
            clip_mult,
            post_clip_norm,
            update_norm,
            parameter_norm,
            rel_update_norm,
        )

    def step_rlvr(
        self,
        rollouts: Sequence[RlvrRollout],
        advantages: Sequence[float],
        *,
        microbatch_size: int | None = 1,
        adv_tol: float = 1e-12,
    ) -> dict:
        """Execute one exact on-policy RLVR gradient step over a logical batch of rollouts.

        Fixed-constant Dr. GRPO token denominator:
            denom = len(rollouts) * self.length_norm_constant
        Rollouts with |A_i| <= adv_tol contribute zero gradient and are skipped cleanly.
        """
        n_total = len(rollouts)
        if n_total == 0:
            raise ValueError("rollouts must be non-empty")
        if len(advantages) != n_total:
            raise ValueError(f"advantages ({len(advantages)}) must match rollouts ({n_total})")
        for r in rollouts:
            if r.policy_version != self.policy_version:
                raise RuntimeError(
                    f"Off-policy rollout detected for {r.problem_id}: "
                    f"rollout policy_version={r.policy_version} != trainer policy_version={self.policy_version}"
                )

        device = self.weights[0].device
        active_indices = [
            i for i, (r, a) in enumerate(zip(rollouts, advantages, strict=True))
            if abs(float(a)) > adv_tol and len(r.response_ids) > 0
        ]
        total_response_tokens = sum(len(r.response_ids) for r in rollouts)
        active_response_tokens = sum(len(rollouts[i].response_ids) for i in active_indices)

        self.model.train()
        self.model.zero_grad(set_to_none=True)
        self.optimizer.zero_grad(set_to_none=True)

        if not active_indices:
            param_norm = self._compute_parameter_norm()
            self.policy_version += 1
            return {
                "policy_version": self.policy_version,
                "loss": 0.0,
                "optimizer_stepped": False,
                "skipped_update_reason": "all_zero_advantage",
                "n_rollouts_total": n_total,
                "n_rollouts_active": 0,
                "total_response_tokens": total_response_tokens,
                "active_response_tokens": 0,
                "microbatches": 0,
                "gc_triggered_microbatches": 0,
                # Averaged strictly over active (|A_i| > 0) rollouts — NOT directly comparable across RLOO vs PKPO!
                "active_mean_entropy_T": None,
                "active_mean_surprisal_T": None,
                "vllm_pt_lp_mae": None,
                "vllm_pt_lp_max_abs": None,
                "vllm_pt_lp_tokens": 0,
                "pre_clip_gradient_norm": 0.0,
                "post_clip_gradient_norm": 0.0,
                "clipping_multiplier": 1.0,
                "clipped": False,
                "parameter_update_norm": 0.0,
                "parameter_norm": param_norm,
                "relative_update_norm": 0.0,
            }

        denom = float(n_total) * self.length_norm_constant
        mb_groups = _length_sorted_microbatches(active_indices, rollouts, microbatch_size)
        use_hidden_slice = _supports_hidden_slice(self.model)
        lm_params = list(self.model.lm_head.parameters()) if use_hidden_slice else []
        selective_gc = (not self.gradient_checkpointing) and (self.gc_threshold_tokens is not None)

        total_loss_t = torch.zeros((), dtype=torch.float64, device=device)
        ent_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        lp_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        all_chunks_finite_t = torch.ones((), dtype=torch.bool, device=device)
        lp_diff_abs_sum_t = torch.zeros((), dtype=torch.float64, device=device)
        lp_diff_max_t = torch.zeros((), dtype=torch.float64, device=device)
        lp_diff_count_t = torch.zeros((), dtype=torch.long, device=device)
        zero_f64 = torch.zeros((), dtype=torch.float64, device=device)
        zero_i64 = torch.zeros((), dtype=torch.long, device=device)
        tok_count = 0
        gc_triggered = 0

        try:
            for group in mb_groups:
                mb_rollouts = [rollouts[i] for i in group]
                if selective_gc:
                    mb_max_len = max(len(r.token_ids) for r in mb_rollouts)
                    use_gc = mb_max_len > int(self.gc_threshold_tokens)
                    self._set_gradient_checkpointing(use_gc)
                    if use_gc:
                        gc_triggered += 1

                ids, attn, resp_mask = build_response_batch(mb_rollouts, self.pad_id, device)
                # For mb=1 (zero padding), pass attention_mask=None so HF dispatches directly to Flash/cuDNN SDPA.
                attn_arg = None if len(mb_rollouts) == 1 else attn
                flat_targets = torch.tensor(
                    [tok for r in mb_rollouts for tok in r.response_ids],
                    dtype=torch.long,
                    device=device,
                )

                # Build per-token coefficients (-A_i / denom)
                coeff_list: list[float] = []
                for idx_i in group:
                    c_val = -float(advantages[idx_i]) / denom
                    coeff_list.extend([c_val] * len(rollouts[idx_i].response_ids))

                if use_hidden_slice:
                    out = self.model.model(input_ids=ids, attention_mask=attn_arg, use_cache=False)
                    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                    resp_hidden = hidden[:, :-1][resp_mask]
                    work_dtype = torch.float64 if resp_hidden.dtype == torch.float64 else torch.float32
                else:
                    logits = self.model(input_ids=ids, attention_mask=attn_arg, use_cache=False).logits
                    resp_logits = logits[:, :-1][resp_mask]
                    work_dtype = torch.float64 if resp_logits.dtype == torch.float64 else torch.float32

                flat_coeffs = torch.tensor(coeff_list, dtype=work_dtype, device=device)
                n_tok = int(flat_targets.numel())
                has_vllm_lps = any(
                    r.vllm_logprobs is not None and len(r.vllm_logprobs) == len(r.response_ids)
                    for r in mb_rollouts
                )
                mb_pt_lps = (
                    torch.empty((n_tok,), dtype=torch.float32, device=device) if has_vllm_lps else None
                )

                if use_hidden_slice:
                    grad_h = torch.zeros_like(resp_hidden)
                    for start in range(0, n_tok, self.logit_chunk_size):
                        end = min(n_tok, start + self.logit_chunk_size)
                        h_chunk = resp_hidden[start:end].detach().requires_grad_(True)
                        z_chunk = self.model.lm_head(h_chunk)
                        chunk_loss, sampled_lp, ent = self._chunk_fn(
                            z_chunk,
                            flat_targets[start:end],
                            flat_coeffs[start:end],
                            self.inv_temperature,
                        )
                        all_chunks_finite_t &= torch.isfinite(chunk_loss.detach())
                        grads = torch.autograd.grad(chunk_loss, (h_chunk, *lm_params))
                        grad_h[start:end] = grads[0].to(dtype=resp_hidden.dtype)
                        _accumulate_param_grads(lm_params, grads[1:])
                        total_loss_t.add_(chunk_loss.detach().to(dtype=torch.float64))
                        ent_sum_t.add_(ent.double().sum())
                        lp_sum_t.add_(sampled_lp.double().sum())
                        tok_count += (end - start)
                        if mb_pt_lps is not None:
                            mb_pt_lps[start:end] = sampled_lp.float()
                        del h_chunk, z_chunk, chunk_loss, sampled_lp, ent, grads
                    resp_hidden.backward(grad_h)
                    del ids, attn, resp_mask, out, hidden, resp_hidden, grad_h
                else:
                    grad_z = torch.zeros_like(resp_logits)
                    for start in range(0, n_tok, self.logit_chunk_size):
                        end = min(n_tok, start + self.logit_chunk_size)
                        z_chunk = resp_logits[start:end].detach().requires_grad_(True)
                        chunk_loss, sampled_lp, ent = self._chunk_fn(
                            z_chunk,
                            flat_targets[start:end],
                            flat_coeffs[start:end],
                            self.inv_temperature,
                        )
                        all_chunks_finite_t &= torch.isfinite(chunk_loss.detach())
                        (g_chunk,) = torch.autograd.grad(chunk_loss, (z_chunk,))
                        grad_z[start:end] = g_chunk.to(dtype=resp_logits.dtype)
                        total_loss_t.add_(chunk_loss.detach().to(dtype=torch.float64))
                        ent_sum_t.add_(ent.double().sum())
                        lp_sum_t.add_(sampled_lp.double().sum())
                        tok_count += (end - start)
                        if mb_pt_lps is not None:
                            mb_pt_lps[start:end] = sampled_lp.float()
                        del z_chunk, chunk_loss, sampled_lp, ent, g_chunk
                    resp_logits.backward(grad_z)
                    del ids, attn, resp_mask, logits, resp_logits, grad_z

                # Compare PyTorch temperature-scaled logprobs against vLLM sampled logprobs purely on GPU (0 syncs).
                if mb_pt_lps is not None:
                    offset = 0
                    for r in mb_rollouts:
                        rlen = len(r.response_ids)
                        if r.vllm_logprobs is not None and len(r.vllm_logprobs) == rlen and rlen > 0:
                            v_t = torch.tensor(r.vllm_logprobs, dtype=torch.float32, device=device)
                            diff = (mb_pt_lps[offset : offset + rlen] - v_t).abs()
                            diff_fin = torch.isfinite(diff).all()
                            lp_diff_abs_sum_t.add_(torch.where(diff_fin, diff.double().sum(), zero_f64))
                            lp_diff_max_t = torch.maximum(
                                lp_diff_max_t,
                                torch.where(diff_fin, diff.double().max(), zero_f64),
                            )
                            lp_diff_count_t.add_(
                                torch.where(
                                    diff_fin,
                                    torch.tensor(rlen, dtype=torch.long, device=device),
                                    zero_i64,
                                )
                            )
                        offset += rlen

                del flat_targets, flat_coeffs, mb_pt_lps
        finally:
            if selective_gc:
                self._set_gradient_checkpointing(False)

        # Single device->host sync for all chunk-level scalars & finite guard before optimizer step.
        if not bool(all_chunks_finite_t.item()):
            self.model.zero_grad(set_to_none=True)
            raise FloatingPointError("nonfinite RLVR chunk loss")
        scalar_vec = torch.stack(
            (total_loss_t, ent_sum_t, lp_sum_t, lp_diff_abs_sum_t, lp_diff_max_t)
        ).cpu().tolist()
        total_loss_val, ent_sum, lp_sum, lp_diff_abs_sum, lp_diff_max = (float(x) for x in scalar_vec)
        lp_diff_count = int(lp_diff_count_t.item())

        (
            raw_norm,
            clipped,
            clip_mult,
            post_clip_norm,
            update_norm,
            parameter_norm,
            rel_update_norm,
        ) = self._step_and_sync()

        return {
            "policy_version": self.policy_version,
            "loss": total_loss_val,
            "optimizer_stepped": True,
            "skipped_update_reason": None,
            "n_rollouts_total": n_total,
            "n_rollouts_active": len(active_indices),
            "total_response_tokens": total_response_tokens,
            "active_response_tokens": active_response_tokens,
            "microbatches": len(mb_groups),
            "gc_triggered_microbatches": gc_triggered,
            # Averaged strictly over active (|A_i| > 0) rollouts — NOT directly comparable across RLOO vs PKPO!
            "active_mean_entropy_T": (ent_sum / tok_count) if tok_count > 0 else None,
            "active_mean_surprisal_T": (-lp_sum / tok_count) if tok_count > 0 else None,
            "vllm_pt_lp_mae": (lp_diff_abs_sum / lp_diff_count) if lp_diff_count > 0 else None,
            "vllm_pt_lp_max_abs": lp_diff_max if lp_diff_count > 0 else None,
            "vllm_pt_lp_tokens": lp_diff_count,
            "pre_clip_gradient_norm": raw_norm,
            "post_clip_gradient_norm": post_clip_norm,
            "clipping_multiplier": clip_mult,
            "clipped": clipped,
            "parameter_update_norm": update_norm,
            "parameter_norm": parameter_norm,
            "relative_update_norm": rel_update_norm,
        }

    def _compute_cpu_grad_vector(
        self,
        rollouts: Sequence[RlvrRollout],
        advantages: Sequence[float],
        *,
        microbatch_size: int | None = 1,
        adv_tol: float = 1e-12,
    ) -> list[Tensor] | None:
        """Read-only backward pass returning CPU FP32 gradients (zero weight/optimizer mutation)."""
        n_total = len(rollouts)
        active_indices = [
            i for i, (r, a) in enumerate(zip(rollouts, advantages, strict=True))
            if abs(float(a)) > adv_tol and len(r.response_ids) > 0
        ]
        self.model.zero_grad(set_to_none=True)
        if not active_indices:
            return None

        device = self.weights[0].device
        denom = float(n_total) * self.length_norm_constant
        mb_groups = _length_sorted_microbatches(active_indices, rollouts, microbatch_size)
        use_hidden_slice = _supports_hidden_slice(self.model)
        lm_params = list(self.model.lm_head.parameters()) if use_hidden_slice else []
        selective_gc = (not self.gradient_checkpointing) and (self.gc_threshold_tokens is not None)

        self.model.train()
        try:
            for group in mb_groups:
                mb_rollouts = [rollouts[i] for i in group]
                if selective_gc:
                    mb_max_len = max(len(r.token_ids) for r in mb_rollouts)
                    self._set_gradient_checkpointing(mb_max_len > int(self.gc_threshold_tokens))

                ids, attn, resp_mask = build_response_batch(mb_rollouts, self.pad_id, device)
                attn_arg = None if len(mb_rollouts) == 1 else attn
                flat_targets = torch.tensor(
                    [tok for r in mb_rollouts for tok in r.response_ids],
                    dtype=torch.long,
                    device=device,
                )
                coeff_list: list[float] = []
                for idx_i in group:
                    c_val = -float(advantages[idx_i]) / denom
                    coeff_list.extend([c_val] * len(rollouts[idx_i].response_ids))

                if use_hidden_slice:
                    out = self.model.model(input_ids=ids, attention_mask=attn_arg, use_cache=False)
                    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
                    resp_hidden = hidden[:, :-1][resp_mask]
                    work_dtype = torch.float64 if resp_hidden.dtype == torch.float64 else torch.float32
                else:
                    logits = self.model(input_ids=ids, attention_mask=attn_arg, use_cache=False).logits
                    resp_logits = logits[:, :-1][resp_mask]
                    work_dtype = torch.float64 if resp_logits.dtype == torch.float64 else torch.float32

                flat_coeffs = torch.tensor(coeff_list, dtype=work_dtype, device=device)
                n_tok = int(flat_targets.numel())
                if use_hidden_slice:
                    grad_h = torch.zeros_like(resp_hidden)
                    for start in range(0, n_tok, self.logit_chunk_size):
                        end = min(n_tok, start + self.logit_chunk_size)
                        h_chunk = resp_hidden[start:end].detach().requires_grad_(True)
                        z_chunk = self.model.lm_head(h_chunk)
                        chunk_loss, _, _ = self._chunk_fn(
                            z_chunk,
                            flat_targets[start:end],
                            flat_coeffs[start:end],
                            self.inv_temperature,
                        )
                        grads = torch.autograd.grad(chunk_loss, (h_chunk, *lm_params))
                        grad_h[start:end] = grads[0].to(dtype=resp_hidden.dtype)
                        _accumulate_param_grads(lm_params, grads[1:])
                        del h_chunk, z_chunk, chunk_loss, grads
                    resp_hidden.backward(grad_h)
                    del ids, attn, resp_mask, out, hidden, resp_hidden, grad_h
                else:
                    grad_z = torch.zeros_like(resp_logits)
                    for start in range(0, n_tok, self.logit_chunk_size):
                        end = min(n_tok, start + self.logit_chunk_size)
                        z_chunk = resp_logits[start:end].detach().requires_grad_(True)
                        chunk_loss, _, _ = self._chunk_fn(
                            z_chunk,
                            flat_targets[start:end],
                            flat_coeffs[start:end],
                            self.inv_temperature,
                        )
                        (g_chunk,) = torch.autograd.grad(chunk_loss, (z_chunk,))
                        grad_z[start:end] = g_chunk.to(dtype=resp_logits.dtype)
                        del z_chunk, chunk_loss, g_chunk
                    resp_logits.backward(grad_z)
                    del ids, attn, resp_mask, logits, resp_logits, grad_z
                del flat_targets, flat_coeffs
        finally:
            if selective_gc:
                self._set_gradient_checkpointing(False)

        cpu_grads = [
            p.grad.detach().float().cpu().clone() if p.grad is not None else torch.zeros(p.shape, dtype=torch.float32)
            for p in self.weights
        ]
        self.model.zero_grad(set_to_none=True)
        return cpu_grads

    def probe_component_gradients(
        self,
        rollouts: Sequence[RlvrRollout],
        succ_advantages: Sequence[float],
        brev_corr_advantages: Sequence[float],
        brev_len_advantages: Sequence[float],
        *,
        microbatch_size: int | None = 1,
        adv_tol: float = 1e-12,
    ) -> dict:
        """Read-only parameter-space probe for ||g_succ||, ||g_brev_corr||, ||g_brev_len|| & pairwise cosines.

        Accumulates FP32 component gradients strictly on CPU (0 GB extra GPU VRAM) and leaves
        model weights, gradients, and optimizer state completely untouched so the actual
        training step remains bit-for-bit identical.
        """
        g_succ = self._compute_cpu_grad_vector(
            rollouts, succ_advantages, microbatch_size=microbatch_size, adv_tol=adv_tol
        )
        g_bcorr = self._compute_cpu_grad_vector(
            rollouts, brev_corr_advantages, microbatch_size=microbatch_size, adv_tol=adv_tol
        )
        g_blen = self._compute_cpu_grad_vector(
            rollouts, brev_len_advantages, microbatch_size=microbatch_size, adv_tol=adv_tol
        )

        def _norm(gv: list[Tensor] | None) -> float:
            if gv is None:
                return 0.0
            sq = sum(float(t.double().pow(2).sum().item()) for t in gv)
            return math.sqrt(sq)

        def _dot(ga: list[Tensor] | None, gb: list[Tensor] | None) -> float:
            if ga is None or gb is None:
                return 0.0
            return sum(float((a.double() * b.double()).sum().item()) for a, b in zip(ga, gb, strict=True))

        def _cos(ga: list[Tensor] | None, gb: list[Tensor] | None, na: float, nb: float) -> float | None:
            if na <= 1e-12 or nb <= 1e-12:
                return None
            val = _dot(ga, gb) / (na * nb)
            return max(-1.0, min(1.0, val))

        n_succ = _norm(g_succ)
        n_bcorr = _norm(g_bcorr)
        n_blen = _norm(g_blen)

        # Sum-norm sanity check (exact linearity check against training step pre_clip_gradient_norm)
        non_none = [g for g in (g_succ, g_bcorr, g_blen) if g is not None]
        if non_none:
            sum_sq = 0.0
            for idx in range(len(self.weights)):
                acc = torch.zeros_like(non_none[0][idx], dtype=torch.float64)
                for g in non_none:
                    acc.add_(g[idx].double())
                sum_sq += float(acc.pow(2).sum().item())
            n_sum = math.sqrt(sum_sq)
        else:
            n_sum = 0.0

        return {
            "norm_g_succ": round(n_succ, 6),
            "norm_g_brev_corr": round(n_bcorr, 6),
            "norm_g_brev_len": round(n_blen, 6),
            "norm_g_sum": round(n_sum, 6),
            "cos_succ_brev_corr": (
                round(c, 6) if (c := _cos(g_succ, g_bcorr, n_succ, n_bcorr)) is not None else None
            ),
            "cos_succ_brev_len": (
                round(c, 6) if (c := _cos(g_succ, g_blen, n_succ, n_blen)) is not None else None
            ),
            "cos_brev_corr_brev_len": (
                round(c, 6) if (c := _cos(g_bcorr, g_blen, n_bcorr, n_blen)) is not None else None
            ),
        }

    def save_checkpoint(
        self,
        out_dir: str | Path,
        step: int,
        extra_state: dict | None = None,
        *,
        tokenizer_to_save=None,
        save_optimizer_state: bool = True,
    ) -> Path:
        """Atomically save HF weights (+ tokenizer) and optionally FP32 master/AdamW resume state."""
        ckpt_dir = Path(out_dir)
        ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = ckpt_dir.with_name(ckpt_dir.name + ".tmp")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            if hasattr(self.model, "save_pretrained"):
                self.model.save_pretrained(tmp_dir)
            if tokenizer_to_save is not None and hasattr(tokenizer_to_save, "save_pretrained"):
                tokenizer_to_save.save_pretrained(tmp_dir)
            if save_optimizer_state:
                state = {
                    "step": int(step),
                    "policy_version": int(self.policy_version),
                    "master_weights": [m.detach().cpu() for m in self.master_weights],
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "extra_state": dict(extra_state) if extra_state is not None else {},
                }
                torch.save(state, tmp_dir / "trainer_state.pt")
            if ckpt_dir.exists():
                old_dir = ckpt_dir.with_name(ckpt_dir.name + ".old")
                if old_dir.exists():
                    shutil.rmtree(old_dir)
                os.replace(ckpt_dir, old_dir)
                try:
                    os.replace(tmp_dir, ckpt_dir)
                except Exception:
                    os.replace(old_dir, ckpt_dir)
                    raise
                shutil.rmtree(old_dir, ignore_errors=True)
            else:
                os.replace(tmp_dir, ckpt_dir)
        except Exception:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        return ckpt_dir

    def load_checkpoint(self, ckpt_dir: str | Path) -> dict:
        """Restore FP32 master weights, BF16 model weights, AdamW state, and policy_version."""
        state_path = Path(ckpt_dir) / "trainer_state.pt"
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        saved_masters = state["master_weights"]
        if len(saved_masters) != len(self.master_weights):
            raise ValueError(
                f"checkpoint has {len(saved_masters)} master tensors, expected {len(self.master_weights)}"
            )
        with torch.no_grad():
            for param, master, saved in zip(
                self.weights, self.master_weights, saved_masters, strict=True
            ):
                master.data.copy_(saved.to(device=master.device, dtype=master.dtype))
                param.data.copy_(master.data)
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        for master in self.master_weights:
            opt_state = self.optimizer.state.get(master)
            if opt_state:
                for key, val in list(opt_state.items()):
                    if isinstance(val, Tensor):
                        opt_state[key] = val.to(device=master.device)
        self.policy_version = int(state["policy_version"])
        self.model.zero_grad(set_to_none=True)
        self.optimizer.zero_grad(set_to_none=True)
        return {
            "step": int(state["step"]),
            "policy_version": self.policy_version,
            "extra_state": state.get("extra_state", {}),
        }
