"""Standalone Ray-isolated colocated vLLM rollout engine with Level-2 sleep and CUDA IPC sync.

Standalone BF16 on-policy rollout engine. Supports exact on-policy softmax sampling
(``temperature=0.80, top_p=1.0, top_k=-1, min_p=0.0``) with ``logprobs_mode="processed_logprobs"``
so sampled log-probabilities match ``log_softmax(z / T)`` in ``RlvrTrainer`` directly.
"""
from __future__ import annotations

import os
from collections.abc import Sequence

from .rlvr_trainer import RlvrRollout


def _extract_single_sampled_logprobs(
    token_ids: Sequence[int],
    step_logprobs: Sequence[dict] | None,
) -> tuple[float, ...] | None:
    if not step_logprobs or len(step_logprobs) != len(token_ids):
        return None
    out: list[float] = []
    for tok_id, lp_dict in zip(token_ids, step_logprobs, strict=True):
        if lp_dict is None or tok_id not in lp_dict:
            return None
        entry = lp_dict[tok_id]
        val = float(entry.logprob if hasattr(entry, "logprob") else entry)
        out.append(val)
    return tuple(out)


class RlvrRolloutEngine:
    """Colocated Ray vLLM actor with Level-2 sleep and CUDA IPC weight synchronization."""

    def __init__(
        self,
        *,
        model: str,
        revision: str | None = None,
        max_model_len: int = 16384,
        gpu_memory_utilization: float = 0.45,
        max_num_seqs: int = 64,
        max_num_batched_tokens: int | None = None,
        enable_prefix_caching: bool = True,
        enforce_eager: bool = False,
        logprobs_mode: str = "processed_logprobs",
        num_gpus: float = 0.25,
    ):
        import ray
        from vllm import LLM
        from vllm.config import WeightTransferConfig

        class ColocatedRlvrLLM(LLM):
            def __repr__(self) -> str:
                return "ColocatedRlvrLLM()"

            def __init__(self, **kwargs):
                os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
                os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
                super().__init__(**kwargs)

        self.ray = ray
        self.logprobs_mode = str(logprobs_mode)

        engine_kwargs: dict = dict(
            model=model,
            distributed_executor_backend="uni",
            weight_transfer_config=WeightTransferConfig(backend="ipc"),
            enable_sleep_mode=True,
            dtype="bfloat16",
            kv_cache_dtype="auto",
            logprobs_mode=self.logprobs_mode,
            generation_config="vllm",
            enable_prefix_caching=bool(enable_prefix_caching),
            enforce_eager=bool(enforce_eager),
            tensor_parallel_size=1,
            max_model_len=int(max_model_len),
            gpu_memory_utilization=float(gpu_memory_utilization),
            max_num_seqs=int(max_num_seqs),
        )
        if revision is not None:
            engine_kwargs["revision"] = revision
        if max_num_batched_tokens is not None:
            engine_kwargs["max_num_batched_tokens"] = int(max_num_batched_tokens)

        actor_cls = ray.remote(
            num_cpus=1,
            num_gpus=num_gpus,
            runtime_env={
                "env_vars": {
                    "VLLM_BATCH_INVARIANT": "0",
                    # vLLM CuMemAllocator (sleep mode) forbids expandable_segments:True.
                    "PYTORCH_CUDA_ALLOC_CONF": "",
                }
            },
        )(ColocatedRlvrLLM)
        self.actor = actor_cls.remote(**engine_kwargs)
        ray.get(self.actor.init_weight_transfer_engine.remote({"init_info": {}}), timeout=600)
        self.policy_version = 0
        self._sleep_level: int | None = None

    def sleep(self, level: int = 2) -> None:
        """Put rollout actor into Level-2 (discard weights + KV) or Level-1 sleep."""
        if self._sleep_level == level:
            return
        self.ray.get(self.actor.sleep.remote(level=level))
        self._sleep_level = level

    def wake_up_with_weights(self, model) -> None:
        """Wake sleeping rollout actor and transfer BF16 weights via CUDA IPC."""
        from vllm.distributed.weight_transfer.ipc_engine import (
            IPCTrainerSendWeightsArgs,
            IPCWeightTransferEngine,
        )

        if self._sleep_level is None:
            self.ray.get(self.actor.sleep.remote(level=0))
            IPCWeightTransferEngine.trainer_send_weights(
                model.named_parameters(),
                IPCTrainerSendWeightsArgs(mode="ray", llm_handle=self.actor),
            )
            self.ray.get(self.actor.wake_up.remote(tags=["scheduling"]))
            return

        self.ray.get(self.actor.wake_up.remote(tags=["weights"]))
        IPCWeightTransferEngine.trainer_send_weights(
            model.named_parameters(),
            IPCTrainerSendWeightsArgs(mode="ray", llm_handle=self.actor),
        )
        self.ray.get(self.actor.wake_up.remote(tags=["kv_cache", "scheduling"]))
        self._sleep_level = None

    def sync_weights(self, model, new_policy_version: int) -> None:
        """Synchronize updated trainer weights into vLLM and set policy_version."""
        self.wake_up_with_weights(model)
        self.policy_version = int(new_policy_version)

    def generate_groups(
        self,
        *,
        problem_ids: Sequence[str],
        domain_keys: Sequence[str],
        prompt_ids_list: Sequence[Sequence[int]],
        group_size: int,
        max_new_tokens: int,
        temperature: float,
        stop_token_ids: Sequence[int],
        seeds: Sequence[int],
        collect_logprobs: bool = True,
    ) -> list[RlvrRollout]:
        """Generate ``len(problem_ids) * group_size`` independent on-policy rollouts.

        Uses exact softmax sampling (``top_p=1.0, top_k=-1, min_p=0.0``) with
        ``skip_special_tokens=False`` so ``</think>`` tags are preserved verbatim.
        """
        from vllm import SamplingParams, TokensPrompt

        n_prompts = len(problem_ids)
        g = int(group_size)
        if not (len(domain_keys) == n_prompts and len(prompt_ids_list) == n_prompts):
            raise ValueError("problem_ids, domain_keys, and prompt_ids_list must have equal length")
        if len(seeds) != n_prompts * g:
            raise ValueError(f"Expected {n_prompts * g} seeds, got {len(seeds)}")

        prompts: list[TokensPrompt] = []
        params: list[SamplingParams] = []
        meta: list[tuple[int, int, str, str, tuple[int, ...], int]] = []
        s_idx = 0
        for grp_idx in range(n_prompts):
            p_ids = tuple(int(x) for x in prompt_ids_list[grp_idx])
            for r_idx in range(g):
                seed = int(seeds[s_idx])
                s_idx += 1
                prompts.append(TokensPrompt(prompt_token_ids=list(p_ids)))
                params.append(
                    SamplingParams(
                        temperature=float(temperature),
                        top_p=1.0,
                        top_k=-1,
                        min_p=0.0,
                        repetition_penalty=1.0,
                        max_tokens=int(max_new_tokens),
                        stop_token_ids=list(stop_token_ids),
                        seed=seed,
                        logprobs=1 if collect_logprobs else None,
                        detokenize=True,
                        skip_special_tokens=False,
                    )
                )
                meta.append((grp_idx, r_idx, str(problem_ids[grp_idx]), str(domain_keys[grp_idx]), p_ids, seed))

        outputs = self.ray.get(self.actor.generate.remote(prompts, params, use_tqdm=False))
        rollouts: list[RlvrRollout] = []
        for (grp_idx, r_idx, pid, dom, p_ids, seed), output in zip(meta, outputs, strict=True):
            if tuple(output.prompt_token_ids) != p_ids or not output.finished:
                raise RuntimeError(f"vLLM rollout failed or mismatched prompt for {pid} (r={r_idx})")
            (comp,) = output.outputs
            resp_ids = tuple(int(x) for x in comp.token_ids)
            v_lps = _extract_single_sampled_logprobs(resp_ids, comp.logprobs) if collect_logprobs else None
            rollouts.append(
                RlvrRollout(
                    problem_id=pid,
                    domain_key=dom,
                    group_index=grp_idx,
                    rollout_index=r_idx,
                    prompt_ids=p_ids,
                    response_ids=resp_ids,
                    response_text=str(comp.text),
                    finish_reason=str(comp.finish_reason),
                    policy_version=self.policy_version,
                    seed=seed,
                    vllm_logprobs=v_lps,
                )
            )
        return rollouts

    def close(self) -> None:
        try:
            self.ray.kill(self.actor)
        except Exception:
            pass
