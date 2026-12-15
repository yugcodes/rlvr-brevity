"""Configuration schema and provenance helpers for E0-A sampling qualification."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class E0AConfig:
    # Experiment
    experiment_id: str = "e0a_sampling_qualification"
    phase: str = "exploratory"
    training_enabled: bool = False
    seed: int = 42
    run_id: str = ""

    # Model
    model_checkpoint: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    model_local_dir: str = "/workspace/data/models/DeepSeek-R1-Distill-Qwen-1.5B"
    model_revision: str = "resolve_and_pin"
    dtype: str = "bfloat16"
    quantization: str | None = None

    # Hardware
    gpu_name_expected: str = "NVIDIA RTX 5060 Ti"
    vram_gb: int = 16

    # Inference (vLLM)
    backend: str = "vllm"
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.85
    max_model_len: int = 12288
    max_num_seqs: int = 32
    max_num_batched_tokens: int | None = None
    enable_prefix_caching: bool = True
    enforce_eager: bool = False
    logprobs_mode: str = "raw_logprobs"

    # Dataset
    dataset_repository: str = "BytedTsinghua-SIA/DAPO-Math-17k"
    dataset_revision: str = "65877096c24ffa7abc4e4fa5edb95cf3413a5674"
    dataset_source_dir: str = "/workspace/data/source"
    dataset_clean_pool_path: str = "/workspace/data/gate0-final/train_pool_v2.jsonl"
    source_split: str = "train"
    destination_pool: str = "training_candidates"
    unique_problems: int = 32
    deduplicate: bool = True
    decontaminate_against_holdouts: bool = True
    sample_seed: int = 42

    # Prompt
    prompt_family: str = "deepseek_r1"
    use_native_chat_template: bool = True
    system_prompt: str | None = None
    enforce_thinking_prefix: bool = True
    answer_format: str = "boxed"
    max_prompt_tokens: int = 4096

    # Sampling
    temperatures: list[float] = field(default_factory=lambda: [0.4, 0.6, 0.8, 1.0])
    top_p: float = 0.95
    top_k: int = -1  # disabled in vLLM
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    max_new_tokens: int = 8192
    min_new_tokens: int = 0
    rollouts_per_problem: int = 8
    ignore_eos: bool = False
    custom_stop_strings: list[str] = field(default_factory=list)

    # Verification
    verification_backend: str = "math_verify"
    reward_correct: float = 1.0
    reward_incorrect: float = 0.0
    verifier_timeout_seconds: int = 10
    save_extracted_answer: bool = True
    save_parser_status: bool = True

    # Offline objective diagnostics
    group_size: int = 8
    success_objectives: list[int] = field(default_factory=lambda: [1, 4])
    calculate_rloo_advantages: bool = True
    calculate_candidate_pkpo_advantages: bool = True
    calculate_zerosum_pkpo_advantages: bool = True
    apply_gradients: bool = False

    # Sampling / entropy audit subset (exact PyTorch forward pass after vLLM closes)
    entropy_audit_trajectories_per_temp: int = 4
    entropy_audit_max_tokens: int | None = None

    # Artifacts
    save_raw_text: bool = True
    save_prompt_token_ids: bool = True
    save_response_token_ids: bool = True
    save_sampled_token_logprobs: bool = True
    save_generation_seed: bool = True
    save_finish_reason: bool = True
    save_wall_clock_time: bool = True
    resume_completed_requests: bool = True
    output_dir: str = "outputs/rlvr/e0a"

    def to_nested_dict(self) -> dict:
        return {
            "experiment": {
                "id": self.experiment_id,
                "run_id": self.run_id,
                "phase": self.phase,
                "training_enabled": self.training_enabled,
                "seed": self.seed,
            },
            "model": {
                "checkpoint": self.model_checkpoint,
                "local_dir": self.model_local_dir,
                "revision": self.model_revision,
                "dtype": self.dtype,
                "quantization": self.quantization,
            },
            "hardware": {
                "gpu": self.gpu_name_expected,
                "vram_gb": self.vram_gb,
            },
            "inference": {
                "backend": self.backend,
                "tensor_parallel_size": self.tensor_parallel_size,
                "gpu_memory_utilization": self.gpu_memory_utilization,
                "max_model_len": self.max_model_len,
                "max_num_seqs": self.max_num_seqs,
                "max_num_batched_tokens": self.max_num_batched_tokens,
                "enable_prefix_caching": self.enable_prefix_caching,
                "enforce_eager": self.enforce_eager,
                "logprobs_mode": self.logprobs_mode,
            },
            "dataset": {
                "repository": self.dataset_repository,
                "revision": self.dataset_revision,
                "source_split": self.source_split,
                "destination_pool": self.destination_pool,
                "unique_problems": self.unique_problems,
                "deduplicate": self.deduplicate,
                "decontaminate_against_holdouts": self.decontaminate_against_holdouts,
                "sample_seed": self.sample_seed,
            },
            "prompt": {
                "prompt_family": self.prompt_family,
                "use_native_chat_template": self.use_native_chat_template,
                "system_prompt": self.system_prompt,
                "enforce_thinking_prefix": self.enforce_thinking_prefix,
                "answer_format": self.answer_format,
                "max_prompt_tokens": self.max_prompt_tokens,
            },
            "sampling": {
                "temperatures": list(self.temperatures),
                "top_p": self.top_p,
                "top_k": "disabled" if self.top_k == -1 else self.top_k,
                "min_p": self.min_p,
                "repetition_penalty": self.repetition_penalty,
                "frequency_penalty": self.frequency_penalty,
                "presence_penalty": self.presence_penalty,
                "max_new_tokens": self.max_new_tokens,
                "min_new_tokens": self.min_new_tokens,
                "rollouts_per_problem": self.rollouts_per_problem,
                "ignore_eos": self.ignore_eos,
                "custom_stop_strings": list(self.custom_stop_strings),
            },
            "verification": {
                "backend": self.verification_backend,
                "reward_correct": self.reward_correct,
                "reward_incorrect": self.reward_incorrect,
                "timeout_seconds": self.verifier_timeout_seconds,
                "save_extracted_answer": self.save_extracted_answer,
                "save_parser_status": self.save_parser_status,
            },
            "objective_diagnostics": {
                "group_size": self.group_size,
                "success_objectives": list(self.success_objectives),
                "calculate_rloo_advantages": self.calculate_rloo_advantages,
                "calculate_candidate_pkpo_advantages": self.calculate_candidate_pkpo_advantages,
                "calculate_zerosum_pkpo_advantages": self.calculate_zerosum_pkpo_advantages,
                "apply_gradients": self.apply_gradients,
            },
            "artifacts": {
                "save_raw_text": self.save_raw_text,
                "save_prompt_token_ids": self.save_prompt_token_ids,
                "save_response_token_ids": self.save_response_token_ids,
                "save_sampled_token_logprobs": self.save_sampled_token_logprobs,
                "save_generation_seed": self.save_generation_seed,
                "save_finish_reason": self.save_finish_reason,
                "save_wall_clock_time": self.save_wall_clock_time,
                "resume_completed_requests": self.resume_completed_requests,
                "output_dir": self.output_dir,
            },
            "flat": asdict(self),
        }


def dump_yaml(data: dict, path: Path) -> None:
    try:
        import yaml

        path.write_text(yaml.safe_dump(data, sort_keys=False))
    except ImportError:
        path.write_text(json.dumps(data, indent=2) + "\n")


def _resolve_git_pure_python(repo_dir: Path) -> str | None:
    """Resolve branch and commit SHA directly from .git metadata (works without git binary)."""
    dot_git = repo_dir / ".git"
    if not dot_git.exists():
        return None
    git_dir: Path | None = None
    if dot_git.is_dir():
        git_dir = dot_git
    else:
        txt = dot_git.read_text().strip()
        if txt.startswith("gitdir:"):
            raw_target = txt.split("gitdir:", 1)[1].strip()
            cand = Path(raw_target)
            if not cand.is_absolute():
                cand = (repo_dir / cand).resolve()
            if cand.exists():
                git_dir = cand
            elif "/.git/worktrees/" in raw_target:
                # Remap host worktree path into container /workspace mount.
                suffix = raw_target.split("/.git/worktrees/", 1)[1]
                remapped = Path("/workspace/.git/worktrees") / suffix
                if remapped.exists():
                    git_dir = remapped
    if git_dir is None or not (git_dir / "HEAD").exists():
        return None

    head_txt = (git_dir / "HEAD").read_text().strip()
    common_dir = git_dir
    if (git_dir / "commondir").exists():
        cd = (git_dir / "commondir").read_text().strip()
        common_dir = (git_dir / cd).resolve()

    if head_txt.startswith("ref:"):
        ref_rel = head_txt.split("ref:", 1)[1].strip()
        branch = ref_rel.removeprefix("refs/heads/")
        sha = "unresolved"
        ref_file = common_dir / ref_rel
        if ref_file.exists():
            sha = ref_file.read_text().strip()
        elif (common_dir / "packed-refs").exists():
            for line in (common_dir / "packed-refs").read_text().splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split()
                if len(parts) >= 2 and parts[1] == ref_rel:
                    sha = parts[0]
                    break
        return f"branch={branch}\ncommit={sha}\ndirty=unknown_no_git_cli\n"
    return f"branch=HEAD\ncommit={head_txt}\ndirty=unknown_no_git_cli\n"


def resolve_git_revision(repo_dir: Path) -> str:
    env_override = os.environ.get("RLVR_GIT_REVISION", "").strip()
    if env_override:
        return env_override + "\n"
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return f"branch={branch}\ncommit={sha}\ndirty={bool(dirty)}\n"
    except Exception as exc:
        fallback = _resolve_git_pure_python(repo_dir)
        if fallback is not None:
            return fallback
        return f"git_unavailable={exc}\n"


def resolve_model_revision(model_dir: Path, checkpoint: str) -> str:
    pinned = model_dir / "PINNED_REVISION.txt"
    if pinned.exists():
        lines = [l.strip() for l in pinned.read_text().splitlines() if l.strip()]
        if len(lines) >= 2:
            return lines[1]
        if lines:
            return lines[0]
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(checkpoint).sha
    except Exception:
        return "unresolved"


def collect_environment() -> dict:
    env: dict = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "cwd": os.getcwd(),
        "packages": {},
        "cuda": {},
    }
    for pkg in ("torch", "vllm", "transformers", "math_verify", "pyarrow", "numpy", "huggingface_hub"):
        try:
            mod = __import__(pkg)
            env["packages"][pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            env["packages"][pkg] = None
    try:
        import torch

        env["cuda"] = {
            "available": bool(torch.cuda.is_available()),
            "torch_cuda_version": torch.version.cuda,
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
            "total_memory_mb": (
                round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1)
                if torch.cuda.is_available()
                else 0.0
            ),
        }
    except Exception as exc:
        env["cuda"] = {"error": str(exc)}
    return env
