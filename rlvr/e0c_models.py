"""Track 2 (E0-C) Modular Model- & Mode-Qualification Runner (Qwen3-1.7B Thinking / Non-Thinking).

Supports:
- ``--slices <slice1> [<slice2> ...]``: Run one or more named Track 2 slices (local RTX 5060 Ti
  in Phase 2A or remote RTX 5090 in Phase 2B), persisting immutable artifacts under
  ``outputs/rlvr/e0c/<run_id>/<slice_name>/``.
- ``--analyze``: Aggregate all completed Track 2 slices together with DeepSeek-R1-Distill-Qwen-1.5B
  E0-A and E0-B baselines into ``paired_model_comparison.json``, ``summary.json``, and ``report.md``.
- ``--extend-slice <slice_name> --target-budget 12288``: Extend still-truncated trajectories of a
  completed Track 2 slice by reusing ``rlvr.budget.extend_requests_to_budget`` with verified
  model-family stop token IDs and mode-aware think/answer accounting.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoTokenizer

from .advantages import pass_at_k_unbiased
from .budget import E0BConfig, extend_requests_to_budget
from .config import (
    E0AConfig,
    collect_environment,
    dump_yaml,
    resolve_git_revision,
    resolve_model_revision,
)
from .dataset import prepare_e0a_dataset
from .diagnostics import analyze_and_write_artifacts, paired_bootstrap_ci
from .inference import (
    GPUSampler,
    build_vllm_engine_kwargs,
    load_completed_trajectories,
    make_request_id,
    run_pytorch_logprob_and_entropy_audit,
    run_vllm_rollouts,
    shutdown_vllm_engine,
)
from .prompting import (
    render_and_verify_prompt,
    resolve_e0a_stop_tokens,
    resolve_think_token_ids,
    verify_stop_token_ids,
)

DEFAULT_QWEN3_CHECKPOINT = "Qwen/Qwen3-1.7B"
DEFAULT_QWEN3_LOCAL_DIR = "/workspace/data/models/Qwen3-1.7B"
DEFAULT_E0A_SOURCE_DIR = "outputs/rlvr/e0a/e0a_deepseek_r1_1p5b_v1"
DEFAULT_E0B_SOURCE_DIR = "outputs/rlvr/e0b/e0b_deepseek_budget_v1"
PARITY_PROBLEM_INDICES = (0, 4, 8, 12, 16, 20, 24, 28)


@dataclass(frozen=True)
class SliceSpec:
    name: str
    description: str
    model_checkpoint: str
    model_local_dir: str
    prompt_family: str
    temperature: float
    top_p: float
    top_k: int
    rollouts_per_problem: int = 8
    max_new_tokens: int = 8192
    max_model_len: int = 12288
    max_num_seqs: int = 48
    problem_indices: tuple[int, ...] | None = None
    entropy_audit_per_temp: int = 4
    phase_tag: str = "phase_2a_local"


TRACK2_SLICES: dict[str, SliceSpec] = {
    "qwen3_nt_matched_T0.60": SliceSpec(
        name="qwen3_nt_matched_T0.60",
        description="Qwen3-1.7B Non-Thinking matched to E0-A T=0.60, top_p=0.95, top_k=-1",
        model_checkpoint=DEFAULT_QWEN3_CHECKPOINT,
        model_local_dir=DEFAULT_QWEN3_LOCAL_DIR,
        prompt_family="qwen3_nonthinking",
        temperature=0.60,
        top_p=0.95,
        top_k=-1,
        rollouts_per_problem=8,
        max_new_tokens=8192,
        max_model_len=12288,
        max_num_seqs=48,
        problem_indices=None,
        entropy_audit_per_temp=4,
        phase_tag="phase_2a_local",
    ),
    "qwen3_nt_matched_T1.00": SliceSpec(
        name="qwen3_nt_matched_T1.00",
        description="Qwen3-1.7B Non-Thinking matched to E0-A T=1.00, top_p=0.95, top_k=-1",
        model_checkpoint=DEFAULT_QWEN3_CHECKPOINT,
        model_local_dir=DEFAULT_QWEN3_LOCAL_DIR,
        prompt_family="qwen3_nonthinking",
        temperature=1.00,
        top_p=0.95,
        top_k=-1,
        rollouts_per_problem=8,
        max_new_tokens=8192,
        max_model_len=12288,
        max_num_seqs=48,
        problem_indices=None,
        entropy_audit_per_temp=4,
        phase_tag="phase_2a_local",
    ),
    "qwen3_nt_native_T0.70_p0.80_k20": SliceSpec(
        name="qwen3_nt_native_T0.70_p0.80_k20",
        description="Qwen3-1.7B Non-Thinking official native sampling T=0.70, top_p=0.80, top_k=20",
        model_checkpoint=DEFAULT_QWEN3_CHECKPOINT,
        model_local_dir=DEFAULT_QWEN3_LOCAL_DIR,
        prompt_family="qwen3_nonthinking",
        temperature=0.70,
        top_p=0.80,
        top_k=20,
        rollouts_per_problem=8,
        max_new_tokens=8192,
        max_model_len=12288,
        max_num_seqs=48,
        problem_indices=None,
        entropy_audit_per_temp=4,
        phase_tag="phase_2a_local",
    ),
    "qwen3_think_parity_5060ti": SliceSpec(
        name="qwen3_think_parity_5060ti",
        description="Qwen3-1.7B Thinking local RTX 5060 Ti cross-device parity reference (8x4=32, T=0.60)",
        model_checkpoint=DEFAULT_QWEN3_CHECKPOINT,
        model_local_dir=DEFAULT_QWEN3_LOCAL_DIR,
        prompt_family="qwen3_thinking",
        temperature=0.60,
        top_p=0.95,
        top_k=-1,
        rollouts_per_problem=4,
        max_new_tokens=8192,
        max_model_len=12288,
        max_num_seqs=32,
        problem_indices=PARITY_PROBLEM_INDICES,
        entropy_audit_per_temp=2,
        phase_tag="phase_2a_local_parity",
    ),
    "qwen3_think_matched_T0.60": SliceSpec(
        name="qwen3_think_matched_T0.60",
        description="Qwen3-1.7B Thinking matched to E0-A T=0.60, top_p=0.95, top_k=-1",
        model_checkpoint=DEFAULT_QWEN3_CHECKPOINT,
        model_local_dir=DEFAULT_QWEN3_LOCAL_DIR,
        prompt_family="qwen3_thinking",
        temperature=0.60,
        top_p=0.95,
        top_k=-1,
        rollouts_per_problem=8,
        max_new_tokens=8192,
        max_model_len=12288,
        max_num_seqs=32,
        problem_indices=None,
        entropy_audit_per_temp=4,
        phase_tag="phase_2b_5090",
    ),
    "qwen3_think_matched_T1.00": SliceSpec(
        name="qwen3_think_matched_T1.00",
        description="Qwen3-1.7B Thinking matched to E0-A T=1.00, top_p=0.95, top_k=-1",
        model_checkpoint=DEFAULT_QWEN3_CHECKPOINT,
        model_local_dir=DEFAULT_QWEN3_LOCAL_DIR,
        prompt_family="qwen3_thinking",
        temperature=1.00,
        top_p=0.95,
        top_k=-1,
        rollouts_per_problem=8,
        max_new_tokens=8192,
        max_model_len=12288,
        max_num_seqs=32,
        problem_indices=None,
        entropy_audit_per_temp=4,
        phase_tag="phase_2b_5090",
    ),
    "qwen3_think_native_T0.60_p0.95_k20": SliceSpec(
        name="qwen3_think_native_T0.60_p0.95_k20",
        description="Qwen3-1.7B Thinking official native sampling T=0.60, top_p=0.95, top_k=20",
        model_checkpoint=DEFAULT_QWEN3_CHECKPOINT,
        model_local_dir=DEFAULT_QWEN3_LOCAL_DIR,
        prompt_family="qwen3_thinking",
        temperature=0.60,
        top_p=0.95,
        top_k=20,
        rollouts_per_problem=8,
        max_new_tokens=8192,
        max_model_len=12288,
        max_num_seqs=32,
        problem_indices=None,
        entropy_audit_per_temp=4,
        phase_tag="phase_2b_5090",
    ),
    "qwen3_think_native_T1.00_p0.95_k20": SliceSpec(
        name="qwen3_think_native_T1.00_p0.95_k20",
        description="Qwen3-1.7B Thinking native top_k=20 at T=1.00, top_p=0.95 (optional Phase 2B)",
        model_checkpoint=DEFAULT_QWEN3_CHECKPOINT,
        model_local_dir=DEFAULT_QWEN3_LOCAL_DIR,
        prompt_family="qwen3_thinking",
        temperature=1.00,
        top_p=0.95,
        top_k=20,
        rollouts_per_problem=8,
        max_new_tokens=8192,
        max_model_len=12288,
        max_num_seqs=32,
        problem_indices=None,
        entropy_audit_per_temp=4,
        phase_tag="phase_2b_5090_optional",
    ),
}


def detect_gpu_vram_gb() -> float | None:
    """Return total GPU VRAM in GiB for CUDA device 0, or None if unavailable."""
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3)
    except Exception:
        pass
    return None


def resolve_hardware_defaults(
    total_vram_gb: float | None,
    max_model_len: int,
    *,
    prompt_family: str | None = None,
    gpu_memory_utilization: float | None = None,
    max_num_seqs: int | None = None,
    max_num_batched_tokens: int | None = None,
) -> dict:
    """Auto-tune vLLM batching & VRAM settings for 16 GB (RTX 5060 Ti) vs >=24 GB (RTX 5090 / H100).

    Explicit user CLI overrides always win. Scientific decoding parameters are never touched here.
    """
    high_vram = total_vram_gb is not None and total_vram_gb >= 23.0
    if high_vram:
        default_util = 0.90
        if max_model_len <= 12288:
            default_seqs = 128
        elif max_model_len <= 17408:
            default_seqs = 64
        else:
            default_seqs = 48
        default_batched = 16384
        tier = "high_vram_ge_24gb"
    else:
        default_util = 0.85
        if max_model_len <= 12288:
            default_seqs = 32 if prompt_family == "qwen3_thinking" else 48
        elif max_model_len <= 17408:
            default_seqs = 16
        else:
            default_seqs = 12
        default_batched = None
        tier = "standard_vram_16gb"

    return {
        "hardware_tier": tier,
        "detected_vram_gb": round(total_vram_gb, 2) if total_vram_gb is not None else None,
        "gpu_memory_utilization": (
            float(gpu_memory_utilization) if gpu_memory_utilization is not None else float(default_util)
        ),
        "max_num_seqs": int(max_num_seqs) if max_num_seqs is not None else int(default_seqs),
        "max_num_batched_tokens": (
            int(max_num_batched_tokens)
            if max_num_batched_tokens is not None
            else default_batched
        ),
        "max_model_len": int(max_model_len),
    }


def build_slice_config(
    spec: SliceSpec,
    *,
    output_dir: str,
    run_id: str,
    model_local_dir_override: str | None = None,
    max_model_len_override: int | None = None,
    max_num_seqs_override: int | None = None,
    max_num_batched_tokens_override: int | None = None,
    entropy_audit_override: int | None = None,
    gpu_memory_utilization: float | None = None,
    total_vram_gb: float | None = None,
) -> E0AConfig:
    """Build a fully populated ``E0AConfig`` for a named Track 2 slice with hardware auto-tuning."""
    eff_max_model_len = int(max_model_len_override if max_model_len_override is not None else spec.max_model_len)
    hw = resolve_hardware_defaults(
        total_vram_gb=total_vram_gb,
        max_model_len=eff_max_model_len,
        prompt_family=spec.prompt_family,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=max_num_seqs_override,
        max_num_batched_tokens=max_num_batched_tokens_override,
    )
    n_probs = len(spec.problem_indices) if spec.problem_indices is not None else 32
    g = int(spec.rollouts_per_problem)
    success_objectives = [1, 4] if g >= 4 else [1]
    return E0AConfig(
        experiment_id="e0c_model_mode_qualification",
        phase=spec.phase_tag,
        training_enabled=False,
        seed=42,
        run_id=spec.name,
        model_checkpoint=spec.model_checkpoint,
        model_local_dir=model_local_dir_override or spec.model_local_dir,
        model_revision="resolve_and_pin",
        dtype="bfloat16",
        gpu_memory_utilization=hw["gpu_memory_utilization"],
        max_model_len=hw["max_model_len"],
        max_num_seqs=hw["max_num_seqs"],
        max_num_batched_tokens=hw["max_num_batched_tokens"],
        enable_prefix_caching=True,
        enforce_eager=False,
        logprobs_mode="raw_logprobs",
        unique_problems=n_probs,
        sample_seed=42,
        prompt_family=spec.prompt_family,
        use_native_chat_template=True,
        system_prompt=None,
        enforce_thinking_prefix=(spec.prompt_family == "deepseek_r1"),
        answer_format="boxed",
        max_prompt_tokens=4096,
        temperatures=[float(spec.temperature)],
        top_p=float(spec.top_p),
        top_k=int(spec.top_k),
        max_new_tokens=int(spec.max_new_tokens),
        rollouts_per_problem=g,
        group_size=g,
        success_objectives=success_objectives,
        calculate_rloo_advantages=True,
        calculate_candidate_pkpo_advantages=(g >= 4),
        calculate_zerosum_pkpo_advantages=(g >= 5),
        entropy_audit_trajectories_per_temp=(
            int(entropy_audit_override) if entropy_audit_override is not None else int(spec.entropy_audit_per_temp)
        ),
        entropy_audit_max_tokens=None,
        output_dir=str(Path(output_dir) / run_id),
    )


def load_and_verify_e0a_problems(
    repo_dir: Path,
    *,
    e0a_source_dir: str = DEFAULT_E0A_SOURCE_DIR,
    dataset_source_dir: str = "/workspace/data/source",
    clean_pool_path: str = "/workspace/data/gate0-final/train_pool_v2.jsonl",
    sample_seed: int = 42,
    unique_problems: int = 32,
) -> tuple[list[dict], dict]:
    """Load the exact 32 DAPO problems and verify 1:1 ``canon_id`` parity with E0-A."""
    e0a_dir = Path(e0a_source_dir)
    if not e0a_dir.is_absolute():
        e0a_dir = repo_dir / e0a_dir
    e0a_manifest_path = e0a_dir / "dataset_manifest.jsonl"

    src_dir = Path(dataset_source_dir)
    pool_path = Path(clean_pool_path) if clean_pool_path else None

    if (src_dir / "dapo.parquet").exists():
        problems, dataset_audit = prepare_e0a_dataset(
            source_dir=src_dir,
            clean_pool_path=pool_path,
            unique_problems=unique_problems,
            sample_seed=sample_seed,
            decontaminate_against_holdouts=True,
            destination_pool="training_candidates",
        )
        if e0a_manifest_path.exists():
            ref_rows = [json.loads(l) for l in e0a_manifest_path.read_text().splitlines() if l.strip()]
            if len(ref_rows) != len(problems):
                raise RuntimeError(
                    f"E0-A manifest length mismatch: prepared {len(problems)} vs manifest {len(ref_rows)}"
                )
            for idx, (p, ref) in enumerate(zip(problems, ref_rows, strict=True)):
                if (
                    p["canon_id"] != ref["canon_id"]
                    or p["source_id"] != ref["source_id"]
                    or p["answer"] != ref["answer"]
                ):
                    raise RuntimeError(
                        f"E0-A 1:1 dataset parity mismatch at index {idx}: "
                        f"prepared=({p['canon_id']}, {p['source_id']}) vs "
                        f"manifest=({ref['canon_id']}, {ref['source_id']})"
                    )
            dataset_audit["verified_1to1_e0a_manifest_match"] = True
            dataset_audit["e0a_manifest_path"] = str(e0a_manifest_path)
        else:
            dataset_audit["verified_1to1_e0a_manifest_match"] = False
        return problems, dataset_audit

    if e0a_manifest_path.exists():
        ref_rows = [json.loads(l) for l in e0a_manifest_path.read_text().splitlines() if l.strip()]
        problems = [
            {
                "canon_id": r["canon_id"],
                "source_id": r["source_id"],
                "problem": r["problem"],
                "answer": r["answer"],
                "duplicate_count_in_raw_dapo": r.get("duplicate_count_in_raw_dapo", 1),
                "pool": r.get("pool", "training_candidates"),
                "decontaminated": r.get("decontaminated", True),
                "sample_index": int(r.get("sample_index", idx)),
            }
            for idx, r in enumerate(ref_rows)
        ]
        e0a_rev = {}
        rev_path = e0a_dir / "dataset_revision.txt"
        if rev_path.exists():
            e0a_rev = json.loads(rev_path.read_text())
        dataset_audit = {
            "repository": e0a_rev.get("repository", "BytedTsinghua-SIA/DAPO-Math-17k"),
            "revision": e0a_rev.get("revision", "65877096c24ffa7abc4e4fa5edb95cf3413a5674"),
            "raw_parquet_sha256": e0a_rev.get("raw_parquet_sha256", "from_e0a_manifest"),
            "eligible_pool_source": e0a_rev.get("eligible_pool_source", str(e0a_manifest_path)),
            "eligible_pool_sha256": e0a_rev.get("eligible_pool_sha256", "from_e0a_manifest"),
            "raw_row_count": 0,
            "unique_source_ids": 0,
            "identical_repeated_id_rows": 0,
            "conflicting_same_id_rows": 0,
            "unique_normalized_problem_groups": 0,
            "duplicate_text_groups": 0,
            "duplicate_text_extra_ids": 0,
            "conflicting_answer_groups_count": 0,
            "deduped_no_conflict_count": 0,
            "eligible_pool_count": len(problems),
            "decontaminated_against_holdouts": True,
            "holdout_overlap_verification": {"verified_zero_overlap": True, "source": "inherited_from_e0a_manifest"},
            "sample_seed": sample_seed,
            "sampled_unique_problems": len(problems),
            "verified_1to1_e0a_manifest_match": True,
            "e0a_manifest_path": str(e0a_manifest_path),
            "loaded_from_manifest_fallback": True,
        }
        return problems, dataset_audit

    raise FileNotFoundError(
        f"Neither {src_dir / 'dapo.parquet'} nor {e0a_manifest_path} exists; cannot load E0-A problem set."
    )


def _prepare_slice_context(
    spec: SliceSpec,
    *,
    repo_dir: Path,
    all_problems: list[dict],
    base_dataset_audit: dict,
    git_rev: str,
    output_dir: str,
    run_id: str,
    model_local_dir_override: str | None = None,
    max_model_len_override: int | None = None,
    max_num_seqs_override: int | None = None,
    max_num_batched_tokens_override: int | None = None,
    entropy_audit_override: int | None = None,
    gpu_memory_utilization: float | None = None,
    total_vram_gb: float | None = None,
) -> dict:
    """Prepare config, strict prompt audit, and immutable provenance files for one slice."""
    cfg = build_slice_config(
        spec,
        output_dir=output_dir,
        run_id=run_id,
        model_local_dir_override=model_local_dir_override,
        max_model_len_override=max_model_len_override,
        max_num_seqs_override=max_num_seqs_override,
        max_num_batched_tokens_override=max_num_batched_tokens_override,
        entropy_audit_override=entropy_audit_override,
        gpu_memory_utilization=gpu_memory_utilization,
        total_vram_gb=total_vram_gb,
    )

    out_root = Path(cfg.output_dir)
    if not out_root.is_absolute():
        out_root = repo_dir / out_root
    slice_dir = out_root / spec.name
    slice_dir.mkdir(parents=True, exist_ok=True)

    model_dir = Path(cfg.model_local_dir)
    model_rev = resolve_model_revision(model_dir, cfg.model_checkpoint)
    cfg.model_revision = model_rev

    if spec.problem_indices is not None:
        problems = [dict(all_problems[idx]) for idx in spec.problem_indices]
        dataset_audit = dict(base_dataset_audit)
        dataset_audit["slice_problem_indices"] = list(spec.problem_indices)
        dataset_audit["sampled_unique_problems"] = len(problems)
    else:
        problems = all_problems
        dataset_audit = base_dataset_audit

    cfg.dataset_revision = dataset_audit["revision"]

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    stop_ids = verify_stop_token_ids(resolve_e0a_stop_tokens(str(model_dir), tokenizer), cfg.prompt_family)
    rendered_prompts = [
        render_and_verify_prompt(
            tokenizer,
            p["problem"],
            prompt_family=cfg.prompt_family,
            use_native_chat_template=cfg.use_native_chat_template,
            system_prompt=cfg.system_prompt,
            enforce_thinking_prefix=cfg.enforce_thinking_prefix,
            answer_format=cfg.answer_format,
            max_prompt_tokens=cfg.max_prompt_tokens,
        )
        for p in problems
    ]
    prompt_audit_sample = rendered_prompts[0].audit if rendered_prompts else {}
    max_p_tok = max(len(rp.token_ids) for rp in rendered_prompts)
    print(
        f"[E0-C:{spec.name}] Verified {len(rendered_prompts)} prompts "
        f"(prompt_family={cfg.prompt_family}, stop_ids={stop_ids}, max_prompt_tokens={max_p_tok}, "
        f"max_num_seqs={cfg.max_num_seqs}, gpu_mem_util={cfg.gpu_memory_utilization}, "
        f"max_num_batched_tokens={cfg.max_num_batched_tokens})",
        flush=True,
    )

    slice_meta = asdict(spec)
    slice_meta["resolved_model_revision"] = model_rev
    slice_meta["resolved_stop_token_ids"] = stop_ids
    slice_meta["resolved_max_model_len"] = cfg.max_model_len
    slice_meta["resolved_max_num_seqs"] = cfg.max_num_seqs
    slice_meta["resolved_max_num_batched_tokens"] = cfg.max_num_batched_tokens
    slice_meta["resolved_gpu_memory_utilization"] = cfg.gpu_memory_utilization
    (slice_dir / "slice_spec.json").write_text(json.dumps(slice_meta, indent=2) + "\n")
    dump_yaml(cfg.to_nested_dict(), slice_dir / "resolved_config.yaml")
    (slice_dir / "environment.json").write_text(json.dumps(collect_environment(), indent=2) + "\n")
    (slice_dir / "git_revision.txt").write_text(git_rev)
    (slice_dir / "model_revision.txt").write_text(f"{cfg.model_checkpoint}\n{model_rev}\n")
    (slice_dir / "dataset_revision.txt").write_text(
        json.dumps(
            {
                "repository": dataset_audit["repository"],
                "revision": dataset_audit["revision"],
                "raw_parquet_sha256": dataset_audit["raw_parquet_sha256"],
                "eligible_pool_source": dataset_audit["eligible_pool_source"],
                "eligible_pool_sha256": dataset_audit["eligible_pool_sha256"],
                "verified_1to1_e0a_manifest_match": dataset_audit.get("verified_1to1_e0a_manifest_match"),
                "slice_problem_indices": dataset_audit.get("slice_problem_indices"),
            },
            indent=2,
        )
        + "\n"
    )
    with (slice_dir / "dataset_manifest.jsonl").open("w") as sink:
        for p, rp in zip(problems, rendered_prompts, strict=True):
            sink.write(
                json.dumps(
                    {
                        **p,
                        "prompt_tokens": len(rp.token_ids),
                        "prompt_audit": rp.audit,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Check pending count so warm engine is only instantiated if at least one slice needs generation.
    completed = load_completed_trajectories(slice_dir / "trajectories.jsonl", token_dir=slice_dir / "token_data")
    pending_count = 0
    for temp in cfg.temperatures:
        for prob in problems:
            for r_idx in range(cfg.rollouts_per_problem):
                rid = make_request_id(prob["canon_id"], temp, r_idx)
                if rid not in completed or not (slice_dir / "token_data" / f"{rid}.npz").exists():
                    pending_count += 1

    return {
        "spec": spec,
        "cfg": cfg,
        "slice_dir": slice_dir,
        "problems": problems,
        "dataset_audit": dataset_audit,
        "tokenizer": tokenizer,
        "rendered_prompts": rendered_prompts,
        "prompt_audit_sample": prompt_audit_sample,
        "model_rev": model_rev,
        "git_rev": git_rev,
        "pending_count": pending_count,
    }


def run_slices(
    slice_names: list[str],
    *,
    repo_dir: Path,
    output_dir: str = "outputs/rlvr/e0c",
    run_id: str = "e0c_model_mode_v1",
    e0a_source_dir: str = DEFAULT_E0A_SOURCE_DIR,
    model_local_dir_override: str | None = None,
    max_model_len_override: int | None = None,
    max_num_seqs_override: int | None = None,
    max_num_batched_tokens_override: int | None = None,
    entropy_audit_override: int | None = None,
    gpu_memory_utilization: float | None = None,
) -> dict[str, dict]:
    """Run one or more Track 2 slices while reusing ONE warm vLLM engine per ``(model_local_dir, max_model_len)``
    and ONE PyTorch BF16 model load per ``model_local_dir`` for exact full-trajectory entropy audits.
    """
    import torch
    from transformers import AutoModelForCausalLM
    from vllm import LLM

    total_vram_gb = detect_gpu_vram_gb()
    git_rev = resolve_git_revision(repo_dir)
    all_problems, base_dataset_audit = load_and_verify_e0a_problems(
        repo_dir=repo_dir,
        e0a_source_dir=e0a_source_dir,
        sample_seed=42,
        unique_problems=32,
    )

    contexts: list[dict] = []
    for s_name in slice_names:
        if s_name not in TRACK2_SLICES:
            raise ValueError(f"Unknown slice {s_name!r}; valid slices: {sorted(TRACK2_SLICES)}")
        contexts.append(
            _prepare_slice_context(
                TRACK2_SLICES[s_name],
                repo_dir=repo_dir,
                all_problems=all_problems,
                base_dataset_audit=base_dataset_audit,
                git_rev=git_rev,
                output_dir=output_dir,
                run_id=run_id,
                model_local_dir_override=model_local_dir_override,
                max_model_len_override=max_model_len_override,
                max_num_seqs_override=max_num_seqs_override,
                max_num_batched_tokens_override=max_num_batched_tokens_override,
                entropy_audit_override=entropy_audit_override,
                gpu_memory_utilization=gpu_memory_utilization,
                total_vram_gb=total_vram_gb,
            )
        )

    # Group contexts by (model_local_dir, max_model_len) preserving first-seen order.
    engine_groups: dict[tuple[str, int], list[dict]] = {}
    for ctx in contexts:
        key = (ctx["cfg"].model_local_dir, int(ctx["cfg"].max_model_len))
        engine_groups.setdefault(key, []).append(ctx)

    summaries: dict[str, dict] = {}

    for (model_local_dir, max_model_len), group_ctxs in engine_groups.items():
        # Stage 1: Single warm vLLM engine across all slices sharing (model_local_dir, max_model_len)
        any_pending = any(c["pending_count"] > 0 for c in group_ctxs)
        shared_llm = None
        engine_init_s = 0.0
        if any_pending:
            engine_cfg = group_ctxs[0]["cfg"]
            # Use the largest max_num_seqs across slices sharing this warm engine.
            shared_max_num_seqs = max(int(c["cfg"].max_num_seqs) for c in group_ctxs)
            shared_batched = next(
                (c["cfg"].max_num_batched_tokens for c in group_ctxs if c["cfg"].max_num_batched_tokens is not None),
                None,
            )
            llm_kwargs = build_vllm_engine_kwargs(engine_cfg)
            llm_kwargs["max_num_seqs"] = shared_max_num_seqs
            if shared_batched is not None:
                llm_kwargs["max_num_batched_tokens"] = int(shared_batched)
            for c in group_ctxs:
                c["cfg"].max_num_seqs = shared_max_num_seqs
                c["cfg"].max_num_batched_tokens = shared_batched

            print(
                f"[E0-C] Starting SINGLE warm vLLM engine for {len(group_ctxs)} slice(s) "
                f"({[c['spec'].name for c in group_ctxs]}): model={model_local_dir}, "
                f"max_model_len={max_model_len}, max_num_seqs={shared_max_num_seqs}, "
                f"gpu_mem_util={llm_kwargs['gpu_memory_utilization']}, "
                f"max_num_batched_tokens={llm_kwargs.get('max_num_batched_tokens')}",
                flush=True,
            )
            t_init = time.perf_counter()
            shared_llm = LLM(**llm_kwargs)
            engine_init_s = time.perf_counter() - t_init
            print(f"[E0-C] Warm vLLM engine ready in {engine_init_s:.1f}s.", flush=True)

        try:
            for ctx in group_ctxs:
                trajs, gpu_prof = run_vllm_rollouts(
                    cfg=ctx["cfg"],
                    problems=ctx["problems"],
                    rendered_prompts=ctx["rendered_prompts"],
                    tokenizer=ctx["tokenizer"],
                    run_dir=ctx["slice_dir"],
                    llm=shared_llm,
                    shared_engine_init_s=engine_init_s,
                )
                (ctx["slice_dir"] / "gpu_profile.json").write_text(json.dumps(gpu_prof, indent=2) + "\n")
                ctx["trajectories"] = trajs
                ctx["gpu_profile"] = gpu_prof
        finally:
            if shared_llm is not None:
                shutdown_vllm_engine(shared_llm)
                shared_llm = None

        # Stage 2: Single PyTorch BF16 load across all slices in this group for exact logprob/entropy audit
        any_audit = any(int(c["cfg"].entropy_audit_trajectories_per_temp) > 0 for c in group_ctxs)
        pt_model = None
        if any_audit:
            print(
                f"[E0-C] Loading PyTorch BF16 model ONCE for entropy audit across {len(group_ctxs)} slice(s)...",
                flush=True,
            )
            torch.cuda.empty_cache()
            pt_model = AutoModelForCausalLM.from_pretrained(
                model_local_dir,
                torch_dtype=torch.bfloat16,
                device_map="cuda",
            )
            pt_model.eval()

        try:
            for ctx in group_ctxs:
                entropy_audit = run_pytorch_logprob_and_entropy_audit(
                    cfg=ctx["cfg"],
                    trajectories=ctx["trajectories"],
                    run_dir=ctx["slice_dir"],
                    max_audit_tokens=ctx["cfg"].entropy_audit_max_tokens,
                    model=pt_model,
                )
                summary = analyze_and_write_artifacts(
                    cfg=ctx["cfg"],
                    problems=ctx["problems"],
                    trajectories=ctx["trajectories"],
                    dataset_audit=ctx["dataset_audit"],
                    prompt_audit_sample=ctx["prompt_audit_sample"],
                    gpu_profile=ctx["gpu_profile"],
                    entropy_audit=entropy_audit,
                    run_dir=ctx["slice_dir"],
                    git_rev=ctx["git_rev"],
                    model_rev=ctx["model_rev"],
                )
                summaries[ctx["spec"].name] = summary
                print(f"[E0-C:{ctx['spec'].name}] Complete! Artifacts saved under {ctx['slice_dir']}", flush=True)
        finally:
            if pt_model is not None:
                del pt_model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    return summaries


def run_slice(
    spec: SliceSpec,
    *,
    repo_dir: Path,
    output_dir: str = "outputs/rlvr/e0c",
    run_id: str = "e0c_model_mode_v1",
    e0a_source_dir: str = DEFAULT_E0A_SOURCE_DIR,
    model_local_dir_override: str | None = None,
    max_model_len_override: int | None = None,
    max_num_seqs_override: int | None = None,
    max_num_batched_tokens_override: int | None = None,
    entropy_audit_override: int | None = None,
    gpu_memory_utilization: float | None = None,
) -> dict:
    """Execute one named Track 2 slice end-to-end."""
    return run_slices(
        [spec.name],
        repo_dir=repo_dir,
        output_dir=output_dir,
        run_id=run_id,
        e0a_source_dir=e0a_source_dir,
        model_local_dir_override=model_local_dir_override,
        max_model_len_override=max_model_len_override,
        max_num_seqs_override=max_num_seqs_override,
        max_num_batched_tokens_override=max_num_batched_tokens_override,
        entropy_audit_override=entropy_audit_override,
        gpu_memory_utilization=gpu_memory_utilization,
    )[spec.name]


def extend_slice_to_budget(
    slice_name: str,
    target_budget: int,
    *,
    repo_dir: Path,
    output_dir: str = "outputs/rlvr/e0c",
    run_id: str = "e0c_model_mode_v1",
    model_local_dir_override: str | None = None,
    max_model_len_override: int | None = None,
    max_num_seqs: int | None = None,
    max_num_batched_tokens: int | None = None,
    gpu_memory_utilization: float | None = None,
) -> dict:
    """Extend still-truncated trajectories of a completed Track 2 slice to ``target_budget``."""
    from vllm import LLM

    if slice_name not in TRACK2_SLICES:
        raise ValueError(f"Unknown slice {slice_name!r}; expected one of {sorted(TRACK2_SLICES)}")
    spec = TRACK2_SLICES[slice_name]
    if target_budget <= spec.max_new_tokens:
        raise ValueError(f"target_budget ({target_budget}) must exceed base budget ({spec.max_new_tokens})")

    out_root = Path(output_dir)
    if not out_root.is_absolute():
        out_root = repo_dir / out_root
    base_dir = out_root / run_id / slice_name
    if not (base_dir / "trajectories.jsonl").exists():
        raise FileNotFoundError(f"Base slice trajectories not found: {base_dir / 'trajectories.jsonl'}")

    ext_name = f"{slice_name}_ext_{target_budget}"
    ext_dir = out_root / run_id / ext_name
    ext_dir.mkdir(parents=True, exist_ok=True)

    model_local_dir = model_local_dir_override or spec.model_local_dir
    tokenizer = AutoTokenizer.from_pretrained(model_local_dir)
    stop_ids = verify_stop_token_ids(resolve_e0a_stop_tokens(model_local_dir, tokenizer), spec.prompt_family)
    _, end_think_tok_id = resolve_think_token_ids(tokenizer)

    base_trajs = list(load_completed_trajectories(base_dir / "trajectories.jsonl", base_dir / "token_data").values())
    state_by_id: dict[str, dict] = {r["request_id"]: dict(r) for r in base_trajs}

    # Resume any already-extended records in ext_dir.
    if (ext_dir / "extended_trajectories.jsonl").exists():
        already_ext = load_completed_trajectories(ext_dir / "extended_trajectories.jsonl", ext_dir / "token_data")
        state_by_id.update(already_ext)

    max_model_len = int(max_model_len_override) if max_model_len_override is not None else int(target_budget) + 1024
    hw = resolve_hardware_defaults(
        total_vram_gb=detect_gpu_vram_gb(),
        max_model_len=max_model_len,
        prompt_family=spec.prompt_family,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
    )
    e0b_cfg = E0BConfig(
        experiment_id="e0c_slice_budget_extension",
        run_id=ext_name,
        e0a_source_dir=str(base_dir),
        output_dir=str(out_root / run_id),
        model_checkpoint=spec.model_checkpoint,
        model_local_dir=model_local_dir,
        model_revision=resolve_model_revision(Path(model_local_dir), spec.model_checkpoint),
        prompt_family=spec.prompt_family,
        gpu_memory_utilization=hw["gpu_memory_utilization"],
        target_temperatures=[float(spec.temperature)],
        base_budget=int(spec.max_new_tokens),
        stage_budgets=[int(target_budget)],
        top_p=float(spec.top_p),
        top_k=int(spec.top_k),
        rollouts_per_problem=int(spec.rollouts_per_problem),
    )

    target_req_ids = sorted(state_by_id.keys())
    pending_count = sum(
        1 for rid in target_req_ids if state_by_id[rid]["truncated"] and int(state_by_id[rid]["response_tokens"]) < target_budget
    )
    print(
        f"[E0-C-Ext:{ext_name}] {pending_count}/{len(target_req_ids)} trajectories truncated at <{target_budget} "
        f"(prompt_family={spec.prompt_family}, stop_ids={stop_ids}, hw={hw})",
        flush=True,
    )

    stage_profile: dict = {"n_extended": 0, "wall_clock_s": 0.0}
    if pending_count > 0:
        llm_kwargs = dict(
            model=model_local_dir,
            dtype="bfloat16",
            kv_cache_dtype="auto",
            logprobs_mode="raw_logprobs",
            generation_config="vllm",
            enable_prefix_caching=True,
            enforce_eager=False,
            tensor_parallel_size=1,
            max_model_len=max_model_len,
            max_num_seqs=hw["max_num_seqs"],
            gpu_memory_utilization=hw["gpu_memory_utilization"],
            max_logprobs=20,
            async_scheduling=False,
        )
        if hw["max_num_batched_tokens"] is not None:
            llm_kwargs["max_num_batched_tokens"] = hw["max_num_batched_tokens"]
        llm = LLM(**llm_kwargs)
        try:
            stage_profile = extend_requests_to_budget(
                llm=llm,
                cfg=e0b_cfg,
                target_req_ids=target_req_ids,
                target_budget=int(target_budget),
                state_by_id=state_by_id,
                e0a_dir=base_dir,
                run_dir=ext_dir,
                tokenizer=tokenizer,
                stop_ids=stop_ids,
                end_think_tok_id=end_think_tok_id,
                max_model_len=max_model_len,
                stage_label=f"ext_{target_budget}",
            )
        finally:
            shutdown_vllm_engine(llm)

    final_trajs = [state_by_id[rid] for rid in sorted(state_by_id.keys())]
    with (ext_dir / "trajectories_merged.jsonl").open("w") as sink:
        for rec in final_trajs:
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n_total = len(final_trajs)
    n_corr = sum(1 for r in final_trajs if r["correct"])
    n_trunc = sum(1 for r in final_trajs if r["truncated"])
    tot_tok = sum(int(r["response_tokens"]) for r in final_trajs)
    ext_summary = {
        "slice_name": slice_name,
        "extension_name": ext_name,
        "base_budget": int(spec.max_new_tokens),
        "target_budget": int(target_budget),
        "prompt_family": spec.prompt_family,
        "stop_token_ids": stop_ids,
        "n_trajectories": n_total,
        "pass_at_1": round(n_corr / max(n_total, 1), 4),
        "truncation_rate": round(n_trunc / max(n_total, 1), 4),
        "completed_accuracy": round(
            sum(1 for r in final_trajs if r["correct"] and not r["truncated"])
            / max(1, sum(1 for r in final_trajs if not r["truncated"])),
            4,
        ),
        "total_generated_tokens": int(tot_tok),
        "verified_correct_per_million_tokens": round(n_corr / max(tot_tok / 1_000_000.0, 1e-9), 2),
        "stage_profile": stage_profile,
    }
    (ext_dir / "summary.json").write_text(json.dumps(ext_summary, indent=2) + "\n")
    print(f"[E0-C-Ext:{ext_name}] Done: {ext_summary}", flush=True)
    return ext_summary


# ---------------------------------------------------------------------------
# Cross-Model / Cross-Mode Aggregation & Paired Bootstrap Analysis
# ---------------------------------------------------------------------------

def _group_metrics_by_canon(trajectories: list[dict], *, temperature_filter: float | None = None) -> dict[str, dict]:
    by_cid: dict[str, list[dict]] = defaultdict(list)
    for tr in trajectories:
        if temperature_filter is not None and abs(float(tr["temperature"]) - float(temperature_filter)) > 1e-6:
            continue
        by_cid[str(tr["canon_id"])].append(tr)
    out: dict[str, dict] = {}
    for cid, grp in by_cid.items():
        grp_s = sorted(grp, key=lambda x: int(x["rollout_index"]))
        g = len(grp_s)
        c = sum(1 for x in grp_s if x["correct"])
        out[cid] = {
            "g": g,
            "c": c,
            "solvability": c / g,
            "pass_at_4": pass_at_k_unbiased(g, c, 4) if g >= 4 else None,
            "pass_at_g": pass_at_k_unbiased(g, c, g),
            "mean_len": statistics.mean(int(x["response_tokens"]) for x in grp_s),
            "trunc_rate": sum(1 for x in grp_s if x["truncated"]) / g,
        }
    return out


def compute_paired_comparison(
    name_a: str,
    groups_a: dict[str, dict],
    name_b: str,
    groups_b: dict[str, dict],
    *,
    n_resamples: int = 5000,
    seed: int = 42,
) -> dict:
    """Compute paired per-problem bootstrap comparison (A minus B) over shared ``canon_id``s."""
    shared = sorted(set(groups_a.keys()) & set(groups_b.keys()))
    if not shared:
        return {"pair": f"{name_a}_minus_{name_b}", "n_shared_problems": 0}

    solv_diffs = [groups_a[c]["solvability"] - groups_b[c]["solvability"] for c in shared]
    len_diffs = [groups_a[c]["mean_len"] - groups_b[c]["mean_len"] for c in shared]
    trunc_diffs = [groups_a[c]["trunc_rate"] - groups_b[c]["trunc_rate"] for c in shared]

    wins_a = sum(1 for d in solv_diffs if d > 1e-12)
    wins_b = sum(1 for d in solv_diffs if d < -1e-12)
    ties = len(solv_diffs) - wins_a - wins_b
    ci_lo, ci_hi = paired_bootstrap_ci(solv_diffs, n_resamples=n_resamples, alpha=0.05, seed=seed)

    p4_a = [groups_a[c]["pass_at_4"] for c in shared]
    p4_b = [groups_b[c]["pass_at_4"] for c in shared]
    if all(v is not None for v in p4_a) and all(v is not None for v in p4_b):
        p4_diffs = [float(a) - float(b) for a, b in zip(p4_a, p4_b, strict=True)]
        p4_ci_lo, p4_ci_hi = paired_bootstrap_ci(p4_diffs, n_resamples=n_resamples, alpha=0.05, seed=seed)
        p4_mean = round(statistics.mean(p4_diffs), 4)
        p4_ci = [round(p4_ci_lo, 4), round(p4_ci_hi, 4)]
    else:
        p4_mean = None
        p4_ci = None

    return {
        "pair": f"{name_a}_minus_{name_b}",
        "slice_a": name_a,
        "slice_b": name_b,
        "n_shared_problems": len(shared),
        "mean_solvability_diff": round(statistics.mean(solv_diffs), 4),
        "std_solvability_diff": round(statistics.stdev(solv_diffs), 4) if len(solv_diffs) > 1 else 0.0,
        "std_diff_ddof": 1,
        "bootstrap_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "wins_a": wins_a,
        "ties": ties,
        "wins_b": wins_b,
        "mean_pass_at_4_diff": p4_mean,
        "pass_at_4_bootstrap_ci95": p4_ci,
        "mean_length_diff_tokens": round(statistics.mean(len_diffs), 1),
        "mean_truncation_diff": round(statistics.mean(trunc_diffs), 4),
    }


def _extract_row_from_e0a_temp_summary(
    label: str,
    model: str,
    prompt_family: str,
    temp_summary: dict,
    *,
    top_p: float,
    top_k: int,
    budget: int,
    entropy_semantics: dict | None = None,
) -> dict:
    comp = temp_summary["competence"]
    ls = temp_summary["learning_signal"]
    rb = temp_summary["reasoning_behavior"]
    sd = temp_summary["sampling_diagnostics"]
    sc = temp_summary["systems_and_compute"]
    ent_sub = sd.get("exact_entropy_diagnostic_subset") or {}
    return {
        "label": label,
        "model": model,
        "prompt_family": prompt_family,
        "temperature": float(temp_summary["temperature"]),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "budget": int(budget),
        "n_problems": int(temp_summary["n_problems"]),
        "n_trajectories": int(temp_summary["n_trajectories"]),
        "pass_at_1": comp["pass_at_1"],
        "pass_at_4": comp["pass_at_4"],
        "pass_at_g": comp["pass_at_g"],
        "completed_accuracy": comp["completed_accuracy"],
        "truncation_rate": rb["truncation_rate"],
        "all_incorrect_frac": comp["all_incorrect_frac"],
        "mixed_outcome_frac": comp["mixed_outcome_frac"],
        "all_correct_frac": comp["all_correct_frac"],
        "rloo_informative_frac": ls["rloo_informative_group_frac"],
        "candidate_pkpo_informative_frac": ls["candidate_pkpo_informative_group_frac"],
        "zerosum_pkpo_informative_frac": ls["zerosum_pkpo_informative_group_frac"],
        "length_mean": rb["length_mean"],
        "length_median": rb["length_median"],
        "length_p90": rb["length_p90"],
        "think_tokens_mean": rb["think_tokens_mean"],
        "answer_tokens_mean": rb.get("answer_tokens_mean", rb.get("answer_tokens_mean_given_end_think", 0.0)),
        "end_think_rate": rb["end_think_rate"],
        "think_open_rate": rb.get("think_open_rate"),
        "omitted_think_in_thinking_mode_rate": rb.get("omitted_think_in_thinking_mode_rate"),
        "mean_rep4": rb["mean_rep4"],
        "reflection_cue_rate": rb["reflection_cue_rate"],
        "strategy_switch_cue_rate": rb["strategy_switch_cue_rate"],
        "mean_distinct_answers": rb["mean_distinct_extracted_answers_per_problem"],
        "correct_per_million_tokens": sc["verified_correct_per_million_tokens"],
        "total_generated_tokens": sc["total_generated_tokens"],
        "wall_clock_s": sc["wall_clock_s"],
        "aggregate_gen_tok_s": sc["aggregate_gen_tok_s"],
        "peak_vram_mb": sc["peak_vram_mb"],
        "mean_surprisal_nats": sd["mean_token_surprisal_nats"],
        "exact_raw_entropy_nats": ent_sub.get("exact_raw_categorical_entropy_nats"),
        "exact_temp_entropy_nats": ent_sub.get("exact_temp_categorical_entropy_nats"),
        "logprobs_semantics": entropy_semantics or sd.get("logprobs_semantics_verified"),
    }


def analyze_track2(
    *,
    repo_dir: Path,
    output_dir: str = "outputs/rlvr/e0c",
    run_id: str = "e0c_model_mode_v1",
    e0a_source_dir: str = DEFAULT_E0A_SOURCE_DIR,
    e0b_source_dir: str = DEFAULT_E0B_SOURCE_DIR,
) -> dict:
    """Combine all completed Track 2 slices + DeepSeek E0-A/E0-B into paired comparisons & report."""
    out_root = Path(output_dir)
    if not out_root.is_absolute():
        out_root = repo_dir / out_root
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    full_groups: dict[str, dict[str, dict]] = {}
    parity_rows: list[dict] = []
    parity_trajs_by_name: dict[str, list[dict]] = {}

    # 1. Load DeepSeek-R1-Distill-Qwen-1.5B E0-A baselines (T=0.60, T=1.00 @ 8,192)
    e0a_dir = Path(e0a_source_dir)
    if not e0a_dir.is_absolute():
        e0a_dir = repo_dir / e0a_dir
    if (e0a_dir / "summary.json").exists() and (e0a_dir / "trajectories.jsonl").exists():
        e0a_sum = json.loads((e0a_dir / "summary.json").read_text())
        e0a_trajs = [json.loads(l) for l in (e0a_dir / "trajectories.jsonl").read_text().splitlines() if l.strip()]
        for tk in ("0.60", "1.00"):
            if tk in e0a_sum.get("by_temperature", {}):
                label = f"deepseek_r1_1p5b_T{tk}_8k"
                rows.append(
                    _extract_row_from_e0a_temp_summary(
                        label=label,
                        model=e0a_sum["model_checkpoint"],
                        prompt_family="deepseek_r1",
                        temp_summary=e0a_sum["by_temperature"][tk],
                        top_p=0.95,
                        top_k=-1,
                        budget=8192,
                        entropy_semantics=e0a_sum.get("entropy_audit", {}).get("verified_logprobs_semantics"),
                    )
                )
                full_groups[label] = _group_metrics_by_canon(e0a_trajs, temperature_filter=float(tk))

    # 2. Load DeepSeek E0-B 12k/16k summary points if present
    e0b_refs: list[dict] = []
    e0b_dir = Path(e0b_source_dir)
    if not e0b_dir.is_absolute():
        e0b_dir = repo_dir / e0b_dir
    if (e0b_dir / "budget_curves.json").exists():
        bc = json.loads((e0b_dir / "budget_curves.json").read_text())
        for tk in ("0.60", "1.00"):
            t_dict = bc.get("by_temperature", {}).get(tk, {})
            for b_str in ("12288", "16384"):
                if b_str in t_dict:
                    pt = t_dict[b_str]
                    e0b_refs.append(
                        {
                            "label": f"deepseek_r1_1p5b_T{tk}_{int(b_str)//1024}k",
                            "temperature": float(tk),
                            "budget": int(b_str),
                            "pass_at_1": pt.get("pass_at_1"),
                            "pass_at_4": pt.get("pass_at_4"),
                            "pass_at_8": pt.get("pass_at_g"),
                            "completed_accuracy": pt.get("completed_accuracy"),
                            "truncation_rate": pt.get("truncation_rate"),
                            "rloo_informative_frac": pt.get("rloo_informative_group_frac"),
                            "zerosum_pkpo_informative_frac": pt.get("zerosum_pkpo_informative_group_frac"),
                            "length_mean": pt.get("length_mean"),
                            "correct_per_million_tokens": pt.get("verified_correct_per_million_tokens"),
                        }
                    )

    # 3. Scan completed Track 2 slices under run_dir
    ordered_names = list(TRACK2_SLICES.keys()) + sorted(
        d.name for d in run_dir.iterdir() if d.is_dir() and d.name not in TRACK2_SLICES
    )
    seen_dirs: set[str] = set()
    for name in ordered_names:
        if name in seen_dirs:
            continue
        seen_dirs.add(name)
        sdir = run_dir / name
        if not (sdir / "summary.json").exists() or not (sdir / "trajectories.jsonl").exists():
            continue
        s_sum = json.loads((sdir / "summary.json").read_text())
        s_trajs = [json.loads(l) for l in (sdir / "trajectories.jsonl").read_text().splitlines() if l.strip()]
        t_keys = list(s_sum.get("by_temperature", {}).keys())
        if not t_keys:
            continue
        tk = t_keys[0]
        samp = s_sum.get("sampling", {})
        spec = TRACK2_SLICES.get(name)
        row = _extract_row_from_e0a_temp_summary(
            label=name,
            model=s_sum.get("model_checkpoint", DEFAULT_QWEN3_CHECKPOINT),
            prompt_family=s_sum.get("prompt_family", spec.prompt_family if spec else "unknown"),
            temp_summary=s_sum["by_temperature"][tk],
            top_p=float(samp.get("top_p", spec.top_p if spec else 0.95)),
            top_k=int(samp.get("top_k", spec.top_k if spec else -1)),
            budget=int(samp.get("max_new_tokens", spec.max_new_tokens if spec else 8192)),
            entropy_semantics=s_sum.get("entropy_audit", {}).get("verified_logprobs_semantics"),
        )
        if row["n_problems"] == 32:
            rows.append(row)
            full_groups[name] = _group_metrics_by_canon(s_trajs)
        else:
            parity_rows.append(row)
        parity_trajs_by_name[name] = s_trajs

    # 4. Paired bootstrap comparisons
    paired: dict[str, dict] = {}
    deepseek_keys = [k for k in full_groups if k.startswith("deepseek_")]
    qwen_keys = [k for k in full_groups if not k.startswith("deepseek_")]

    for qk in qwen_keys:
        for dk in deepseek_keys:
            comp = compute_paired_comparison(qk, full_groups[qk], dk, full_groups[dk])
            paired[comp["pair"]] = comp

    for i in range(len(qwen_keys)):
        for j in range(i + 1, len(qwen_keys)):
            qa, qb = qwen_keys[i], qwen_keys[j]
            comp = compute_paired_comparison(qa, full_groups[qa], qb, full_groups[qb])
            paired[comp["pair"]] = comp

    # 5. Automatic cross-device parity comparison if both parity_5060ti and qwen3_think_matched_T0.60 exist
    cross_device_parity: dict | None = None
    if "qwen3_think_parity_5060ti" in parity_trajs_by_name and "qwen3_think_matched_T0.60" in parity_trajs_by_name:
        t5060 = parity_trajs_by_name["qwen3_think_parity_5060ti"]
        cids = {t["canon_id"] for t in t5060}
        t5090_sub = [
            t
            for t in parity_trajs_by_name["qwen3_think_matched_T0.60"]
            if t["canon_id"] in cids and int(t["rollout_index"]) < 4
        ]
        if len(t5090_sub) == len(t5060):
            g5060 = _group_metrics_by_canon(t5060)
            g5090 = _group_metrics_by_canon(t5090_sub)
            cross_device_parity = {
                "n_trajectories": len(t5060),
                "5060ti_pass_at_1": round(sum(t["correct"] for t in t5060) / len(t5060), 4),
                "5090_pass_at_1": round(sum(t["correct"] for t in t5090_sub) / len(t5090_sub), 4),
                "5060ti_mean_len": round(statistics.mean(t["response_tokens"] for t in t5060), 1),
                "5090_mean_len": round(statistics.mean(t["response_tokens"] for t in t5090_sub), 1),
                "5060ti_trunc_rate": round(sum(t["truncated"] for t in t5060) / len(t5060), 4),
                "5090_trunc_rate": round(sum(t["truncated"] for t in t5090_sub) / len(t5090_sub), 4),
                "paired_5090_minus_5060ti": compute_paired_comparison(
                    "5090_subset", g5090, "5060ti_parity", g5060
                ),
            }

    (run_dir / "paired_model_comparison.json").write_text(json.dumps(paired, indent=2) + "\n")
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "git_revision": resolve_git_revision(repo_dir).strip(),
        "full_32_problem_slices": rows,
        "deepseek_e0b_budget_references": e0b_refs,
        "parity_slices": parity_rows,
        "cross_device_parity": cross_device_parity,
        "paired_model_comparisons": paired,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (run_dir / "report.md").write_text(_render_track2_report(summary))
    print(f"[E0-C:analyze] Wrote summary.json, paired_model_comparison.json, and report.md under {run_dir}", flush=True)
    return summary


def _render_track2_report(summary: dict) -> str:
    lines = [
        f"# Track 2 (E0-C) Model & Mode Qualification Report (`{summary['run_id']}`)",
        "",
        f"- **Generated (UTC):** `{summary['generated_at_utc']}`",
        f"- **Git Revision:** `{summary['git_revision']}`",
        "",
        "## Full 32-Problem Matrix (`G=8`, `256` Trajectories per Slice @ `8,192` Cap)",
        "",
        "| Slice | Mode | T / p / k | Pass@1 | Pass@4 | Pass@8 | Comp Acc | Trunc | RLOO Inf | 0-Sum PKPO Inf | Len Mean/Med/P90 | rep4 | Corr/1M tok |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for r in summary["full_32_problem_slices"]:
        k_str = "off" if r["top_k"] == -1 else str(r["top_k"])
        p4 = f"{r['pass_at_4']*100:.2f}%" if r["pass_at_4"] is not None else "n/a"
        lines.append(
            f"| `{r['label']}` | `{r['prompt_family']}` | `{r['temperature']:.2f}/{r['top_p']:.2f}/{k_str}` | "
            f"{r['pass_at_1']*100:.2f}% | {p4} | {r['pass_at_g']*100:.2f}% | "
            f"{r['completed_accuracy']*100:.2f}% | {r['truncation_rate']*100:.1f}% | "
            f"{r['rloo_informative_frac']*100:.1f}% | {r['zerosum_pkpo_informative_frac']*100:.1f}% | "
            f"{r['length_mean']:.0f}/{r['length_median']:.0f}/{r['length_p90']:.0f} | "
            f"{r['mean_rep4']:.4f} | {r['correct_per_million_tokens']:.1f} |"
        )

    if summary["deepseek_e0b_budget_references"]:
        lines.extend(
            [
                "",
                "## DeepSeek-R1-Distill-Qwen-1.5B E0-B Extended Budget References",
                "",
                "| Reference | Budget | Pass@1 | Pass@4 | Pass@8 | Comp Acc | Trunc | RLOO Inf | 0-Sum PKPO Inf | Mean Len | Corr/1M tok |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for e in summary["deepseek_e0b_budget_references"]:
            lines.append(
                f"| `{e['label']}` | {e['budget']:,} | {(e['pass_at_1'] or 0)*100:.2f}% | "
                f"{(e['pass_at_4'] or 0)*100:.2f}% | {(e['pass_at_8'] or 0)*100:.2f}% | "
                f"{(e['completed_accuracy'] or 0)*100:.2f}% | {(e['truncation_rate'] or 0)*100:.1f}% | "
                f"{(e['rloo_informative_frac'] or 0)*100:.1f}% | {(e['zerosum_pkpo_informative_frac'] or 0)*100:.1f}% | "
                f"{e['length_mean']:.0f} | {e['correct_per_million_tokens']:.1f} |"
            )

    if summary["paired_model_comparisons"]:
        lines.extend(
            [
                "",
                "## Paired Per-Problem Bootstrap Comparisons (`n=32`, 5,000 Resamples)",
                "",
                "| Pair (`A - B`) | Mean Solv Diff | 95% Bootstrap CI | Wins A / Ties / Wins B | Pass@4 Diff (95% CI) | Mean Len Diff (tok) |",
                "|---|---:|---|---|---|---:|",
            ]
        )
        for pair_key, pc in summary["paired_model_comparisons"].items():
            ci = pc["bootstrap_ci95"]
            p4_s = (
                f"{pc['mean_pass_at_4_diff']:+.4f} (`[{pc['pass_at_4_bootstrap_ci95'][0]:+.4f}, {pc['pass_at_4_bootstrap_ci95'][1]:+.4f}]`)"
                if pc.get("mean_pass_at_4_diff") is not None
                else "n/a"
            )
            lines.append(
                f"| `{pair_key}` | {pc['mean_solvability_diff']:+.4f} | "
                f"`[{ci[0]:+.4f}, {ci[1]:+.4f}]` | "
                f"{pc['wins_a']} / {pc['ties']} / {pc['wins_b']} | {p4_s} | "
                f"{pc['mean_length_diff_tokens']:+.1f} |"
            )

    if summary["parity_slices"]:
        lines.extend(
            [
                "",
                "## Local Cross-Device Parity Reference Slice(s)",
                "",
                "| Slice | Mode | Problems × G | Pass@1 | Pass@4 | Comp Acc | Trunc | Len Mean/Med/P90 | Think Mean | `</think>` | Omitted `<think>` | rep4 | Wall (s) | Tok/s | Peak VRAM (MB) |",
                "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in summary["parity_slices"]:
            g = r["n_trajectories"] // max(r["n_problems"], 1)
            p4 = f"{r['pass_at_4']*100:.2f}%" if r["pass_at_4"] is not None else "n/a"
            om = f"{(r['omitted_think_in_thinking_mode_rate'] or 0)*100:.1f}%"
            lines.append(
                f"| `{r['label']}` | `{r['prompt_family']}` | `{r['n_problems']}×{g}` | "
                f"{r['pass_at_1']*100:.2f}% | {p4} | {r['completed_accuracy']*100:.2f}% | "
                f"{r['truncation_rate']*100:.1f}% | {r['length_mean']:.0f}/{r['length_median']:.0f}/{r['length_p90']:.0f} | "
                f"{r['think_tokens_mean']:.0f} | {r['end_think_rate']*100:.1f}% | {om} | "
                f"{r['mean_rep4']:.4f} | {r['wall_clock_s']} | {r['aggregate_gen_tok_s']} | {r['peak_vram_mb']} |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Track 2 (E0-C) Modular Model & Mode Qualification Runner.")
    ap.add_argument("--slices", nargs="*", default=[], help="Named slices to execute.")
    ap.add_argument("--list-slices", action="store_true", help="List available named slices and exit.")
    ap.add_argument("--analyze", action="store_true", help="Aggregate completed slices and compute paired comparisons.")
    ap.add_argument("--extend-slice", default="", help="Extend truncated trajectories of a completed slice.")
    ap.add_argument("--target-budget", type=int, default=12288, help="Target token budget for --extend-slice.")
    ap.add_argument("--output-dir", default="outputs/rlvr/e0c")
    ap.add_argument("--run-id", default="e0c_model_mode_v1")
    ap.add_argument("--e0a-source-dir", default=DEFAULT_E0A_SOURCE_DIR)
    ap.add_argument("--e0b-source-dir", default=DEFAULT_E0B_SOURCE_DIR)
    ap.add_argument("--model-local-dir", default=None, help="Optional override for Qwen3 model local path.")
    ap.add_argument("--max-model-len", type=int, default=None, help="Optional override for vLLM max_model_len.")
    ap.add_argument("--max-num-seqs", type=int, default=None, help="Optional override for vLLM max_num_seqs (auto-tuned by GPU VRAM if omitted).")
    ap.add_argument("--max-num-batched-tokens", type=int, default=None, help="Optional override for vLLM max_num_batched_tokens (auto-tuned on >=24GB GPUs).")
    ap.add_argument("--entropy-audit-per-temp", type=int, default=None, help="Optional override for PyTorch audit count.")
    ap.add_argument("--gpu-memory-utilization", type=float, default=None, help="Optional override for vLLM gpu_memory_utilization (0.85 on 16GB, 0.90 on >=24GB).")
    args = ap.parse_args()

    if args.list_slices:
        for name, spec in TRACK2_SLICES.items():
            n_p = len(spec.problem_indices) if spec.problem_indices is not None else 32
            print(
                f"{name:36s} | {spec.prompt_family:17s} | T={spec.temperature:.2f} p={spec.top_p:.2f} "
                f"k={spec.top_k:2d} | {n_p}x{spec.rollouts_per_problem}={n_p*spec.rollouts_per_problem:3d} | "
                f"{spec.phase_tag}"
            )
        return

    repo_dir = Path(__file__).resolve().parent.parent

    if args.slices:
        for s_name in args.slices:
            if s_name not in TRACK2_SLICES:
                raise SystemExit(f"Unknown slice {s_name!r}. Valid slices: {sorted(TRACK2_SLICES)}")
        run_slices(
            list(args.slices),
            repo_dir=repo_dir,
            output_dir=args.output_dir,
            run_id=args.run_id,
            e0a_source_dir=args.e0a_source_dir,
            model_local_dir_override=args.model_local_dir,
            max_model_len_override=args.max_model_len,
            max_num_seqs_override=args.max_num_seqs,
            max_num_batched_tokens_override=args.max_num_batched_tokens,
            entropy_audit_override=args.entropy_audit_per_temp,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )

    if args.extend_slice:
        extend_slice_to_budget(
            args.extend_slice,
            target_budget=args.target_budget,
            repo_dir=repo_dir,
            output_dir=args.output_dir,
            run_id=args.run_id,
            model_local_dir_override=args.model_local_dir,
            max_model_len_override=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )

    if args.analyze:
        analyze_track2(
            repo_dir=repo_dir,
            output_dir=args.output_dir,
            run_id=args.run_id,
            e0a_source_dir=args.e0a_source_dir,
            e0b_source_dir=args.e0b_source_dir,
        )


if __name__ == "__main__":
    main()
