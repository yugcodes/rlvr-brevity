"""Unit tests for standalone RLVR training stack (advantages, loss/trainer, 3-domain data, resume)."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from rlvr.advantages import (
    RLVR_ARMS,
    compute_brevity_advantages,
    compute_brevity_bonuses,
    compute_candidate_pkpo_advantages,
    compute_rloo_advantages,
    compute_rlvr_group_advantages,
    compute_zerosum_pkpo_advantages,
    decompose_brevity_advantages,
)
from rlvr.rlvr_trainer import RlvrRollout, RlvrTrainer, build_response_batch
from rlvr.rollout_engine import build_rollout_engine_kwargs
from rlvr.train import (
    atomic_truncate_jsonl_before_step,
    build_arg_parser,
    compute_milestone_steps,
    get_batch_for_step,
    make_step_rollout_seeds,
)
from rlvr.train_data import (
    MultiDomainVerifierPool,
    build_epoch_stream,
    interleave_equal_domains,
    verify_multi_domain_batch,
)


class _ToyBackbone(nn.Module):
    def __init__(self, vocab: int, dim: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = torch.tanh(self.proj(self.embed_tokens(input_ids)))
        return (h,)


class _ToyCausalLM(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16, tied: bool = True):
        super().__init__()
        self.model = _ToyBackbone(vocab, dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        if tied:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        (h,) = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)
        logits = self.lm_head(h)

        class _Out:
            pass

        o = _Out()
        o.logits = logits
        return o


def _make_toy_rollouts(policy_version: int = 0) -> list[RlvrRollout]:
    return [
        RlvrRollout(
            problem_id="p0",
            domain_key="math_deepscaler",
            group_index=0,
            rollout_index=0,
            prompt_ids=(1, 2, 3),
            response_ids=(4, 5, 6, 7),
            response_text="4 5 6 7",
            finish_reason="stop",
            policy_version=policy_version,
            seed=10,
        ),
        RlvrRollout(
            problem_id="p0",
            domain_key="math_deepscaler",
            group_index=0,
            rollout_index=1,
            prompt_ids=(1, 2, 3),
            response_ids=(8, 9, 10, 11, 12, 13, 14),
            response_text="8 9 10 11 12 13 14",
            finish_reason="stop",
            policy_version=policy_version,
            seed=11,
        ),
        RlvrRollout(
            problem_id="p1",
            domain_key="logic_countdown",
            group_index=1,
            rollout_index=0,
            prompt_ids=(2, 3),
            response_ids=(15, 16, 17),
            response_text="15 16 17",
            finish_reason="stop",
            policy_version=policy_version,
            seed=12,
        ),
    ]


class TestRlvrAdvantages(unittest.TestCase):
    def test_pkpo_estimators_exact_analytical_unbiasedness(self) -> None:
        """Both CandPKPO and ZSumPKPO must match k*(1-p)^(k-1) identically for every p in (0, 1)."""
        g = 8
        for k in (1, 2, 4):
            for p in (0.10, 0.25, 0.50, 0.75, 0.90):
                expected = k * ((1.0 - p) ** (k - 1))
                for fn in (compute_candidate_pkpo_advantages, compute_zerosum_pkpo_advantages):
                    m = 0.0
                    for c_minus in range(g):
                        prob_sib = (
                            math.comb(g - 1, c_minus)
                            * (p**c_minus)
                            * ((1.0 - p) ** (g - 1 - c_minus))
                        )
                        a_pos = fn([1] * (c_minus + 1) + [0] * (g - 1 - c_minus), k=k)[0]
                        a_neg = fn([1] * c_minus + [0] * (g - c_minus), k=k)[-1]
                        m += prob_sib * (a_pos - a_neg)
                    self.assertAlmostEqual(
                        m, expected, places=12, msg=f"{fn.__name__} k={k} p={p}"
                    )

    def test_brevity_bonuses_and_zero_sum_loo_advantages(self) -> None:
        # Easy group: 7 correct (six at 3K, one at 9K) + 1 wrong at 4K -> 9K gets NEGATIVE brevity advantage
        rewards_easy = [1, 1, 1, 1, 1, 1, 1, 0]
        lengths_easy = [3072, 3072, 3072, 3072, 3072, 3072, 9216, 4096]
        bonuses_easy = compute_brevity_bonuses(rewards_easy, lengths_easy, max_length=12288)
        self.assertAlmostEqual(bonuses_easy[0], 0.75, places=12)
        self.assertAlmostEqual(bonuses_easy[6], 0.25, places=12)
        self.assertEqual(bonuses_easy[7], 0.0)

        adv_easy = compute_brevity_advantages(rewards_easy, lengths_easy, max_length=12288)
        self.assertAlmostEqual(sum(adv_easy), 0.0, places=12)
        self.assertGreater(adv_easy[0], 0.0)
        self.assertLess(adv_easy[6], 0.0)
        self.assertGreater(adv_easy[6], adv_easy[7])  # 9K correct STILL strictly above incorrect

        # Hard group: 1 correct at 9K + 7 wrong -> 9K gets POSITIVE brevity advantage
        rewards_hard = [1, 0, 0, 0, 0, 0, 0, 0]
        lengths_hard = [9216, 3072, 5000, 7000, 4000, 8000, 6000, 5000]
        adv_hard = compute_brevity_advantages(rewards_hard, lengths_hard, max_length=12288)
        self.assertAlmostEqual(sum(adv_hard), 0.0, places=12)
        self.assertAlmostEqual(adv_hard[0], 0.25, places=12)
        self.assertTrue(all(a < 0.0 for a in adv_hard[1:]))

        # Incorrect lengths must NEVER affect any brevity bonus or advantage
        lengths_hard_alt = [9216, 100, 12288, 12288, 50, 12000, 1, 12288]
        adv_alt = compute_brevity_advantages(rewards_hard, lengths_hard_alt, max_length=12288)
        for a, b in zip(adv_hard, adv_alt, strict=True):
            self.assertAlmostEqual(a, b, places=12)

    def test_four_arm_advantage_dispatcher_contract(self) -> None:
        self.assertEqual(len(RLVR_ARMS), 4)
        rewards = [1, 1, 0, 0, 0, 0, 0, 0]
        lengths = [3072, 9216, 4096, 4096, 4096, 4096, 4096, 4096]

        a1 = compute_rlvr_group_advantages(
            rewards, lengths, arm="arm1_rloo", max_length=12288, brevity_lambda=0.0
        )
        a2 = compute_rlvr_group_advantages(
            rewards, lengths, arm="arm2_pkpo", max_length=12288, brevity_lambda=0.0
        )
        a3 = compute_rlvr_group_advantages(
            rewards, lengths, arm="arm3_rloo_brevity", max_length=12288, brevity_lambda=0.5
        )
        a4 = compute_rlvr_group_advantages(
            rewards, lengths, arm="arm4_pkpo_brevity", max_length=12288, brevity_lambda=0.5
        )

        for res in (a1, a2, a3, a4):
            self.assertAlmostEqual(sum(res["total_advantages"]), 0.0, places=12)
        for x, y in zip(a1["succ_advantages"], compute_rloo_advantages(rewards), strict=True):
            self.assertAlmostEqual(x, y, places=12)
        for x, y in zip(
            a2["succ_advantages"], compute_zerosum_pkpo_advantages(rewards, k=4), strict=True
        ):
            self.assertAlmostEqual(x, y, places=12)
        # At c=2, PKPO gives 2.0x stronger correctness weight than RLOO (+1.7143 vs +0.8571)
        self.assertAlmostEqual(a2["succ_advantages"][0], 2.0 * a1["succ_advantages"][0], places=12)
        self.assertGreater(a3["total_advantages"][0], a3["total_advantages"][1])
        self.assertGreater(a4["total_advantages"][0], a4["total_advantages"][1])
        self.assertGreater(a4["total_advantages"][1], a3["total_advantages"][1])

        with self.assertRaises(ValueError):
            compute_rlvr_group_advantages(
                rewards, lengths, arm="arm1_rloo", max_length=12288, brevity_lambda=0.2
            )
        with self.assertRaises(ValueError):
            compute_rlvr_group_advantages(
                rewards, lengths, arm="arm3_rloo_brevity", max_length=12288, brevity_lambda=0.0
            )

    def test_brevity_two_term_decomposition_exact_across_all_counts(self) -> None:
        """Verify A_i^{brev} == f_bar_c * A_i^{RLOO} + (G/(G-1)) * r_i * (f_i - f_bar_c) identically."""
        g = 8
        lengths = [1024, 2048, 3072, 4096, 6144, 8192, 9216, 11000]
        for c in range(g + 1):
            rewards = [1] * c + [0] * (g - c)
            total_b = compute_brevity_advantages(rewards, lengths, max_length=12288)
            dec = decompose_brevity_advantages(rewards, lengths, max_length=12288)
            bc = dec["brev_corr_advantages"]
            bl = dec["brev_len_advantages"]
            self.assertAlmostEqual(sum(bc), 0.0, places=12)
            self.assertAlmostEqual(sum(bl), 0.0, places=12)
            for i in range(g):
                self.assertAlmostEqual(bc[i] + bl[i], total_b[i], places=12)
            if c == g:
                # All-correct group has zero RLOO term, pure within-correct length competition
                self.assertTrue(all(abs(x) < 1e-12 for x in bc))
        # Easy c=6 in Arm 4 (PKPO+brevity): long correct rollout (9K vs five 2K) gets negative total adv
        r_easy = [1, 1, 1, 1, 1, 1, 0, 0]
        l_easy = [2048, 2048, 2048, 2048, 2048, 10240, 4096, 4096]
        a4 = compute_rlvr_group_advantages(
            r_easy, l_easy, arm="arm4_pkpo_brevity", max_length=12288, brevity_lambda=0.5
        )
        self.assertEqual(a4["n_correct_neg_total_adv"], 1)
        self.assertAlmostEqual(a4["frac_correct_neg_total_adv"], 1.0 / 6.0, places=12)
        self.assertGreater(a4["rms_brev_corr_scaled"], 0.0)
        self.assertGreater(a4["rms_brev_len_scaled"], 0.0)


class TestRlvrTrainer(unittest.TestCase):
    def test_chunked_gradient_and_entropy_exact_tied_and_untied(self) -> None:
        """Verify chunked hidden-slice T-scaled backward matches naive full autograd to 1e-5."""
        for tied in (True, False):
            for temperature in (0.80, 1.00):
                with self.subTest(tied=tied, temperature=temperature):
                    torch.manual_seed(1234)
                    m_chunk = _ToyCausalLM(vocab=32, dim=16, tied=tied).double()
                    m_naive = _ToyCausalLM(vocab=32, dim=16, tied=tied).double()
                    m_naive.load_state_dict(m_chunk.state_dict())

                    rollouts = _make_toy_rollouts(policy_version=0)
                    advantages = [1.25, -0.75, 0.0]  # includes zero-adv rollout to test skipping
                    l_norm = 10.0

                    # Naive reference loss & gradients
                    ids, attn, mask = build_response_batch(
                        rollouts[:2], pad_id=0, device=torch.device("cpu")
                    )
                    logits = m_naive(input_ids=ids, attention_mask=attn).logits[:, :-1][mask]
                    log_p = F.log_softmax(logits / temperature, dim=-1)
                    targets = torch.tensor(
                        [t for r in rollouts[:2] for t in r.response_ids], dtype=torch.long
                    )
                    sampled_lp = log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                    denom = float(len(rollouts)) * l_norm  # Dr. GRPO fixed constant
                    coeffs = torch.tensor(
                        [-advantages[0] / denom] * len(rollouts[0].response_ids)
                        + [-advantages[1] / denom] * len(rollouts[1].response_ids),
                        dtype=torch.float64,
                    )
                    ref_loss = (sampled_lp * coeffs).sum()
                    ref_loss.backward()
                    ref_grads = [p.grad.detach().clone() for p in m_naive.parameters()]
                    ref_ent = float((-(log_p.exp() * log_p).sum(dim=-1)).mean().item())
                    ref_surp = float((-sampled_lp).mean().item())

                    lp_list = sampled_lp.detach().tolist()
                    n0 = len(rollouts[0].response_ids)
                    rollouts_with_lp = [
                        RlvrRollout(**{**rollouts[0].__dict__, "vllm_logprobs": tuple(lp_list[:n0])}),
                        RlvrRollout(**{**rollouts[1].__dict__, "vllm_logprobs": tuple(lp_list[n0:])}),
                        rollouts[2],
                    ]

                    trainer = RlvrTrainer(
                        m_chunk,
                        pad_id=0,
                        learning_rate=1e-3,
                        sampling_temperature=temperature,
                        length_norm_constant=l_norm,
                        logit_chunk_size=3,
                        max_grad_norm=1e9,
                    )
                    captured_grads: list[torch.Tensor] = []
                    orig_step = trainer._step_and_sync

                    def _capture_step():
                        captured_grads.extend([p.grad.detach().clone() for p in trainer.weights])
                        return orig_step()

                    trainer._step_and_sync = _capture_step  # type: ignore[method-assign]
                    out = trainer.step_rlvr(rollouts_with_lp, advantages, microbatch_size=1)

                    self.assertTrue(out["optimizer_stepped"])
                    self.assertEqual(out["n_rollouts_active"], 2)
                    self.assertAlmostEqual(out["loss"], float(ref_loss.item()), places=6)
                    self.assertAlmostEqual(out["active_mean_entropy_T"], ref_ent, places=6)
                    self.assertAlmostEqual(out["active_mean_surprisal_T"], ref_surp, places=6)
                    self.assertAlmostEqual(out["vllm_pt_lp_mae"], 0.0, places=6)
                    for g_c, g_r in zip(captured_grads, ref_grads, strict=True):
                        self.assertTrue(
                            torch.allclose(g_c.double(), g_r.double(), atol=1e-5, rtol=1e-5)
                        )

    def test_zero_advantage_and_off_policy_guards(self) -> None:
        torch.manual_seed(7)
        m = _ToyCausalLM(vocab=24, dim=8, tied=True)
        before = [p.detach().clone() for p in m.parameters()]
        trainer = RlvrTrainer(m, pad_id=0, learning_rate=1e-3, sampling_temperature=0.80)
        rollouts = _make_toy_rollouts(policy_version=0)

        out = trainer.step_rlvr(rollouts, [0.0, 0.0, 0.0], microbatch_size=2)
        self.assertFalse(out["optimizer_stepped"])
        self.assertEqual(out["skipped_update_reason"], "all_zero_advantage")
        self.assertEqual(out["loss"], 0.0)
        self.assertEqual(trainer.policy_version, 1)
        for b, a in zip(before, m.parameters(), strict=True):
            self.assertTrue(torch.equal(b, a))

        with self.assertRaisesRegex(RuntimeError, "Off-policy"):
            trainer.step_rlvr(rollouts, [1.0, -1.0, 0.0], microbatch_size=2)

    def test_checkpoint_save_resume_exact_continuity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            torch.manual_seed(99)
            m_cont = _ToyCausalLM(vocab=32, dim=16, tied=True)
            m_res = _ToyCausalLM(vocab=32, dim=16, tied=True)
            m_res.load_state_dict(m_cont.state_dict())

            tr_cont = RlvrTrainer(
                m_cont, pad_id=0, learning_rate=1e-2, sampling_temperature=0.80, logit_chunk_size=4
            )
            tr_res = RlvrTrainer(
                m_res, pad_id=0, learning_rate=1e-2, sampling_temperature=0.80, logit_chunk_size=4
            )

            r0 = _make_toy_rollouts(policy_version=0)
            r1 = _make_toy_rollouts(policy_version=1)
            adv0 = [1.0, -0.5, -0.5]
            adv1 = [-0.6, 0.9, -0.3]

            tr_cont.step_rlvr(r0, adv0, microbatch_size=2)
            tr_cont.step_rlvr(r1, adv1, microbatch_size=2)

            tr_res.step_rlvr(r0, adv0, microbatch_size=2)
            ckpt = tr_res.save_checkpoint(
                tmp_path / "ckpt_s1", step=1, extra_state={"arm": "arm4_pkpo_brevity"}
            )

            m_fresh = _ToyCausalLM(vocab=32, dim=16, tied=True)
            tr_fresh = RlvrTrainer(
                m_fresh, pad_id=0, learning_rate=1e-2, sampling_temperature=0.80, logit_chunk_size=4
            )
            restored = tr_fresh.load_checkpoint(ckpt)
            self.assertEqual(restored["step"], 1)
            self.assertEqual(restored["policy_version"], 1)
            self.assertEqual(restored["extra_state"]["arm"], "arm4_pkpo_brevity")

            tr_fresh.step_rlvr(r1, adv1, microbatch_size=2)
            for p_c, p_f in zip(m_cont.parameters(), m_fresh.parameters(), strict=True):
                self.assertTrue(torch.allclose(p_c, p_f, atol=1e-6, rtol=1e-6))

    def test_component_gradient_probe_linearity_cosines_and_readonly(self) -> None:
        """Verify read-only component gradient probe satisfies exact linearity & cosine math with zero mutation."""
        torch.manual_seed(2026)
        m_probe = _ToyCausalLM(vocab=32, dim=16, tied=False).double()
        m_ref = _ToyCausalLM(vocab=32, dim=16, tied=False).double()
        m_ref.load_state_dict(m_probe.state_dict())

        tr_probe = RlvrTrainer(
            m_probe,
            pad_id=0,
            learning_rate=1e-3,
            sampling_temperature=0.80,
            length_norm_constant=10.0,
            logit_chunk_size=3,
            max_grad_norm=1e9,
        )
        tr_ref = RlvrTrainer(
            m_ref,
            pad_id=0,
            learning_rate=1e-3,
            sampling_temperature=0.80,
            length_norm_constant=10.0,
            logit_chunk_size=3,
            max_grad_norm=1e9,
        )

        rollouts = _make_toy_rollouts(policy_version=0)
        # Choose distinct component advantages so all 3 component grads are nonzero and non-collinear
        adv_succ = [1.0, -0.5, -0.5]
        adv_bcorr = [0.4, -0.2, -0.2]  # exact positive scalar multiple of adv_succ -> cos == +1.0!
        adv_blen = [0.3, -0.3, 0.0]
        adv_total = [a + b + c for a, b, c in zip(adv_succ, adv_bcorr, adv_blen, strict=True)]

        before_weights = [p.detach().clone() for p in m_probe.parameters()]
        probe = tr_probe.probe_component_gradients(
            rollouts, adv_succ, adv_bcorr, adv_blen, microbatch_size=1
        )
        # Confirm strictly read-only: zero weight mutation, policy_version unchanged, grads cleared
        self.assertEqual(tr_probe.policy_version, 0)
        for b, a in zip(before_weights, m_probe.parameters(), strict=True):
            self.assertTrue(torch.equal(b, a))
            self.assertIsNone(a.grad)

        # Since adv_bcorr == 0.4 * adv_succ, ||g_bcorr|| == 0.4 * ||g_succ|| and cos(g_succ, g_bcorr) == +1.0
        self.assertGreater(probe["norm_g_succ"], 0.0)
        self.assertAlmostEqual(probe["norm_g_brev_corr"], 0.4 * probe["norm_g_succ"], places=5)
        self.assertAlmostEqual(probe["cos_succ_brev_corr"], 1.0, places=5)
        self.assertIsNotNone(probe["cos_succ_brev_len"])
        self.assertAlmostEqual(probe["cos_succ_brev_len"], probe["cos_brev_corr_brev_len"], places=5)

        # Confirm exact linearity against step_rlvr's pre_clip_gradient_norm & bit-for-bit identical update!
        out_probe = tr_probe.step_rlvr(rollouts, adv_total, microbatch_size=1)
        out_ref = tr_ref.step_rlvr(rollouts, adv_total, microbatch_size=1)
        self.assertAlmostEqual(probe["norm_g_sum"], out_probe["pre_clip_gradient_norm"], places=5)
        for p1, p2 in zip(m_probe.parameters(), m_ref.parameters(), strict=True):
            self.assertTrue(torch.equal(p1, p2))


class TestRlvrDataAndOrchestration(unittest.TestCase):
    def test_equal_domain_interleaving_and_paired_streams(self) -> None:
        m = [{"canon_id": f"m{i}", "domain_key": "math_deepscaler"} for i in range(12)]
        c = [{"canon_id": f"c{i}", "domain_key": "coding_kodcode"} for i in range(12)]
        l = [{"canon_id": f"l{i}", "domain_key": "logic_countdown"} for i in range(12)]

        base = interleave_equal_domains(m, c, l, seed=42)
        self.assertEqual(len(base), 36)
        cache_arm1: dict[int, list[dict]] = {}
        cache_arm4: dict[int, list[dict]] = {}
        for step in range(8):
            b1, _ = get_batch_for_step(
                base, run_seed=77, step=step, prompts_per_step=9, epoch_cache=cache_arm1
            )
            b4, _ = get_batch_for_step(
                base, run_seed=77, step=step, prompts_per_step=9, epoch_cache=cache_arm4
            )
            self.assertEqual([x["canon_id"] for x in b1], [x["canon_id"] for x in b4])
            counts = {
                d: sum(1 for x in b1 if x["domain_key"] == d)
                for d in ("math_deepscaler", "coding_kodcode", "logic_countdown")
            }
            self.assertEqual(
                counts, {"math_deepscaler": 3, "coding_kodcode": 3, "logic_countdown": 3}
            )

        ep0 = build_epoch_stream(base, seed=77, epoch=0)
        ep1 = build_epoch_stream(base, seed=77, epoch=1)
        self.assertNotEqual([x["canon_id"] for x in ep0], [x["canon_id"] for x in ep1])

        s_a = make_step_rollout_seeds(run_seed=42, step=3, n_prompts=6, group_size=8)
        s_b = make_step_rollout_seeds(run_seed=42, step=3, n_prompts=6, group_size=8)
        s_c = make_step_rollout_seeds(run_seed=42, step=4, n_prompts=6, group_size=8)
        self.assertEqual(s_a, s_b)
        self.assertEqual(len(set(s_a)), 48)
        self.assertTrue(set(s_a).isdisjoint(set(s_c)))

    def test_milestones_and_atomic_jsonl_truncation(self) -> None:
        self.assertEqual(
            compute_milestone_steps(200),
            {
                50: "milestone_025pct",
                100: "milestone_050pct",
                150: "milestone_075pct",
                200: "milestone_100pct",
            },
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "metrics.jsonl"
            p.write_text(
                "\n".join(json.dumps({"step": s, "val": s}) for s in range(5))
                + "\n{corrupt_tail\n",
                encoding="utf-8",
            )
            kept = atomic_truncate_jsonl_before_step(p, start_step=3)
            self.assertEqual(kept, 3)
            rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["step"] for r in rows], [0, 1, 2])

    def test_verify_multi_domain_batch_mixed(self) -> None:
        items = [
            {"domain_key": "math_deepscaler", "answer": "42"},
            {"domain_key": "logic_countdown", "nums": [2, 3, 5, 7], "target": 24},
            {
                "domain_key": "coding_kodcode",
                "test_code": "from solution import add\ndef test_add():\n    assert add(2, 3) == 5\n",
            },
            {
                "domain_key": "coding_kodcode",
                "test_code": "from solution import add\ndef test_add():\n    assert add(2, 3) == 5\n",
            },
        ]
        responses = [
            "Reasoning...\n</think>\n\\boxed{42}",
            "Let's check: (5 - 2) * 7 + 3 = 24.\n</think>\n\\boxed{(5 - 2) * 7 + 3}",
            "Done.\n</think>\n```python\ndef add(a, b):\n    return a + b\n```",
            "Oops.\n</think>\n```python\ndef add(a, b):\n    return a - b\n```",
        ]
        vers = verify_multi_domain_batch(
            items, responses, [False, False, False, False], coding_workers=2
        )
        self.assertEqual([v["correct"] for v in vers], [True, True, True, False])
        self.assertEqual([v["reward"] for v in vers], [1.0, 1.0, 1.0, 0.0])

    def test_persistent_verifier_pool_math_code_countdown(self) -> None:
        items = [
            {"domain_key": "math_deepscaler", "answer": "42"},
            {"domain_key": "logic_countdown", "nums": [2, 3, 5, 7], "target": 24},
            {
                "domain_key": "coding_kodcode",
                "test_code": "from solution import add\ndef test_add():\n    assert add(2, 3) == 5\n",
            },
        ]
        responses = [
            "Reasoning...\n</think>\n\\boxed{42}",
            "Let's check: (5 - 2) * 7 + 3 = 24.\n</think>\n\\boxed{(5 - 2) * 7 + 3}",
            "Done.\n</think>\n```python\ndef add(a, b):\n    return a + b\n```",
        ]
        with MultiDomainVerifierPool(max_workers=2) as pool:
            for _ in range(2):
                vers = pool.verify_batch(items, responses, [False, False, False])
                self.assertEqual([v["correct"] for v in vers], [True, True, True])
                self.assertEqual([v["reward"] for v in vers], [1.0, 1.0, 1.0])

    def test_gpu_scalar_vllm_lp_mae_and_nonfinite_guard(self) -> None:
        torch.manual_seed(17)
        model = _ToyCausalLM(vocab=32, dim=16, tied=False)
        trainer = RlvrTrainer(
            model,
            pad_id=0,
            learning_rate=1e-3,
            sampling_temperature=0.80,
            length_norm_constant=16.0,
            logit_chunk_size=3,
            compile_loss=False,
        )
        # Compute exact PyTorch T=0.80 logprobs on r0, perturb by +0.02, and attach a NaN rollout to verify isolation.
        r_base = _make_toy_rollouts(policy_version=0)
        with torch.no_grad():
            ids, attn, resp_mask = build_response_batch([r_base[0]], 0, torch.device("cpu"))
            logits = model(input_ids=ids, attention_mask=None).logits[:, :-1][resp_mask]
            lp = F.log_softmax(logits.float() / 0.80, dim=-1)
            tgt = torch.tensor(r_base[0].response_ids, dtype=torch.long)
            exact_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).tolist()

        r0 = RlvrRollout(**{**r_base[0].__dict__, "vllm_logprobs": tuple(x + 0.02 for x in exact_lp)})
        r1 = RlvrRollout(
            **{
                **r_base[1].__dict__,
                "vllm_logprobs": tuple(float("nan") for _ in r_base[1].response_ids),
            }
        )
        out = trainer.step_rlvr([r0, r1], [1.0, -1.0], microbatch_size=1)
        self.assertEqual(out["vllm_pt_lp_tokens"], len(r0.response_ids))
        self.assertAlmostEqual(out["vllm_pt_lp_mae"], 0.02, places=5)
        self.assertAlmostEqual(out["vllm_pt_lp_max_abs"], 0.02, places=5)

    def test_rollout_engine_kwargs_ngram_and_attention_backend(self) -> None:
        kw0 = build_rollout_engine_kwargs(
            model="dummy",
            attention_backend="FLASHINFER",
            speculative_ngram_tokens=0,
            include_vllm_objects=False,
        )
        self.assertEqual(kw0["gpu_memory_utilization"], 0.55)
        self.assertEqual(kw0["max_num_batched_tokens"], 16384)
        self.assertEqual(kw0["attention_backend"], "FLASHINFER")
        self.assertNotIn("speculative_config", kw0)

        kw3 = build_rollout_engine_kwargs(
            model="dummy",
            attention_backend="auto",
            speculative_ngram_tokens=3,
            ngram_prompt_lookup_min=2,
            ngram_prompt_lookup_max=4,
            include_vllm_objects=False,
        )
        self.assertNotIn("attention_backend", kw3)
        self.assertEqual(kw3["speculative_config"]["method"], "ngram")
        self.assertEqual(kw3["speculative_config"]["num_speculative_tokens"], 3)
        self.assertFalse(kw3["async_scheduling"])

        with self.assertRaises(ValueError):
            build_rollout_engine_kwargs(
                model="dummy",
                speculative_ngram_tokens=3,
                ngram_prompt_lookup_min=5,
                ngram_prompt_lookup_max=3,
                include_vllm_objects=False,
            )

    def test_train_arg_parser_pro6000_defaults(self) -> None:
        p = build_arg_parser()
        args = p.parse_args(
            [
                "--arm",
                "arm4_pkpo_brevity",
                "--model-path",
                "/tmp/m",
                "--manifest-path",
                "/tmp/man.jsonl",
                "--output-dir",
                "/tmp/out",
            ]
        )
        self.assertEqual(args.microbatch_size, 1)
        self.assertEqual(args.logit_chunk_size, 2048)
        self.assertEqual(args.gc_threshold_tokens, 9216)
        self.assertTrue(args.compile_loss)
        self.assertEqual(args.vllm_gpu_memory_utilization, 0.55)
        self.assertEqual(args.vllm_max_num_batched_tokens, 16384)
        self.assertEqual(args.vllm_attention_backend, "FLASHINFER")
        self.assertEqual(args.speculative_ngram_tokens, 0)
        args_no = p.parse_args(
            [
                "--arm",
                "arm1_rloo",
                "--model-path",
                "/tmp/m",
                "--manifest-path",
                "/tmp/man.jsonl",
                "--output-dir",
                "/tmp/out",
                "--no-compile-loss",
            ]
        )
        self.assertFalse(args_no.compile_loss)


if __name__ == "__main__":
    unittest.main()
