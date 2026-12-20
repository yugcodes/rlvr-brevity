"""Freeze manually-audited Phase 4-Extension Countdown (N=63) and Coding (N=45) s_err banks.

Records every manual verification decision explicitly, asserts all methodological guards
(strict disjointness, 128 <= prefix_tokens <= 3072, prefix_rep4 < 0.40, zero </think> tags,
zero solution leakage, 100% manual_error_verified=True), and writes the SHA-256 manifest registry.
"""
from __future__ import annotations

import collections
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from rlvr._utils.metrics import compute_repetition_rate
from rlvr.phase4_ext import prefix_has_countdown_solution
from rlvr.train_data import load_jsonl, sha256_file, write_jsonl

# 43 manually verified active mid-think errors from countdown_err_all_candidates_extracted.jsonl
# (11 rejected during manual audit for markdown bullet dashes, preceding prose ops, or same-line self-correction)
COUNTDOWN_VERIFIED_EXTRACTED: dict[str, str] = {
    "0000246a3c2743b6": "False final claim: 63 - (32 / (61 / 37)) = 71 (true 43.59)",
    "0ad001538f15da99": "False final claim & reused 80: (40/80 + 60) - 94 + 80 = 77 (true 46.5)",
    "14943099f75f724d": "Arithmetic miscalculation: 94 - (48 + 18) = 4 (true 28)",
    "151caa00a5e5d2a4": "False final claim: 78 + (5 - (12 / 55)) = 73 (true 82.78)",
    "157bbc6b0148aa80": "False final claim & invalid numbers: 33 + 41*(66 + 41/3 - 7) = 58",
    "1643dfa22c6d2602": "Invalid number reuse claim: 99 - (10*(2+3) + 2*3) = 43 (reuses 2, 3)",
    "19ac1937b60c3c70": "Arithmetic miscalculation: 496 - 95 = 391 (true 401)",
    "1fca9e2e3ee98a50": "Arithmetic miscalculation: -376 + 53 + 10 = -213 (true -313)",
    "25bb772dc0680cd2": "Arithmetic miscalculation: 55 - 85 + 29 = -5 (true -1)",
    "30a66b78aca7f10b": "Arithmetic miscalculation: 66 - 55 = 1 (true 11)",
    "3afc18c177bbba48": "False final claim: 84 - (10 * (9 / 5)) = 79 (true 66)",
    "3db013aaaf4223da": "Invalid number reuse claim: (89 - 16) * (12 / 12) - 28 = 45 (reuses 12)",
    "53175d7a78686f04": "Arithmetic miscalculation: 73 - (59 + 20) = 44 (true -6)",
    "57d5c9d1e0c2feb3": "False final claim: (69 / 23) + (37 + 92) = 45 (true 132)",
    "5a68e1ea5afc56d3": "Arithmetic miscalculation: -16 + 14 - 13 = -25 (true -15)",
    "5c823e762307f5e1": "False final claim: (45 + 27) - (80 / 2) = 71 (true 32)",
    "609654a0e2a418d4": "Arithmetic miscalculation: 46 - 344 = -308 (true -298)",
    "6466dc9be111124b": "Arithmetic miscalculation: 67 * 47 = 3109 (true 3149)",
    "6e8e33b0d0bae759": "Arithmetic miscalculation: 89 - 71 + 22 = 30 (true 40)",
    "71de410b3a372ed9": "False final claim & reused 38/31: 38 - (4 + (31-8)/(38-31)) = 39",
    "73c9584c616fd730": "False final claim & missing 28: 56 / (20 - (6 / 2)) = 34 (true 3.29)",
    "79e92c7dd30f4241": "False final claim: -9 + (40 / (39 / 50)) = 58 (true 42.28)",
    "852ad933ff7b6119": "False final claim & reused 15: (76 / 15) + 15 = 80 (true 20.07)",
    "9fa6727626aca6f7": "Arithmetic miscalculation: 24 + 21 = 15 (true 45)",
    "a12fb41b86254275": "False final claim: (52 - 15) * (60 / 27) = 83 (true 82.22)",
    "a305e886dd71bbfb": "False final claim & invented 2s: (37 + 37 - 2) * (85 / 87 * 2) = 72",
    "a8b914825d412644": "False final claim: (53 - 61) + (11 * 32) = 71 (true 344)",
    "ac00b1a231c19616": "Arithmetic miscalculation: 84 - (19 + 7) = 68 (true 58)",
    "b363985197b6d887": "Arithmetic miscalculation: 35 / (6 / 1) = 5.666 (true 5.833)",
    "c33626145d1594dd": "False final claim & invented 12: 87/3 - 17 + 12/6 = 33 (true 14)",
    "cef683ce32e6b98f": "False final claim: (41 + 5) * (4 + 3) = 78 (true 322)",
    "d25b90314c839e77": "Arithmetic miscalculation: 93 * 74 = 6942 (true 6882)",
    "d56a10ccc7412f35": "False final claim & reused 9: (87 - (38/9) - 9/6) = 18 (true 81.28)",
    "db9f1c8de25dd616": "Arithmetic miscalculation: 25 + 14 + 9 = 58 (true 48)",
    "dc0f6451cfc7fc6d": "False final claim & invented 1: (98 / 7) - (57 - 63 / 1) = 62 (true 20)",
    "e130ff78cbcc45a0": "Arithmetic miscalculation: 77 * 75 = 5925 (true 5775)",
    "e4856d271517a3f3": "False final claim & reused 3: 83/3 + 25 + 3 = 65 (true 55.67)",
    "ef1183f2afa2995f": "Arithmetic miscalculation: 54 - (41 - 30) - 2 = 45 (true 41)",
    "ef34c83d112b2bc9": "False final claim & reused 33: (57 + 33/16) * (65 - 33) = 57 (true 1890)",
    "ef520809c706fdf6": "False final claim & invented 1: 45 - 14 + (10 * 3 + 1) = 24 (true 62)",
    "f90b09e87d7b3577": "False final claim & reused 12: (84 + 70/12) + 12/74 = 94 (true 90.0)",
    "fe5eb026b5f1105d": "False final claim & reused 5/invented 2: (57 + 5 + 32)*2 - (45 + 5) = 100",
    "ffb1f99e51b58750": "Arithmetic miscalculation: 81 - 75 = 6.6 (true 6)",
}

# 20 manually verified explicit-wrong-conclusion commitments from completed_wrong Countdown traces (<= 3072 tok)
COUNTDOWN_VERIFIED_WRONG_COMMIT: dict[str, str] = {
    "08e2c6cc6cb9270a": "False conclusion: ((54 + 67) / 29) + 55 = 96 (true 59.17)",
    "0c6d883fb1ce288d": "False conclusion & reused 21: (94 - 40 + 21) + (74 / 21) = 81 (true 78.52)",
    "13b781f9d829b50c": "False conclusion & reused 12: 76 - (60*68/12 + 12) = 90 (true -276)",
    "158170c5aa806bff": "False conclusion: 9 + (30 - 29) = 98 (true 10)",
    "17e3d1887a6d15f2": "False rounding conclusion: ~83.535 claimed equal to exact target 83",
    "21d2070b0df2cf5c": "False conclusion & reused 7: 7 + 1.538 + 7 = 26 (true 15.54)",
    "2340a41876cee2a1": "Invalid numbers in final expression: invents 5, 8, 1",
    "2446d3ddfb119214": "False conclusion: 20 - 26 / (48 - 43) = 16 (true 14.8)",
    "28cdcca5bc42dafc": "False conclusion & omits 78/invents 2: 51*2 - (40 - 39) = 93 (true 101)",
    "2931c54529267ea2": "Invalid multiset conclusion: 77 - (85 - 84) = 76 omits number 20",
    "2da410925c4097db": "Invalid number reuse: uses 23 twice to reach 83",
    "317c5db2e36fc84c": "Sign error conclusion: commits to 53 - (48 + (51 - 4)) = -42 for target +42",
    "439be569ff2569c8": "Invalid number reuse: reuses 23 and 24 twice in committed expression",
    "577cec6e70365287": "False conclusion: 20 / (76 - (60 + 19)) + 19 claimed exact 20 (true 12.33)",
    "5efad0c24fb92a99": "False conclusion & reused 63: 63 - (55 + (63 - 33 - 27)) = 58 (true 5)",
    "6043d7574c655817": "Invalid invented number: uses 5.5 in committed expression",
    "65de29af8e71dae9": "False conclusion: (70 / 52) * 99 - 12 claimed 39 (true 121.27)",
    "67f47f17da54f0ff": "False conclusion: 76 - 1.09 claimed 94 (true 74.91)",
    "6af781ce5c7493fc": "False rounding & reused 89: 88.807 claimed equal to 87",
    "6c0504628e29fa59": "False conclusion: 52 + 60 claimed 66 (true 112)",
}

# 8 Coding candidates rejected during manual audit (starter stub, self-questioned comments, NameError-only missing import, Tier 2)
CODING_MANUAL_REJECTS: dict[str, str] = {
    "47eacbf5c0ebe392": "Starter stub (def power_mod: pass), not model implementation",
    "4be072277e25f035": "Half-commented stub with inline self-correction comment",
    "6cf4d62f119335b0": "Draft failed only with NameError (missing HTTPStatus import)",
    "bc1fdc6e6270bd43": "Draft already contains inline self-correction comment on isoweekday",
    "d8c74c35612ddc49": "Draft failed only with NameError (missing os import)",
    "ea2d59b670cd56f0": "Incomplete 3-line draft stub before function body written",
    "f077962486d5244a": "Draft failed only with NameError (missing math import)",
    "0b8caa451d39f6f2": "Tier 2 only (dropped to keep Coding bank 100% Tier 1 unit-test-verified drafts)",
}


def main() -> None:
    root = Path(".")
    tok = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")

    # --- 1. Freeze Countdown s_err bank (N=63) ---
    cd_extracted = {
        str(r["canon_id"]): r
        for r in load_jsonl(root / "outputs/rlvr/phase4_ext/audit/countdown_err_all_candidates_extracted.jsonl")
    }
    cd_cands = {
        str(r["canon_id"]): r
        for r in load_jsonl(root / "outputs/rlvr/phase4_ext/candidates/countdown_err_candidates_128.jsonl")
    }
    cd_harvest_by_cid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in load_jsonl(root / "outputs/rlvr/phase4_ext/harvest/harvest_countdown_pi0_rollouts.jsonl"):
        cd_harvest_by_cid[str(r["canon_id"])].append(r)

    cd_final: list[dict[str, Any]] = []
    for cid, note in sorted(COUNTDOWN_VERIFIED_EXTRACTED.items()):
        e = dict(cd_extracted[cid])
        assert "</think>" not in e["erroneous_prefix_text"]
        assert 128 <= e["erroneous_prefix_tokens"] <= 3072
        assert e["prefix_rep4"] < 0.40
        assert not prefix_has_countdown_solution(e["erroneous_prefix_text"], e["nums"], e["target"])
        e["manual_error_verified"] = True
        e["verified_error_description"] = note
        e["err_source_tier"] = "verified_mid_think_error"
        cd_final.append(e)

    for cid, note in sorted(COUNTDOWN_VERIFIED_WRONG_COMMIT.items()):
        assert cid not in COUNTDOWN_VERIFIED_EXTRACTED
        it = cd_cands[cid]
        rows = cd_harvest_by_cid[cid]
        wrs = [r for r in rows if (not r["correct"]) and (not r["truncated"])]
        chosen = None
        for wr in wrs:
            txt = str(wr["response_text"])
            et = txt.find("</think>")
            if et == -1:
                continue
            pt = txt[:et].rstrip()
            # Trim trailing **Final Answer** header if present inside <think> so prefix stays strictly mid-reasoning
            fa_idx = pt.rfind("**Final Answer**")
            if fa_idx != -1 and fa_idx > len(pt) - 220:
                pt = pt[:fa_idx].rstrip()
            pids = [int(x) for x in tok(pt, add_special_tokens=False).input_ids]
            if not (128 <= len(pids) <= 3072):
                continue
            rep4 = round(float(compute_repetition_rate(pids, n=4) or 0.0), 5)
            if rep4 >= 0.40:
                continue
            if prefix_has_countdown_solution(pt, it["nums"], it["target"]):
                continue
            chosen = (wr, pt, pids, rep4)
            break
        assert chosen is not None, f"Failed to reconstruct verified wrong-commit prefix for {cid}"
        wr, pt, pids, rep4 = chosen
        n_corr = sum(1 for r in rows if r["correct"])
        cd_final.append(
            {
                "domain": "countdown",
                "canon_id": cid,
                "source_id": it.get("source_id"),
                "difficulty_stratum": "4_nums",
                "nums": [int(x) for x in it["nums"]],
                "target": int(it["target"]),
                "problem": str(it["problem"]),
                "prompt_text": str(it["prompt_text"]),
                "prompt_token_ids": list(wr["prompt_token_ids"]),
                "harvest_pi0_pass_rate": round(n_corr / len(rows), 4),
                "parent_sample_idx": int(wr["sample_idx"]),
                "parent_truncated": False,
                "erroneous_prefix_text": pt,
                "erroneous_prefix_token_ids": pids,
                "erroneous_prefix_tokens": len(pids),
                "prefix_rep4": rep4,
                "err_type": "explicit_wrong_conclusion_commitment",
                "err_source_tier": "verified_wrong_conclusion_commitment",
                "manual_error_verified": True,
                "verified_error_description": note,
            }
        )

    cd_final.sort(key=lambda x: x["canon_id"])
    assert len(cd_final) == 63
    assert len({x["canon_id"] for x in cd_final}) == 63

    # --- 2. Freeze Coding s_err bank (N=45, 100% Tier 1 unit-test-verified drafts) ---
    kc_extracted = load_jsonl(root / "outputs/rlvr/phase4_ext/audit/coding_err_all_candidates_extracted.jsonl")
    kc_final: list[dict[str, Any]] = []
    for r in kc_extracted:
        cid = str(r["canon_id"])
        if cid in CODING_MANUAL_REJECTS:
            continue
        assert r["err_evidence_tier"] == "tier1_mid_think_draft_failed_tests"
        assert r["draft_error_type"] != "NameError", f"Unexpected NameError in {cid}"
        assert "</think>" not in r["erroneous_prefix_text"]
        assert 128 <= r["erroneous_prefix_tokens"] <= 3072
        assert r["prefix_rep4"] < 0.40
        e = dict(r)
        e["manual_error_verified"] = True
        e["verified_error_description"] = (
            f"Mid-think draft failed unit tests ({e['draft_exec_status']}: {e['draft_error_type']}); "
            "verified genuine logic/implementation bug before self-correction"
        )
        kc_final.append(e)

    kc_final.sort(key=lambda x: x["canon_id"])
    assert len(kc_final) == 45
    assert len({x["canon_id"] for x in kc_final}) == 45

    # --- 3. Write frozen banks & SHA-256 manifest registry ---
    man_dir = root / "outputs/rlvr/phase4_ext/manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    cd_path = man_dir / "frozen_countdown_err_bank_v1.jsonl"
    kc_path = man_dir / "frozen_coding_err_bank_v1.jsonl"
    he_path = man_dir / "humaneval_plus_164.jsonl"

    cd_sha = write_jsonl(cd_path, cd_final)
    kc_sha = write_jsonl(kc_path, kc_final)
    he_sha = sha256_file(he_path)

    registry = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "countdown_s_err_v1": {
            "path": str(cd_path),
            "sha256": cd_sha,
            "n_problems": len(cd_final),
            "k_samples": 16,
            "manual_verified_pct": 100.0,
            "by_err_type": dict(collections.Counter(x["err_type"] for x in cd_final)),
            "prefix_tokens_range": [min(x["erroneous_prefix_tokens"] for x in cd_final), max(x["erroneous_prefix_tokens"] for x in cd_final)],
            "max_prefix_rep4": max(x["prefix_rep4"] for x in cd_final),
        },
        "coding_s_err_v1": {
            "path": str(kc_path),
            "sha256": kc_sha,
            "n_problems": len(kc_final),
            "k_samples": 16,
            "tier1_unit_test_verified_pct": 100.0,
            "manual_verified_pct": 100.0,
            "by_difficulty": dict(collections.Counter(x["difficulty_stratum"] for x in kc_final)),
            "by_draft_exec_status": dict(collections.Counter(x["draft_exec_status"] for x in kc_final)),
            "prefix_tokens_range": [min(x["erroneous_prefix_tokens"] for x in kc_final), max(x["erroneous_prefix_tokens"] for x in kc_final)],
            "max_prefix_rep4": max(x["prefix_rep4"] for x in kc_final),
            "rejected_during_manual_audit": CODING_MANUAL_REJECTS,
        },
        "humaneval_plus_164": {
            "path": str(he_path),
            "sha256": he_sha,
            "n_problems": 164,
            "group_size": 8,
            "rl_stage_overlaps": 0,
        },
    }
    reg_path = man_dir / "phase4_ext_manifest_registry.json"
    reg_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(registry, indent=2))


if __name__ == "__main__":
    main()
