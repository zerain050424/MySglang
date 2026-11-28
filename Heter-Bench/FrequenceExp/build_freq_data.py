#!/usr/bin/env python3
"""Build Zipf template-reuse workloads (A1, A2, B, and alpha sweep) for FrequenceExp.

Pure stdlib Python (no torch/transformers/pyyaml required). Outputs session JSONL
files, tasks.yaml, and manifest.json under Heter-Bench/FrequenceExp/data/<scenario>/.
"""
from __future__ import annotations

import argparse
import bisect
import json
import pathlib
import random
import sys
from typing import Dict, List, Optional, Sequence, Tuple

HERE = pathlib.Path(__file__).resolve().parent
BENCH_DIR = HERE.parent
DEFAULT_OUT_DIR = HERE / "data"
DEFAULT_SUPPORT_DIR = DEFAULT_OUT_DIR / "support"
FALLBACK_SUPPORT_DIR = BENCH_DIR / "TaskData" / "exp3" / "struct"

DEFAULT_TOTAL_TOKENS = 25_000_000
DEFAULT_DURATION_S = 12_000.0
DEFAULT_PREFIX_TOKENS = 2000
DEFAULT_BODY_TOKENS = 64
DEFAULT_PAGE_SIZE = 8
DEFAULT_SEED = 42

SUPPORT_FILES = {
    "apps": ("apps_exp3.nosys.jsonl", "AgentBank_apps", 0, 0.0, 0.0, None),
    "chat": ("chat_exp3.nosys.jsonl", "ShareGPT", 2, 4.15, 0.971, 5),
    "agentic": ("agentic_exp3.nosys.jsonl", "AgentBank_alfred", 3, 1.81, 1.092, 5),
}


def _rel_or_abs(path: pathlib.Path, base: pathlib.Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(base.resolve()))
    except ValueError:
        return str(resolved)


def _build_struct_prefixes(
    variants: int,
    prefix_tokens: int,
    page_size: int,
    seed: int,
) -> List[List[int]]:
    """Generate K strictly disjoint struct prefixes using token IDs >= 300,000."""
    if variants <= 0:
        raise ValueError(f"variants must be > 0, got {variants}")
    if prefix_tokens < page_size:
        raise ValueError(f"prefix_tokens ({prefix_tokens}) must be >= page_size ({page_size})")

    rng = random.Random(seed)
    prefixes: List[List[int]] = []
    for v in range(variants):
        header = [300_000 + v * page_size + i for i in range(page_size)]
        rem = [rng.randrange(500_000, 1_000_000) for _ in range(prefix_tokens - page_size)]
        prefixes.append(header + rem)

    headers = {tuple(p[:page_size]) for p in prefixes}
    assert len(headers) == variants, (
        f"Prefix header collision: expected {variants} unique headers, got {len(headers)}"
    )
    return prefixes


class ZipfSampler:
    """Rank-based Zipf sampler over [0, K-1] (alpha == 0.0 -> uniform)."""

    def __init__(self, k: int, alpha: float, seed: int) -> None:
        self.k = k
        self.alpha = float(alpha)
        self.rng = random.Random(seed)
        if self.alpha <= 0.0:
            self.cdf: Optional[List[float]] = None
        else:
            weights = [(r + 1) ** (-self.alpha) for r in range(k)]
            total = sum(weights)
            cdf: List[float] = []
            acc = 0.0
            for w in weights:
                acc += w / total
                cdf.append(acc)
            cdf[-1] = 1.0
            self.cdf = cdf

    def sample(self) -> int:
        if self.cdf is None:
            return self.rng.randrange(self.k)
        u = self.rng.random()
        idx = bisect.bisect_left(self.cdf, u)
        return min(idx, self.k - 1)


def _write_struct_sessions(
    out_path: pathlib.Path,
    *,
    variants: int,
    prefix_tokens: int,
    body_tokens: int,
    page_size: int,
    alpha: float,
    token_budget: int,
    seed: int,
) -> Tuple[int, int, int, int]:
    """Write Zipf struct sessions until prompt_tokens >= token_budget.

    Returns (session_count, total_prompt_tokens, unique_headers, top20_requests).
    """
    prefixes = _build_struct_prefixes(variants, prefix_tokens, page_size, seed)
    sampler = ZipfSampler(variants, alpha, seed + 101)
    body_rng = random.Random(seed + 202)
    top20_k = max(1, int(round(0.2 * variants)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    total_tokens = 0
    top20_reqs = 0
    with out_path.open("w", encoding="utf-8") as f:
        while total_tokens < token_budget:
            v = sampler.sample()
            if v < top20_k:
                top20_reqs += 1
            sid = f"struct-v{v:04d}-{count:06d}"
            body = [body_rng.randrange(1_000_000, 2_000_000) for _ in range(body_tokens)]
            input_ids = prefixes[v] + body
            rec = {
                sid: {
                    "id": sid,
                    "num_turns": 1,
                    "turn_1": {
                        "input_ids": input_ids,
                        "response_ids": [13, 271, 488],
                    },
                }
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
            total_tokens += len(input_ids)

    return count, total_tokens, len({tuple(p[:page_size]) for p in prefixes}), top20_reqs


def _write_synth_apps_sessions(
    out_path: pathlib.Path,
    *,
    token_budget: int,
    seed: int,
) -> Tuple[int, int]:
    """Write zero-reuse single-turn synthetic apps sessions (lengths 256..768 step 8)."""
    lengths = list(range(256, 769, 8))
    rng = random.Random(seed + 303)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    total_tokens = 0
    with out_path.open("w", encoding="utf-8") as f:
        while total_tokens < token_budget:
            sid = f"apps-synth-{count:06d}"
            plen = rng.choice(lengths)
            input_ids = [rng.randrange(2_000_000, 3_000_000) for _ in range(plen)]
            rec = {
                sid: {
                    "id": sid,
                    "num_turns": 1,
                    "turn_1": {
                        "input_ids": input_ids,
                        "response_ids": [13, 271, 488],
                    },
                }
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
            total_tokens += plen
    return count, total_tokens


def _inspect_jsonl(path: pathlib.Path) -> Tuple[int, int, int]:
    """Return (session_count, request_count, total_prompt_tokens) for a session jsonl."""
    sessions = 0
    requests = 0
    tokens = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sess = next(iter(obj.values()))
            sessions += 1
            n_turns = int(sess.get("num_turns") or 0)
            if n_turns == 0:
                n_turns = sum(1 for k in sess if k.startswith("turn_"))
            requests += n_turns
            for i in range(1, n_turns + 1):
                turn = sess.get(f"turn_{i}")
                if isinstance(turn, dict):
                    tokens += len(turn.get("input_ids") or [])
    return sessions, requests, tokens


def _resolve_support_files(support_dir: pathlib.Path) -> Optional[Dict[str, pathlib.Path]]:
    """Find the 3 supporting jsonl files in support_dir or fallback exp3/struct dir."""
    candidates = [support_dir]
    if support_dir.resolve() != FALLBACK_SUPPORT_DIR.resolve():
        candidates.append(FALLBACK_SUPPORT_DIR)

    for cand in candidates:
        if all((cand / meta[0]).is_file() for meta in SUPPORT_FILES.values()):
            return {k: cand / meta[0] for k, meta in SUPPORT_FILES.items()}
    return None


def _render_tasks_yaml(
    scenario: str,
    alpha: float,
    variants: int,
    duration_s: float,
    tasks: Sequence[dict],
) -> str:
    lines = [
        f"# FrequenceExp scenario={scenario} (variants={variants}, zipf_alpha={alpha})",
        f"# lambda_rate = sessions / {duration_s:.1f}s",
        "tasks:",
    ]
    for t in tasks:
        lines.append(f"  - name: {t['name']}")
        lines.append(f"    task_id: {t['task_id']}")
        lines.append(f"    data_path: {t['data_path']}")
        if t.get("min_turns") is not None:
            lines.append(f"    min_turns: {int(t['min_turns'])}")
        lines.append(f"    lambda_rate: {t['count'] / duration_s:.4f}")
        lines.append(f"    mu: {t['mu']}")
        lines.append(f"    sigma: {t['sigma']}")
        lines.append(f"    seed: {t['seed']}")
        lines.append(f"    max_record: {t['count']}")
        lines.append("    shuffle: true")
    return "\n".join(lines) + "\n"


def build_scenario(
    scenario: str,
    *,
    out_dir: pathlib.Path,
    support_dir: pathlib.Path,
    total_tokens: int,
    duration_s: float,
    prefix_tokens: int,
    body_tokens: int,
    page_size: int,
    variants: int,
    alpha: float,
    seed: int,
    skip_missing_support: bool,
) -> Optional[dict]:
    scen_dir = out_dir / scenario
    tasks_cfg: List[dict] = []
    manifest_tasks: Dict[str, dict] = {}

    if scenario == "A1":
        struct_share = 1.0
        apps_share = 0.0
        use_real_support = False
    elif scenario == "A2" or scenario.startswith("sweep_A2_"):
        struct_share = 0.70
        apps_share = 0.30
        use_real_support = False
    elif scenario.startswith("sweep_A1_"):
        struct_share = 1.0
        apps_share = 0.0
        use_real_support = False
    elif scenario == "B" or scenario.startswith("sweep_B_"):
        struct_share = 0.60
        apps_share = 0.0
        use_real_support = True
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    support_paths: Optional[Dict[str, pathlib.Path]] = None
    others_tokens = 0
    if use_real_support:
        support_paths = _resolve_support_files(support_dir)
        if support_paths is None:
            expected = ", ".join(m[0] for m in SUPPORT_FILES.values())
            msg = (
                f"[{scenario}] Missing supporting files ({expected}) in "
                f"{support_dir} or {FALLBACK_SUPPORT_DIR}."
            )
            if skip_missing_support:
                print(f"SKIP {msg}", file=sys.stderr)
                return None
            raise SystemExit(msg)

        for key, (fname, task_name, task_id, mu, sigma, min_turns) in SUPPORT_FILES.items():
            fpath = support_paths[key]
            s_cnt, r_cnt, tok_cnt = _inspect_jsonl(fpath)
            others_tokens += tok_cnt
            tasks_cfg.append({
                "name": task_name,
                "task_id": task_id,
                "data_path": _rel_or_abs(fpath, BENCH_DIR),
                "min_turns": min_turns,
                "mu": mu,
                "sigma": sigma,
                "seed": seed,
                "count": s_cnt,
            })
            manifest_tasks[key] = {
                "task": task_name,
                "path": str(fpath),
                "sessions": s_cnt,
                "requests": r_cnt,
                "prompt_tokens": tok_cnt,
            }
        struct_budget = int(round((struct_share / (1.0 - struct_share)) * others_tokens))
    else:
        struct_budget = int(round(total_tokens * struct_share))
        if apps_share > 0.0:
            apps_budget = int(round(total_tokens * apps_share))
            apps_path = scen_dir / "apps_synth.nosys.jsonl"
            a_cnt, a_tok = _write_synth_apps_sessions(
                apps_path, token_budget=apps_budget, seed=seed
            )
            tasks_cfg.append({
                "name": "AgentBank_apps",
                "task_id": 0,
                "data_path": _rel_or_abs(apps_path, BENCH_DIR),
                "min_turns": None,
                "mu": 0,
                "sigma": 0,
                "seed": seed,
                "count": a_cnt,
            })
            manifest_tasks["apps"] = {
                "task": "AgentBank_apps",
                "path": str(apps_path),
                "sessions": a_cnt,
                "requests": a_cnt,
                "prompt_tokens": a_tok,
            }

    struct_path = scen_dir / "struct_freq.nosys.jsonl"
    s_cnt, s_tok, unique_headers, top20_reqs = _write_struct_sessions(
        struct_path,
        variants=variants,
        prefix_tokens=prefix_tokens,
        body_tokens=body_tokens,
        page_size=page_size,
        alpha=alpha,
        token_budget=struct_budget,
        seed=seed,
    )
    tasks_cfg.append({
        "name": "Struct",
        "task_id": 4,
        "data_path": _rel_or_abs(struct_path, BENCH_DIR),
        "min_turns": None,
        "mu": 0,
        "sigma": 0,
        "seed": seed,
        "count": s_cnt,
    })
    manifest_tasks["struct"] = {
        "task": "Struct",
        "path": str(struct_path),
        "sessions": s_cnt,
        "requests": s_cnt,
        "prompt_tokens": s_tok,
    }

    total_prompt_tokens = sum(t["prompt_tokens"] for t in manifest_tasks.values())
    total_requests = sum(t["requests"] for t in manifest_tasks.values())
    for t in manifest_tasks.values():
        t["share"] = round(t["prompt_tokens"] / max(1, total_prompt_tokens), 4)

    top20_count = max(1, int(round(0.2 * variants)))
    manifest = {
        "scenario": scenario,
        "variants": variants,
        "unique_prefix_headers": unique_headers,
        "prefix_tokens": prefix_tokens,
        "body_tokens": body_tokens,
        "page_size": page_size,
        "zipf_alpha": alpha,
        "top20_count": top20_count,
        "top20_req_share": round(top20_reqs / max(1, s_cnt), 4),
        "duration_s": duration_s,
        "prompt_tokens": total_prompt_tokens,
        "requests": total_requests,
        "tasks": manifest_tasks,
    }

    scen_dir.mkdir(parents=True, exist_ok=True)
    (scen_dir / "tasks.yaml").write_text(
        _render_tasks_yaml(scenario, alpha, variants, duration_s, tasks_cfg),
        encoding="utf-8",
    )
    (scen_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"[{scenario}] K={variants} alpha={alpha:.2f} unique_headers={unique_headers} "
        f"top20_req_share={manifest['top20_req_share']:.1%} "
        f"total={total_prompt_tokens / 1e6:.2f}M tok / {total_requests:,} reqs -> {scen_dir}"
    )
    return manifest


def main() -> int:
    p = argparse.ArgumentParser(description="Build FrequenceExp workloads")
    p.add_argument("--scenarios", default="A1,A2,B", help="Comma-separated: A1,A2,B")
    p.add_argument("--sweep-alpha", default="", help="Comma-separated alphas, e.g. 0.0,0.8,1.0,1.2")
    p.add_argument("--sweep-base", default="A2", choices=("A1", "A2", "B"))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--support-dir", default=str(DEFAULT_SUPPORT_DIR))
    p.add_argument("--total-tokens", type=int, default=DEFAULT_TOTAL_TOKENS)
    p.add_argument("--duration-s", type=float, default=DEFAULT_DURATION_S)
    p.add_argument("--prefix-tokens", type=int, default=DEFAULT_PREFIX_TOKENS)
    p.add_argument("--body-tokens", type=int, default=DEFAULT_BODY_TOKENS)
    p.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE)
    p.add_argument("--k-a1", type=int, default=200)
    p.add_argument("--k-a2", type=int, default=150)
    p.add_argument("--k-b", type=int, default=150)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--skip-missing-support", action="store_true")
    args = p.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    support_dir = pathlib.Path(args.support_dir)

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    k_map = {"A1": args.k_a1, "A2": args.k_a2, "B": args.k_b}
    for scen in scenarios:
        if scen not in k_map:
            raise SystemExit(f"Unknown scenario: {scen}")
        build_scenario(
            scen,
            out_dir=out_dir,
            support_dir=support_dir,
            total_tokens=args.total_tokens,
            duration_s=args.duration_s,
            prefix_tokens=args.prefix_tokens,
            body_tokens=args.body_tokens,
            page_size=args.page_size,
            variants=k_map[scen],
            alpha=args.alpha,
            seed=args.seed,
            skip_missing_support=args.skip_missing_support,
        )

    alphas = [a.strip() for a in args.sweep_alpha.split(",") if a.strip()]
    for a_str in alphas:
        a_val = float(a_str)
        scen = f"sweep_{args.sweep_base}_a{a_val:g}"
        build_scenario(
            scen,
            out_dir=out_dir,
            support_dir=support_dir,
            total_tokens=args.total_tokens,
            duration_s=args.duration_s,
            prefix_tokens=args.prefix_tokens,
            body_tokens=args.body_tokens,
            page_size=args.page_size,
            variants=k_map[args.sweep_base],
            alpha=a_val,
            seed=args.seed,
            skip_missing_support=args.skip_missing_support,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
