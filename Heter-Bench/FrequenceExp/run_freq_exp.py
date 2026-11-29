#!/usr/bin/env python3
"""Run FrequenceExp simulations by reusing sim_exp3_cells.py drivers."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
BENCH_DIR = HERE.parent
REPO = BENCH_DIR.parent
SIM_SCRIPTS_DIR = REPO / "Heter-Bench" / "mixexp" / "scripts" / "sim"

for _p in (str(REPO), str(REPO / "python"), str(SIM_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import yaml  # noqa: E402

from sim.analysis.opt_map import use_map_from_run, write_use_map  # noqa: E402
from sim.workload.arrival import TaskSpec  # noqa: E402
from sim.workload.session_data import load_tasks  # noqa: E402
from sim_exp3_cells import (  # noqa: E402
    _dump_records,
    _run_once,
    _service_model,
    _summarize,
)


def run_scenario(
    scenario: str,
    arms: list[str],
    *,
    data_dir: pathlib.Path,
    records_dir: pathlib.Path | None,
    cap: int,
    page: int,
    seed: int,
    skip_missing: bool,
    policy_config: dict | None = None,
) -> dict | None:
    tasks_yaml = data_dir / scenario / "tasks.yaml"
    if not tasks_yaml.is_file():
        msg = f"Missing tasks.yaml for {scenario}: {tasks_yaml}"
        if skip_missing:
            print(f"SKIP {msg}", file=sys.stderr)
            return None
        raise FileNotFoundError(msg)

    plan_tasks = yaml.safe_load(tasks_yaml.read_text(encoding="utf-8"))["tasks"]
    sessions = load_tasks(plan_tasks, base_dir=str(BENCH_DIR))
    specs = [TaskSpec.from_config(t) for t in plan_tasks]
    svc = _service_model()

    scen_res: dict = {}
    lru_res = None
    print(f"\n=== FrequenceExp: {scenario} (cap={cap}, page={page}) ===")
    for arm in arms:
        if arm == "lru":
            res = _run_once(
                sessions, specs, cap=cap, page=page, seed=seed,
                svc=svc, eviction_policy="lru",
            )
            lru_res = res
        elif arm in ("fifo", "lfu", "slru", "s3_fifo", "tlru", "heter_cache"):
            res = _run_once(
                sessions, specs, cap=cap, page=page, seed=seed,
                svc=svc, eviction_policy=arm,
                policy_config=policy_config if arm == "heter_cache" else None,
            )
        elif arm == "opt":
            if lru_res is None:
                lru_res = _run_once(
                    sessions, specs, cap=cap, page=page, seed=seed,
                    svc=svc, eviction_policy="lru",
                )
            with tempfile.TemporaryDirectory() as tmpdir:
                map_path = str(pathlib.Path(tmpdir) / "use_map.json")
                prev_res = lru_res
                for _it in range(3):
                    umap = use_map_from_run(prev_res, sessions, page_size=page)
                    write_use_map(map_path, umap)
                    prev_res = _run_once(
                        sessions, specs, cap=cap, page=page, seed=seed,
                        svc=svc, eviction_policy="opt", opt_use_map=map_path,
                    )
                res = prev_res
        else:
            raise ValueError(f"Unsupported arm: {arm}")

        stats = _summarize(res, svc)
        scen_res[arm] = stats
        if records_dir is not None:
            _dump_records(res, records_dir / scenario / f"{arm}.records.jsonl")
        print(
            f"  [{arm:12s}] hit={stats['hit_rate_pct']:6.2f}%  "
            f"ttft(p50/p90/p99)={stats['ttft_p50_ms']:6.1f}/"
            f"{stats['ttft_p90_ms']:6.1f}/{stats['ttft_p99_ms']:7.1f} ms"
        )
    return scen_res


def main() -> int:
    p = argparse.ArgumentParser(description="Run FrequenceExp simulations")
    p.add_argument("--scenarios", default="A1,A2,B")
    p.add_argument("--sweep-alpha", default="", help="e.g. 0.0,0.8,1.0,1.2")
    p.add_argument("--sweep-base", default="A2", choices=("A1", "A2", "B"))
    p.add_argument("--arms", default="lru,fifo,lfu,slru,s3_fifo,heter_cache,opt")
    p.add_argument("--data-dir", default=str(HERE / "data"))
    p.add_argument("--records-dir", default=str(HERE / "result" / "records"))
    p.add_argument("--out", default=str(HERE / "result" / "summary.json"))
    p.add_argument("--cap", type=int, default=198000)
    p.add_argument("--page", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-missing", action="store_true")
    p.add_argument(
        "--policy-config",
        default="",
        help='JSON policy_config passed to the heter_cache arm (e.g. {"regret_gate":{...}})',
    )
    args = p.parse_args()

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    for a_str in [a.strip() for a in args.sweep_alpha.split(",") if a.strip()]:
        scenarios.append(f"sweep_{args.sweep_base}_a{float(a_str):g}")
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    data_dir = pathlib.Path(args.data_dir)
    records_dir = pathlib.Path(args.records_dir) if args.records_dir else None
    out_path = pathlib.Path(args.out)

    summary = {}
    if out_path.is_file():
        summary = json.loads(out_path.read_text(encoding="utf-8"))

    for scen in scenarios:
        res = run_scenario(
            scen,
            arms,
            data_dir=data_dir,
            records_dir=records_dir,
            cap=args.cap,
            page=args.page,
            policy_config=json.loads(args.policy_config) if args.policy_config else None,
            seed=args.seed,
            skip_missing=args.skip_missing,
        )
        if res is not None:
            summary[scen] = res

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved summary -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
