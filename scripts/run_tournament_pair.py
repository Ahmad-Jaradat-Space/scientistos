from __future__ import annotations

import argparse
import json
from pathlib import Path

from scientistos.evals.benchmark_war import (
    BenchmarkCommand,
    BudgetSpec,
    LocalBenchmarkRunner,
    paired_records_from_manifests,
)


def main() -> None:
    ap=argparse.ArgumentParser(description='Run one strictly matched ScientistOS-vs-baseline benchmark pair.')
    ap.add_argument('config', help='JSON tournament-pair configuration')
    ap.add_argument('--output', default='victory-records.json')
    args=ap.parse_args()
    cfg=json.loads(Path(args.config).read_text(encoding='utf-8'))
    budget=BudgetSpec(**cfg['budget'])
    common=dict(
        workspace=cfg['workspace'], budget=budget, tool_access=tuple(cfg.get('tool_access',[])),
        data_snapshot=cfg['data_snapshot'], seed=int(cfg['seed'])
    )
    runner=LocalBenchmarkRunner()
    def spec(command):
        return BenchmarkCommand(
            benchmark=cfg['benchmark'], capability=cfg['capability'], command=tuple(command),
            results_file=cfg.get('results_file','results.json'), artifacts_dir=cfg.get('artifacts_dir'),
            environment_allowlist=tuple(cfg.get('environment_allowlist',[])),
        )
    sm=runner.run(spec(cfg['scientistos_command']),scaffold='scientistos',**common)
    bm=runner.run(spec(cfg['baseline_command']),scaffold=cfg['baseline_name'],**common)
    sr,br=paired_records_from_manifests(sm,bm,blind_adjudication=bool(cfg.get('blind_adjudication',False)))
    out=Path(args.output)
    payload=[]
    for r in (sr,br):
        d=r.__dict__.copy(); d['scores']=list(r.scores); payload.append(d)
    out.write_text(json.dumps(payload,sort_keys=True,indent=2),encoding='utf-8')
    print(out)

if __name__=='__main__':
    main()
