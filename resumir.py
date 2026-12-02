"""Report paired measurements against each variant's own grouping control."""
from pathlib import Path
import argparse
import csv
import json
import statistics as stats

from scripts.pacheco_kernels import VARIANTS

parser = argparse.ArgumentParser()
parser.add_argument('results', type=Path)
args = parser.parse_args()
out = args.results
status = json.loads((out / 'status.json').read_text())
if status['state'] != 'complete':
    raise SystemExit(f"Campaign status: {status['state']}")
with (out / 'raw.csv').open(newline='') as f:
    raw = list(csv.DictReader(f))
with (out / 'summary.csv').open(newline='') as f:
    summary = list(csv.DictReader(f))
with (out / 'metadata.json').open() as f:
    metadata = json.load(f)
repeats = metadata['arguments']['repeats']
bench = [r for r in raw if r['phase'] == 'benchmark']
if not all(r['status'] == 'passed' for r in raw):
    raise ValueError('A process did not pass')
by_case = {(r['scenario'], r['power'], r['variant'], r['backend']): r for r in summary}
by_round = {(r['scenario'], r['power'], r['variant'], r['repeat']): r for r in bench
            if r['backend'] == 'cuda'}
output = []
for row in summary:
    if row['backend'] != 'cuda':
        continue
    scenario, power, variant = (row[k] for k in ('scenario', 'power', 'variant'))
    control = VARIANTS.get(variant, ('cub_full', 0, False))[0]
    base = by_case[scenario, power, control, 'cuda']
    times = [float(by_round[scenario, power, variant, str(i)]['total_ms'])
             for i in range(1, repeats + 1)]
    base_times = [float(by_round[scenario, power, control, str(i)]['total_ms'])
                  for i in range(1, repeats + 1)]
    median = stats.median(times)
    if abs(median - float(row['median_total_ms'])) > 1e-9:
        raise ValueError(f'Median mismatch: {variant}/{scenario}')
    ratios = [b / t for b, t in zip(base_times, times)]
    output.append(dict(scenario=scenario, power=power, variant=variant, control=control,
                       key_mean_ms=row['mean_key_ms'], sort_mean_ms=row['mean_sort_ms'],
                       evaluation_mean_ms=row['mean_evaluation_ms'], total_median_ms=median,
                       process_mean_sd_ms=row['stddev_process_mean_ms'],
                       control_total_median_ms=base['median_total_ms'],
                       speedup_ratio_of_medians=stats.median(base_times) / median,
                       speedup_median_of_round_ratios=stats.median(ratios),
                       faster_rounds=sum(x > 1 for x in ratios),
                       measured_rounds=repeats))
with (out / 'comparacion_por_control.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(output[0]))
    writer.writeheader()
    writer.writerows(output)
for row in sorted(output, key=lambda r: (r['power'], r['scenario'], r['total_median_ms'])):
    print(f"{row['power']} {row['scenario']:11} {row['variant']:27} "
          f"Boys {float(row['evaluation_mean_ms']):6.3f} ms | "
          f"total {row['total_median_ms']:6.3f} ms | "
          f"{row['speedup_ratio_of_medians']:.3f}x vs {row['control']} | "
          f"{row['faster_rounds']}/{repeats} rounds faster")
