#!/usr/bin/env python3
"""Validate and compare grouping variants on one CUDA server, same input seed."""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import statistics as stats
import subprocess
import sys
from build_optimization import ROOT, VARIANTS, build

FIELDS = ['phase', 'variant', 'backend', 'scenario', 'power', 'repeat', 'status',
          'key_ms', 'sort_ms', 'evaluation_ms', 'total_ms', 'histogram_ms',
          'scan_ms', 'scatter_ms', 'device_array_bytes', 'sort_aux_bytes',
          'packing_ms','reorder_ms','gather_ms','lookback_bytes','lookback_capacity','lookback_blocks',
          'cub_version', 'input_hash', 'sort_validated', 'log', 'reason']

def capture(cmd):
    r = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(' '.join(cmd) + '\n' + r.stdout[-3000:])
    return r.stdout.strip()

def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)

def available_ram():
    m = re.search(r'^MemAvailable:\s+(\d+)', Path('/proc/meminfo').read_text(), re.M)
    return int(m[1]) * 1024

def enough_memory(backend, scenario, power):
    n = 1 << power
    output = 8 if scenario == 'single' else 200
    # Includes the exact, untimed host verification arrays for sorted GPU cases.
    host = int(1.25 * n * (9 + output + (9 if backend == 'cuda' else 0))) + (256 << 20)
    if host > available_ram() * .75:
        return False, 'RAM: conservative estimate including sorting validation'
    if backend == 'cuda':
        free = int(capture(['nvidia-smi', '-i', os.environ['CUDA_VISIBLE_DEVICES'],
                           '--query-gpu=memory.free', '--format=csv,noheader,nounits']).splitlines()[0]) * 2**20
        # CUB workspace is version-dependent. CUDA_CHECK is the final allocation guard.
        estimate = int(1.2 * n * (19 + output + 64)) + (256 << 20)
        if estimate > free * .90:
            return False, 'VRAM: conservative estimate including temporary storage'
    return True, ''

def summarize(out):
    expected_repeats=json.loads((out/'metadata.json').read_text())['arguments']['repeats']
    rows = list(csv.DictReader((out / 'raw.csv').open()))
    groups = {}
    for r in rows:
        if r['phase'] == 'benchmark' and r['status'] == 'passed':
            groups.setdefault((r['variant'], r['backend'], r['scenario'], r['power']), []).append(r)
    result = []
    for key, rr in groups.items():
        totals = [float(r['total_ms']) for r in rr]
        item = dict(zip(['variant', 'backend', 'scenario', 'power'], key))
        item.update(process_repeats=len(rr), samples_per_process=10,
            median_total_ms=stats.median(totals), mean_total_ms=stats.mean(totals),
            stddev_process_mean_ms=stats.stdev(totals) if len(totals) > 1 else 0.)
        for field in ['key_ms','sort_ms','evaluation_ms','histogram_ms','scan_ms','scatter_ms','packing_ms','reorder_ms','gather_ms']:
            values = [float(r[field]) for r in rr if r[field] != '']
            item['mean_' + field] = stats.mean(values) if values else ''
        item.update(device_array_bytes=rr[0]['device_array_bytes'], sort_aux_bytes=rr[0]['sort_aux_bytes'],
                    lookback_bytes=rr[0]['lookback_bytes'],lookback_capacity=rr[0]['lookback_capacity'],
                    lookback_blocks=rr[0]['lookback_blocks'])
        result.append(item)
    if result:
        with (out / 'summary.csv').open('w') as f:
            w = csv.DictWriter(f, fieldnames=list(result[0])); w.writeheader(); w.writerows(result)
    comparisons = []
    for r in result:
        base = next((x for x in result if x['variant']=='cub_full' and x['backend']=='cuda'
                     and x['scenario']==r['scenario'] and x['power']==r['power']), None)
        if (r['backend'] != 'cuda' or base is None or
            r['process_repeats'] != expected_repeats or base['process_repeats'] != expected_repeats):
            continue
        comparisons.append(dict(variant=r['variant'],scenario=r['scenario'],power=r['power'],
            baseline='cub_full',baseline_total_ms=base['median_total_ms'],
            candidate_total_ms=r['median_total_ms'],
            total_speedup=base['median_total_ms']/r['median_total_ms'],
            total_reduction_percent=100*(1-r['median_total_ms']/base['median_total_ms']),
            sort_speedup=(float(base['mean_sort_ms'])/float(r['mean_sort_ms']))
                         if r['mean_sort_ms'] and float(r['mean_sort_ms']) > 0 else '',
            baseline_aux_bytes=base['sort_aux_bytes'],candidate_aux_bytes=r['sort_aux_bytes']))
    if comparisons:
        with (out / 'comparison.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(comparisons[0]));w.writeheader();w.writerows(comparisons)
    circular=[]
    for r in result:
        base=next((x for x in result if x['variant']=='onesweep_full' and x['backend']=='cuda'
                   and x['scenario']==r['scenario'] and x['power']==r['power']),None)
        if r['variant']=='onesweep_circular' and base and r['process_repeats']==expected_repeats and base['process_repeats']==expected_repeats:
            circular.append(dict(scenario=r['scenario'],power=r['power'],baseline='onesweep_full',candidate='onesweep_circular',
                baseline_total_ms=base['median_total_ms'],candidate_total_ms=r['median_total_ms'],
                total_speedup=base['median_total_ms']/r['median_total_ms'],
                sort_speedup=float(base['mean_sort_ms'])/float(r['mean_sort_ms']),
                baseline_aux_bytes=base['sort_aux_bytes'],candidate_aux_bytes=r['sort_aux_bytes'],
                baseline_lookback_bytes=base['lookback_bytes'],candidate_lookback_bytes=r['lookback_bytes'],
                lookback_blocks=r['lookback_blocks'],ring_capacity=r['lookback_capacity']))
    if circular:
        with (out/'circular_vs_full.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(circular[0]));w.writeheader();w.writerows(circular)
    text = ['Comparación respecto a CUB con los 8 bits originales. Tiempos en ms.',
            'Total = claves + agrupación + Boys. Transferencias y validación fuera del tiempo.',
            'Speedup > 1 favorece al candidato; < 1 favorece a CUB.', '']
    for r in comparisons:
        text.append(f"{r['scenario']} 2^{r['power']} {r['variant']}: "
                    f"{r['candidate_total_ms']:.6f} ms, speedup {r['total_speedup']:.3f}x")
    for r in circular:
        text.append(f"Circular/full {r['scenario']} 2^{r['power']}: "
                    f"{r['total_speedup']:.3f}x total, {r['sort_speedup']:.3f}x sort. "
                    f"Lookback {r['baseline_lookback_bytes']} -> {r['candidate_lookback_bytes']} bytes.")
    if not comparisons:
        text.append('Todavía no hay comparaciones válidas.')
    (out / 'RESUMEN.txt').write_text('\n'.join(text)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--min-power',type=int,default=22)
    p.add_argument('--max-power',type=int,default=22)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--seed',type=int,default=20241101)
    p.add_argument('--timeout',type=int,default=1800)
    a=p.parse_args()
    if not 15 <= a.min_power <= a.max_power <= 27 or a.repeats < 2 or a.threads < 1:
        p.error('Require 15 <= min-power <= max-power <= 27, repeats >= 2, threads >= 1')
    if not shutil.which('nvcc'):
        p.error('No nvcc. El lanzador busca /usr/local/cuda-12.8/bin y /usr/local/cuda/bin.')
    if os.environ.get('CUDA_VISIBLE_DEVICES','0').isdigit() is False:
        p.error('CUDA_VISIBLE_DEVICES debe ser un solo índice numérico')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
    os.environ['OMP_NUM_THREADS']=str(a.threads);os.environ['BOYS_SEED']=str(a.seed)
    cxx=os.environ.get('CXX') or shutil.which('g++-12') or shutil.which('g++')
    if not cxx:p.error('No se encontró un compilador g++')
    os.environ['CXX']=cxx;os.environ['CUDAHOSTCXX']=os.environ.get('CUDAHOSTCXX',cxx)
    gpu=capture(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],
                 '--query-gpu=name,compute_cap,memory.total','--format=csv,noheader'])
    capability=gpu.split(',')[1].strip().replace('.','')
    nvcc=capture(['nvcc','--version'])
    if int(capability)<75 and re.search(r'release 1[3-9]\.',nvcc):
        p.error('Esta GPU necesita un Toolkit CUDA <=12.9; no cambiar el controlador')
    stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=ROOT/'results'/stamp;out.mkdir(parents=True)
    (ROOT/'results/ULTIMA_PRUEBA.txt').write_text(str(out)+'\n')
    metadata={'arguments':vars(a),'gpu':gpu,'arch':capability,'nvcc':nvcc,
        'compiler':capture([cxx,'--version']),'hostname':capture(['hostname']),
        'lscpu':capture(['lscpu']),'samples_per_process':10,'transfers_included':False,
        'nvidia_smi_before':capture(['nvidia-smi']),
        'permutation_check':'all sorted records, stable and bitwise, outside timing',
        'scope':'Previous A-D campaign plus actual 2017 GpuMultisplit BMS kernels adapted to Boys from paperkenny.pdf.',
        'authors_multisplit_adapter':'BMS 64/128 buckets for 50/75 active categories; uint8 keys -> uint32 keys and uint32 indices; FP64 gather; all preparation and gather timed',
        'authors_multisplit_port':'legacy __ballot/__shfl intrinsics changed to sync variants with active masks; published block/tile parameters retained; validation required on sm_86',
        'onesweep_adapter':'uint8 key -> uint32 inverted key + uint32 index, then gather FP64 x; all packing, initialization and gathering timed',
        'circular_control':'same GPUOpen kernel, state capacity=max(128,Nmax/4096) vs 128; original MAX_LOOK_BACK=64 unchanged',
        'fallback_adapter':'authors CSDLDFInclusive<8,4>, followed by inclusive-to-exclusive conversion, included in scan time',
        'third_party':json.loads((ROOT/'third_party/SOURCES.json').read_text()),
        'sources':{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest()
                   for d in ['scripts','include'] for f in (ROOT/d).glob('*') if f.is_file()}}
    atomic_json(out/'metadata.json',metadata)
    status={'state':'building','results':str(out)};atomic_json(out/'status.json',status)
    print('Resultados:',out,flush=True)
    bins={}
    try:
        for v in VARIANTS:
            dest=ROOT/'build'/v
            # A fresh generated tree/compiler command is required for every campaign.
            if dest.exists():
                dest.rename(ROOT/'build'/f'{v}_prev_{stamp}')
            print('Compilando:',v,flush=True);bins[v]=build(v,capability,max_power=a.max_power)
        with (out/'raw.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader();f.flush()
            expected_hash={}
            def execute(phase,variant,backend,scenario,power,repeat,xmax=40):
                row=dict(phase=phase,variant=variant,backend=backend,scenario=scenario,
                         power=power,repeat=repeat)
                mode='test' if phase=='validation' else 'run'
                okay,reason=enough_memory(backend,scenario,power)
                if not okay:
                    row.update(status='skipped_memory',reason=reason)
                    writer.writerow(row);f.flush();return False
                log=out/f'{phase}_{variant}_{backend}_{scenario}_{power}_{repeat}_{xmax}.log'
                cmd=[str(bins[variant]),'host' if backend=='cpu' else 'device',
                     scenario,mode,str(power),'24',str(xmax)]
                row['log']=log.name
                try:
                    with log.open('w') as stream:
                        stream.write(json.dumps(cmd)+'\n');stream.flush()
                        r=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,timeout=a.timeout)
                    text=log.read_text()
                    if r.returncode or (mode=='test' and 'passed.' not in text):
                        raise RuntimeError(f'Falló {log.name}. Revisa ese registro.')
                    if backend=='cuda' and variant!='unsorted' and 'sort_validation: passed' not in text:
                        raise RuntimeError('Falta validación de permutación en '+log.name)
                    row['sort_validated']=backend=='cuda' and variant!='unsorted'
                    for label,key in [('key generation','key_ms'),('input sorting','sort_ms'),
                         ('boys evaluation','evaluation_ms'),('total','total_ms'),('histogram','histogram_ms'),
                         ('scan','scan_ms'),('scatter','scatter_ms'),('device_array_bytes','device_array_bytes'),
                         ('packing','packing_ms'),('reorder','reorder_ms'),('gather','gather_ms'),
                         ('lookback_bytes','lookback_bytes'),('lookback_capacity','lookback_capacity'),('lookback_blocks','lookback_blocks'),
                         ('sort_aux_bytes','sort_aux_bytes'),('cub_version','cub_version'),('input_hash','input_hash')]:
                        m=re.search(r'^'+label+r': ([\da-fA-F.eE+-]+)',text,re.M)
                        if m:row[key]=m[1]
                    if backend=='cpu':row['total_ms']=row['evaluation_ms']
                    if 'total_ms' not in row or float(row['total_ms'])<=0:
                        raise RuntimeError('Tiempo ausente o inválido: '+log.name)
                    identity=(scenario,power,xmax)
                    if not row.get('input_hash'):
                        raise RuntimeError('Falta input_hash: '+log.name)
                    if identity in expected_hash and expected_hash[identity]!=row['input_hash']:
                        raise RuntimeError('Las entradas no coinciden: '+log.name)
                    expected_hash[identity]=row['input_hash'];row['status']='passed'
                except BaseException as exc:
                    row.update(status='failed',reason=str(exc));writer.writerow(row);f.flush();raise
                writer.writerow(row);f.flush()
                print(f"{phase}: {scenario} 2^{power} {backend}/{variant} {row['total_ms']} ms",flush=True)
                return True
            combinations=[('unsorted','cpu')]+[(v,'cuda') for v in VARIANTS]
            status['state']='validation';atomic_json(out/'status.json',status)
            for scenario in ['single','incremental']:
                for v,backend in combinations:
                    for power,xmax in [(15,40),(10,0)]:
                        if not execute('validation',v,backend,scenario,power,0,xmax):
                            raise RuntimeError('No hay memoria para completar la validación previa')
            # Exercise actual ring reuse before any benchmark conclusions. GMP stays
            # in the smaller checks above; the complete permutation is checked here.
            status['state']='permutation_stress';atomic_json(out/'status.json',status)
            for scenario in ['single','incremental']:
                for v in ['multisplit_authors','multisplit_fallback','onesweep_full','onesweep_circular']:
                    for power in sorted({min(20,a.max_power),a.max_power}):
                        if not execute('permutation_stress',v,'cuda',scenario,power,0):
                            raise RuntimeError('No hay memoria para la comprobación completa de permutación')
            status['state']='benchmark';atomic_json(out/'status.json',status)
            order=random.Random(a.seed)
            for repeat in range(1,a.repeats+1):
                for power in range(a.min_power,a.max_power+1):
                    for scenario in ['single','incremental']:
                        jobs=combinations.copy();order.shuffle(jobs)
                        for v,backend in jobs:execute('benchmark',v,backend,scenario,power,repeat)
            summarize(out)
            rows=list(csv.DictReader((out/'raw.csv').open()))
            nbench=sum(r['phase']=='benchmark' and r['status']=='passed' for r in rows)
            nskip=sum(r['status']=='skipped_memory' for r in rows)
            status.update(state='complete_with_memory_omissions' if nskip else 'complete',
                          benchmark_processes=nbench,memory_omissions=nskip)
    except BaseException as exc:
        status.update(state='failed_or_interrupted',reason=str(exc))
        if (out/'raw.csv').exists():summarize(out)
        raise
    finally:
        atomic_json(out/'status.json',status)
    print((out/'RESUMEN.txt').read_text(),flush=True)

if __name__=='__main__':main()
