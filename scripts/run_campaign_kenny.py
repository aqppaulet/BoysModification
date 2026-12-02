#!/usr/bin/env python3
"""Run unchanged A-D comparisons plus the supplied Multisplit paper subset."""
import collections
import csv
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from prepare_gpumultisplit import prepare_headers

ROOT=Path(__file__).resolve().parents[1]

def atomic(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def main():
    (ROOT/'results').mkdir(exist_ok=True)
    lock=(ROOT/'results/pipeline.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=ROOT/'results'/('campaign_'+stamp);out.mkdir()
    (ROOT/'results/ULTIMA_CAMPANA.txt').write_text(str(out)+'\n')
    os.environ.update(CXX='/usr/bin/g++-12',CUDAHOSTCXX='/usr/bin/g++-12',
                      CUDA_VISIBLE_DEVICES='0',BOYS_SEED='20241101',OMP_NUM_THREADS='4')
    state={'state':'building_native','started_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
           'results':str(out),'phases':{},'pid':os.getpid()}
    atomic(out/'status.json',state)
    print('Campaña:',out,flush=True)
    manifest={'scope':'Boys A-D + actual 2017 BMS integration + native BMS subset',
              'boys_input_power':22,'cpu_threads':4,'boys_process_repeats':3,
              'boys_inner_samples':10,'seed':20241101,'native_samples_per_algorithm':50,
              'native_buckets':[2,4,8,16,32,64,128,256],'native_powers':[22,25],
              'native_types':'uint32 keys, optional uint32 values/indices',
              'native_distribution':'uniform full uint32 domain, equal-width delta buckets',
              'native_baseline':'current CUB reduced-bit radix sort on the same delta bucket bits',
              'not_reproduced':'WMS, SSSP, all nonuniform distributions, full 32-bit radix sort and histogram applications',
              'papers':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'referencia').glob('*.pdf')},
              'sanitizer_observation':'Installed CUDA 12.0 Compute Sanitizer could not instrument target (exit 255); no clean sanitizer claim. Exact permutation and GMP checks remain mandatory.',
              'upstream':json.loads((ROOT/'third_party/SOURCES.json').read_text())}
    atomic(out/'metadata.json',manifest)
    def phase(name,work):
        state['state']=name
        state['phases'][name]={'started_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'state':'running'}
        atomic(out/'status.json',state)
        work()
        state['phases'][name].update(state='complete',finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        atomic(out/'status.json',state)
    def build_native():
        target=ROOT/'build'/('native_'+stamp);target.mkdir(parents=True)
        prepare_headers(target/'gpumultisplit')
        cmd=['nvcc','-std=c++17','-O3','-arch=sm_86','-ccbin','/usr/bin/g++-12','-DCOMPUTE__=86',
             '-I'+str(target),'-I'+str(target/'gpumultisplit'),str(ROOT/'native_multisplit.cu'),
             '-o',str(target/'native_multisplit')]
        atomic(out/'native_build_command.json',{'command':cmd})
        print('Compilando BMS nativo de los autores...',flush=True)
        with (out/'native_compilation.log').open('w') as f:
            subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=600)
        state['native_binary']=str(target/'native_multisplit')
    def boys():
        cmd=['bash',str(ROOT/'ejecutar_optimizacion.sh'),'--min-power','22','--max-power','22',
             '--threads','4','--repeats','3','--seed','20241101']
        subprocess.run(cmd,cwd=ROOT,check=True)
        directory=Path((ROOT/'results/ULTIMA_PRUEBA.txt').read_text().strip())
        stat=json.loads((directory/'status.json').read_text())
        if stat['state']!='complete' or stat['benchmark_processes']!=54 or stat['memory_omissions']!=0:
            raise RuntimeError('Boys campaign incomplete: '+str(stat))
        rows=list(csv.DictReader((directory/'raw.csv').open()))
        counts=collections.Counter(r['phase'] for r in rows)
        if counts!={'validation':36,'permutation_stress':16,'benchmark':54} or any(r['status']!='passed' for r in rows):
            raise RuntimeError('Unexpected Boys validation/benchmark coverage: '+str(counts))
        state['boys_results']=str(directory);state['boys_counts']=dict(counts)
    native_dir=out/'native';native_dir.mkdir()
    def execute_native(count,buckets,pairs,samples,distribution,phase_name):
        name=f'{phase_name}_{count}_{buckets}_{int(pairs)}_{distribution}'
        log=native_dir/(name+'.json')
        cmd=[state['native_binary'],str(count),str(buckets),str(int(pairs)),str(samples),distribution,'20241101']
        result=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=180)
        (native_dir/(name+'.stderr')).write_text(result.stderr)
        if result.returncode:
            log.write_text(result.stdout)
            raise RuntimeError('Native case failed: '+name+'\n'+result.stderr[-2500:])
        value=json.loads(result.stdout);atomic(log,value)
        if not value['validated']:raise RuntimeError('Native case not validated: '+name)
        return value
    def validate_native():
        cases=0
        for count in [31,257,1025,32771]:
            for buckets in manifest['native_buckets']:
                for pairs in [False,True]:
                    execute_native(count,buckets,pairs,2,'uniform','validation');cases+=1
        for buckets in manifest['native_buckets']:
            for pairs in [False,True]:
                execute_native(32771,buckets,pairs,2,'single_bucket','validation');cases+=1
        state['native_validation_cases']=cases
        print('Validación nativa:',cases,'casos aprobados (colas y concentración en un bucket)',flush=True)
    def benchmark_native():
        rows=[]
        fields=['power','count','buckets','pairs','distribution','samples','seed','input_hash','validated','cub_version',
                'bms_mean_ms','bms_median_ms','bms_sd_ms','cub_mean_ms','cub_median_ms','cub_sd_ms',
                'speedup_vs_cub','bms_aux_bytes','cub_aux_bytes','bms_gitems_s','cub_gitems_s']
        sample_fields=['power','count','buckets','pairs','algorithm','sample','time_ms']
        with (native_dir/'comparison.csv').open('w') as f,(native_dir/'samples.csv').open('w') as sf:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            samples_writer=csv.DictWriter(sf,fieldnames=sample_fields);samples_writer.writeheader()
            for power in manifest['native_powers']:
                for buckets in manifest['native_buckets']:
                    for pairs in [False,True]:
                        value=execute_native(1<<power,buckets,pairs,50,'uniform','benchmark')
                        value['power']=power
                        writer.writerow({k:value[k] for k in fields});f.flush()
                        for algorithm in ['bms','cub']:
                            for i,ms in enumerate(value[algorithm+'_samples_ms'],1):
                                samples_writer.writerow(dict(power=power,count=1<<power,buckets=buckets,pairs=pairs,
                                    algorithm=algorithm,sample=i,time_ms=ms))
                        sf.flush();rows.append(value)
                        print(f'BMS nativo 2^{power}, {buckets} buckets, pairs={pairs}: {value["bms_median_ms"]:.6f} ms; speedup={value["speedup_vs_cub"]:.3f}',flush=True)
        state['native_benchmark_cases']=len(rows);state['native_saved_timing_samples']=len(rows)*50*2
    try:
        phase('build_native',build_native)
        phase('validate_native',validate_native)
        phase('boys',boys)
        phase('benchmark_native',benchmark_native)
        state.update(state='complete',finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        (out/'RESUMEN_GENERAL.txt').write_text(
            'Campaña completa: Boys en RTX A1000, ocho variantes GPU y CPU de cuatro hilos.\n'
            '36 validaciones numéricas, 16 pruebas de permutación y 54 procesos de rendimiento aprobados.\n'
            'BMS nativo: 80 casos de validación y 32 comparaciones, con 50 muestras por algoritmo.\n'
            'Se conserva la distinción entre adaptación propia y código BMS de los autores.\n'
            'Sin transferencia de datos ni SSH en los tiempos.\n'
            'No se reproduce todo el artículo Multisplit: consultar alcance en metadata.json.\n'
            'La instrumentación Compute Sanitizer instalada no funcionó; no se certifica ausencia de carreras con esa herramienta.\n'
            'Resultados Boys: '+state['boys_results']+'\n'
            'Resultados BMS nativo: '+str(native_dir)+'\n')
    except BaseException as exc:
        state.update(state='failed_or_interrupted',reason=str(exc));raise
    finally:atomic(out/'status.json',state)
    print((out/'RESUMEN_GENERAL.txt').read_text(),flush=True)

if __name__=='__main__':main()
