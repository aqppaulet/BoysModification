#!/usr/bin/env python3
"""Generate isolated variants from verified original Boys sources."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import prepare
from prepare_gpumultisplit import prepare_headers
from pacheco_kernels import VARIANTS as PACHECO_VARIANTS, patch_kernels

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('unsorted', 'cub_full', 'multisplit', 'multisplit_authors', *PACHECO_VARIANTS)

def once(text, before, after):
    if text.count(before) != 1:
        raise RuntimeError('Unexpected source structure: ' + before[:100])
    return text.replace(before, after)

def build(variant, arch, generate_only=False, max_power=22):
    if variant not in VARIANTS:
        raise ValueError(variant)
    build_name = variant
    variant, block_size, reuse = PACHECO_VARIANTS.get(variant, (variant, 0, False))
    sorting = variant != 'unsorted'
    binary = prepare.prepare('cuda', sorting, 1, arch, generate_only=True)
    src = binary.parent
    dest = ROOT / 'build' / build_name
    if dest.exists():
        raise RuntimeError('Build already exists; use a fresh extraction: ' + str(dest))
    commands = json.loads((src / 'build-command.json').read_text())
    src.rename(dest)
    commands = [[v.replace(str(src), str(dest)) for v in cmd] for cmd in commands]
    path = dest / 'src/d_bulk.cu'
    text = path.read_text()
    setup = re.search(r'    // allocate temporary memory for sorting.*?\n    const int num_samples', text, re.S)
    if not setup:
        raise RuntimeError('Sorting allocation anchor missing')
    calls = list(re.finditer(r'CUDA_CHECK\(cub::DeviceRadixSort::SortPairsDescending\((.*?)\)\);', text, re.S))
    if len(calls) != 2:
        raise RuntimeError('Expected two radix sort calls')
    if sorting:
        original_return = '''    CUDA_CHECK(cudaMemcpy(h_x, d_x_sorted, x_size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_n, d_key_sorted, key_size, cudaMemcpyDeviceToHost));
    for (int i = 0; i < num_inputs; ++i) h_n[i] &= 0x3f;'''
        text = once(text, original_return,
            '    verify_and_return_sort(h_n, h_x, num_inputs, scenario == "single", d_key_sorted, d_x_sorted);')
        text = '#include "boys_sort_validation.h"\n' + text
        shutil.copy2(ROOT / 'include/boys_sort_validation.h', dest / 'include')
    if variant == 'cub_bits':
        text = re.sub(r'(CUDA_CHECK\(cub::DeviceRadixSort::SortPairsDescending\(.*?)num_inputs\)\);',
            r'\1num_inputs, 0, scenario == "single" ? 7 : 8));', text, flags=re.S)
    custom = variant in ('multisplit','multisplit_fallback','onesweep_full','onesweep_circular','multisplit_authors')
    onesweep = variant.startswith('onesweep_')
    authors = variant == 'multisplit_authors'
    if custom:
        if authors:
            constructor = 'boys_opt::AuthorsMultisplit optimized(num_inputs, scenario == "single" ? 50 : 75);'
        elif onesweep:
            constructor = 'boys_opt::OneSweep optimized(num_inputs, scenario == "single" ? 50 : 75);'
        else:
            constructor = ('boys_opt::Multisplit optimized(num_inputs, scenario == "single" ? 50 : 75, '
                           + ('true' if variant == 'multisplit_fallback' else 'false') + ');')
        setup = re.search(r'    // allocate temporary memory for sorting.*?\n    const int num_samples', text, re.S)
        text = text[:setup.start()] + '''    void* d_tmp = nullptr;
    size_t d_tmp_size = 0;
    ''' + constructor + '''

    const int num_samples''' + text[setup.end():]
        text, replaced = re.subn(r'CUDA_CHECK\(cub::DeviceRadixSort::SortPairsDescending\(.*?\)\);',
            'optimized.run(d_key, d_key_sorted, d_x, d_x_sorted);', text, flags=re.S)
        if replaced != 1:
            raise RuntimeError('Expected one timed sort call after removing setup')
        text = once(text, '        kernel_time["sort"] += elapsed_time;',
                    '        kernel_time["sort"] += elapsed_time;\n        optimized.accumulate();')
        text = once(text, '    kernel_time["key"] /= num_samples;',
                    '    optimized.print(num_samples);\n    kernel_time["key"] /= num_samples;')
        header = 'boys_multisplit_authors.cuh' if authors else ('boys_onesweep.cuh' if onesweep else 'boys_multisplit.cuh')
        text = '#include "'+header+'"\n' + text
        shutil.copy2(ROOT / 'include' / header, dest / 'include')
        if authors:
            prepare_headers(dest / 'include/gpumultisplit')
            flags=[f'-DCOMPUTE__={arch}', f'-I{dest}/include/gpumultisplit']
            commands=[[cmd[0],*flags,*cmd[1:]] for cmd in commands]
        elif onesweep:
            target = dest / 'include/ParallelPrimitives';target.mkdir()
            for name in ['RadixSortConfigs.h','RadixSortKernels.h']:
                shutil.copy2(ROOT/'third_party/orochi/ParallelPrimitives'/name,target/name)
            config=target/'RadixSortConfigs.h'
            config.write_text(once(config.read_text(),'constexpr int LOOKBACK_TABLE_SIZE = 1024;',
                                   'constexpr int LOOKBACK_TABLE_SIZE = BOYS_ORO_LOOKBACK_SIZE;'))
            kernel=target/'RadixSortKernels.h'
            kernel.write_text(once(kernel.read_text(),'RADIX_SORT_KEY_TYPE keys[REORDER_NUMBER_OF_ITEM_PER_THREAD];',
                                   'RADIX_SORT_KEY_TYPE keys[REORDER_NUMBER_OF_ITEM_PER_THREAD] = {};'))
            circular=variant=='onesweep_circular'
            capacity=128 if circular else max(128,1 << (max_power-12))
            flags=[f'-DBOYS_ORO_LOOKBACK_SIZE={capacity}',f'-DBOYS_ORO_CIRCULAR={int(circular)}']
            # Every CUDA compile/link command uses the same constants.
            commands=[[cmd[0],*flags,*cmd[1:]] if cmd[0]=='nvcc' else cmd for cmd in commands]
        else:
            shutil.copytree(ROOT/'third_party/fallback',dest/'include/fallback')
    aux = 'optimized.auxiliary_bytes()' if custom else 'd_tmp_size'
    text = once(text, '    const int num_samples = 10;', f'''    printf("device_array_bytes: %llu\\n", static_cast<unsigned long long>(
        n_size + 2*x_size + 2*key_size + boys_size + h_LUT.table_size + counter_size));
    printf("sort_aux_bytes: %llu\\n", static_cast<unsigned long long>({aux}));
    printf("cub_version: %d\\n", CUB_VERSION);
    const int num_samples = 10;''')
    path.write_text(text)
    if block_size or reuse:
        patch_kernels(dest, block_size, reuse)
    (dest / 'build-command.json').write_text(json.dumps(commands, indent=2))
    if not generate_only:
        with (dest / 'compilation.log').open('w') as out:
            for cmd in commands:
                r = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT)
                if r.returncode:
                    out.flush()
                    tail = (dest / 'compilation.log').read_text()[-5000:]
                    raise RuntimeError('Falló la compilación: ' + str(dest) + '\n' + tail)
    receipt = {'variant': build_name, 'arch': arch, 'compiled': not generate_only,
        'files': {str(p.relative_to(dest)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in dest.rglob('*') if p.is_file() and p.suffix in ('.cu', '.cpp', '.h', '.cuh')}}
    (dest / 'source_signature.json').write_text(json.dumps(receipt, indent=2))
    return dest / 'bboys'

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('variant', choices=VARIANTS)
    p.add_argument('--arch', default='61')
    p.add_argument('--generate-only', action='store_true')
    p.add_argument('--max-power',type=int,default=22)
    args = p.parse_args()
    print(build(args.variant, args.arch, args.generate_only,args.max_power))
