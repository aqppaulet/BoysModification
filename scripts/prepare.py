#!/usr/bin/env python3
"""Create isolated builds from a verified, unchanged upstream snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import ctypes
import ctypes.util
import platform
import re
import os
import fcntl

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'upstream/Boys-function-GPU-library'
CONFIGS = [(0.25, 128, 8), (0.125, 256, 7), (0.0625, 512, 6),
           (0.03125, 1024, 5), (0.015625, 2048, 5),
           (0.0078125, 4096, 4), (0.00390625, 8192, 4),
           (0.001953125, 16384, 3)]

CPU_HEADER = r'''
#pragma once
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#define __global__
template<class T> int cudaMallocHost(T** p, size_t n) {
    *p = static_cast<T*>(std::malloc(n));
    if (!*p) throw std::bad_alloc();
    return 0;
}
inline int cudaFreeHost(void* p) { std::free(p); return 0; }
inline int cudaMemset(void* p, int v, size_t n) { std::memset(p,v,n); return 0; }
'''

GPU_HEADER = r'''
#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
inline void boysCudaCheck(cudaError_t code, const char* call, int line) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "CUDA failure at line %d: %s: %s\n", line, call,
                     cudaGetErrorString(code));
        std::exit(EXIT_FAILURE);
    }
}
#define CUDA_CHECK(call) boysCudaCheck((call), #call, __LINE__)
'''


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise RuntimeError('Upstream differs: ' + before[:90])
    return text.replace(before, after)


def prepare(*args, **kwargs):
    # Multiple diagnostic invocations may request the same generated source tree.
    (ROOT / 'build').mkdir(parents=True, exist_ok=True)
    with (ROOT / 'build/.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _prepare(*args, **kwargs)


def _prepare(backend, sorted_inputs, config, arch, taylor_only=False, system_gmp_runtime=False, generate_only=False):
    if backend == 'cuda' and not generate_only:
        version = subprocess.check_output(['nvcc', '--version'], text=True)
        match = re.search(r'release (\d+)\.(\d+)', version)
        if int(arch) < 75 and match and int(match[1]) >= 13:
            raise RuntimeError('Pascal/Volta require CUDA Toolkit <= 12.9; CUDA 13 cannot compile this GPU')
    manifest = json.loads((ROOT / 'upstream/source-manifest.json').read_text())
    for item in manifest['files']:
        data = (UPSTREAM / item['path']).read_bytes()
        digest = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        if digest != item['git_blob_sha1']:
            raise RuntimeError('Modified upstream: ' + item['path'])
    d, nx, k = CONFIGS[config]
    variant = f'{backend}_{"sorted" if sorted_inputs else "unsorted"}_lut{config}'
    if taylor_only:
        variant += '_taylor'
    build = ROOT / 'build' / variant
    build.mkdir(parents=True, exist_ok=True)
    for folder in ('src', 'include'):
        shutil.copytree(UPSTREAM / folder, build / folder, dirs_exist_ok=True)
    # Header self-containment; the source relies on transitive includes.
    mp_header = build / 'include/mp.h'
    mp_header.write_text('#include <string>\n#include <cstddef>\n' + mp_header.read_text())
    for filename in ('mp.cu', 'h_bulk.cu'):
        path = build / 'src' / filename
        path.write_text('#include <cstring>\n' + path.read_text().replace('cudaMemset(', 'std::memset('))
    main = build / 'src/main.cu'
    text = main.read_text()
    text = '#include <cstring>\n' + text
    # Validate arguments before pow(), narrowing to uint8_t, or allocating memory.
    text = replace_once(text, '    // parameters for bulk evaluation of the Boys function', '''
    const int exponent = std::stoi(argv[4]);
    const int degree = std::stoi(argv[5]);
    const double xmax_checked = std::stod(argv[6]);
    if ((std::string(argv[1]) != "host" && std::string(argv[1]) != "device") ||
        (std::string(argv[2]) != "single" && std::string(argv[2]) != "incremental") ||
        (std::string(argv[3]) != "run" && std::string(argv[3]) != "test") ||
        exponent < 10 || exponent > 30 || degree < 0 || degree > 24 ||
        !std::isfinite(xmax_checked) || xmax_checked < 0 || xmax_checked > 40) {
        std::cerr << "Invalid parameters: exponent 10..30, n 0..24, x 0..40" << std::endl;
        return EXIT_FAILURE;
    }
    // parameters for bulk evaluation of the Boys function''')
    text = replace_once(text, '    std::random_device seed_gen;\n    std::mt19937 engine(seed_gen());', '''
    const char* seed_env = std::getenv("BOYS_SEED");
    const unsigned seed = seed_env ? std::stoul(seed_env) : 20241101U;
    std::mt19937 engine(seed);
    printf("seed: %u\\n", seed);''')
    text = replace_once(text, '    if (HorD == "host") {', '''
    uint64_t input_hash = 14695981039346656037ULL;
    for (int i = 0; i < num_inputs; ++i) {
        uint64_t bits;
        std::memcpy(&bits, &x[i], sizeof(bits));
        input_hash = (input_hash ^ n[i]) * 1099511628211ULL;
        input_hash = (input_hash ^ bits) * 1099511628211ULL;
    }
    printf("input_hash: %016llx\\n", static_cast<unsigned long long>(input_hash));
    printf("evaluations: %llu\\n", static_cast<unsigned long long>(num_evals));
    if (HorD == "host") {''')
    if backend == 'cpu':
        text = replace_once(text, '        deviceBulkEvaluation(n, x, boys, scenario, LUT, num_inputs, num_evals);',
                            '        throw std::runtime_error("CPU build: use host");')
        (build / 'include/cuda.h').write_text(CPU_HEADER)
    main.write_text(text)
    # The extension beyond the paper's 2^27 requires a wide evaluation count.
    # Also widen incremental offsets before multiplying (N*j exceeds INT_MAX).
    # These edits affect generated copies only, never the verified snapshot.
    for path in list((build / 'src').glob('*')) + list((build / 'include').glob('*')):
        if not path.is_file():
            continue
        text = path.read_text()
        text = text.replace('int num_evals', 'std::uint64_t num_evals')
        text = text.replace('num_inputs * j +', 'static_cast<std::size_t>(num_inputs) * j +')
        if path.name == 'main.cu':
            text = text.replace('num_inputs > 1U << 27', 'num_inputs > 1U << 30')
            text = text.replace('std::pow(2, std::stoi(argv[4]))', '(1U << exponent)')
        path.write_text('#include <cstdint>\n#include <cstddef>\n' + text)
    if backend == 'cuda':
        if sorted_inputs:
            path = build / 'src/d_bulk.cu'
            text = path.read_text()
            text = replace_once(text, '        /*\n        cudaEventRecord(begin);',
                                '        //*\n        cudaEventRecord(begin);')
            # Switch active kernel arguments, keeping the original key generation.
            text = text.replace('>>>(d_key, d_x, d_boys,', '>>>(d_key_sorted, d_x_sorted, d_boys,')
            # Return the corresponding input permutation for GMP numerical validation.
            text = replace_once(text, '    cudaMemcpy(h_boys, d_boys, boys_size, cudaMemcpyDeviceToHost);', '''
    cudaMemcpy(h_boys, d_boys, boys_size, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_x, d_x_sorted, x_size, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_n, d_key_sorted, key_size, cudaMemcpyDeviceToHost);
    for (int i = 0; i < num_inputs; ++i) h_n[i] &= 0x3f;''')
            path.write_text(text)
        if taylor_only:
            key = build / 'src/d_key.cu'
            text = key.read_text().replace('g_key[tid] = (method << 6) | n;', 'g_key[tid] = n;')
            key.write_text(text)
            for filename, expression in [('d_single.cu', 'sGriddedTaylorExpansion(n, x, g_table)'),
                                          ('d_incremental.cu', 'iGriddedTaylorExpansion(n, x, g_boys, g_table, num_inputs, iid)')]:
                path = build / 'src' / filename
                text = path.read_text()
                start = text.index('    //*', text.index('__global__'))
                end = text.index('    /**/', start) + len('    /**/')
                forced = ('    g_boys[iid] = ' if filename == 'd_single.cu' else '    ') + expression + ';'
                path.write_text(text[:start] + forced + text[end:])
        # Fail on allocation, launch and synchronization errors, rather than logging bogus times.
        (build / 'include/boys_cuda_check.h').write_text(GPU_HEADER)
        for path in (build / 'src').glob('*.cu'):
            lines = []
            for line in path.read_text().splitlines():
                stripped = line.strip()
                if stripped.startswith('cuda') and stripped.endswith(';'):
                    # Declarations such as cudaEvent_t are not API calls.
                    if '(' in stripped and stripped.split('(', 1)[0].isidentifier():
                        line = line[:len(line) - len(line.lstrip())] + 'CUDA_CHECK(' + stripped[:-1] + ');'
                lines.append(line)
                if '<<<' in stripped and stripped.endswith(';') and not stripped.startswith('//'):
                    lines.append('            CUDA_CHECK(cudaGetLastError());')
            text = '\n'.join(lines)
            text = re.sub(r'(cub::DeviceRadixSort::SortPairsDescending\([^;]+\));',
                          r'CUDA_CHECK(\1);', text)
            path.write_text('#include "boys_cuda_check.h"\n' + text + '\n')
    # Preserve timing semantics (10 samples, transfers excluded), improve printed resolution.
    for filename in ('h_bulk.cu', 'd_bulk.cu'):
        path = build / 'src' / filename
        path.write_text(path.read_text().replace('%.2f [ms]', '%.6f [ms]'))
    sources = ['main.cu', 'mp.cu', 'h_bulk.cu', 'h_single.cpp', 'h_incremental.cpp']
    flags = [f'-I{build / "include"}', '-std=c++17', f'-DLUT_XI_INTERVAL={d}',
             f'-DLUT_NUM_XI={nx}', f'-DLUT_K_MAX={k}']
    if taylor_only:
        # Nearest-grid lookup at x close to 32 needs the x_i=32 endpoint.
        # Add one LUT node only for the forced-Taylor sweep; main stays 64 KiB.
        flags = [flag for flag in flags if not flag.startswith('-DLUT_NUM_XI=')]
        flags += [f'-DLUT_NUM_XI={nx + 1}', f'-DLUT_XI_MAX={32.0 + d}']
    library = '-lgmp'
    if system_gmp_runtime:
        if backend != 'cpu' or platform.machine() != 'x86_64' or ctypes.sizeof(ctypes.c_long) != 8:
            raise RuntimeError('Runtime-only GMP fallback requires CPU Linux x86-64 LP64')
        libname = ctypes.util.find_library('gmp')
        lib = ctypes.CDLL(libname)
        version = ctypes.c_char_p.in_dll(lib, '__gmp_version').value.decode()
        bits = ctypes.c_int.in_dll(lib, '__gmp_bits_per_limb').value
        if version != '6.3.0' or bits != 64:
            raise RuntimeError(f'Unsupported GMP runtime: {version}, {bits} bits')
        header = (ROOT / 'vendor/gmp/gmp-h.in').read_text()
        values = {'HAVE_HOST_CPU_FAMILY_power': '0', 'HAVE_HOST_CPU_FAMILY_powerpc': '0',
                  'GMP_LIMB_BITS': '64', 'GMP_NAIL_BITS': '0', 'DEFN_LONG_LONG_LIMB': '',
                  'LIBGMP_DLL': '0', 'CC': 'gcc', 'CFLAGS': ''}
        for key, val in values.items():
            header = header.replace('@' + key + '@', val)
        (build / 'include/gmp.h').write_text(header)
        library = '-l:' + libname
    cxx = os.environ.get('CXX', 'g++')
    if backend == 'cpu':
        commands = [[cxx, *flags, '-O2', '-fopenmp', '-x', 'c++',
                     *[str(build / 'src' / s) for s in sources], library, '-o', str(build / 'bboys')]]
    else:
        sources += ['d_bulk.cu', 'd_key.cu', 'd_single.cu', 'd_incremental.cu']
        nvcc = ['nvcc', *flags, f'-arch=sm_{arch}', '-ccbin',
                os.environ.get('CUDAHOSTCXX', cxx), '-Xcompiler', '-fopenmp']
        commands = []
        objects = []
        for source in sources:
            obj = build / (Path(source).stem + '.o')
            objects.append(str(obj))
            compiler = [cxx, *flags, '-O2', '-fopenmp'] if source.endswith('.cpp') else nvcc
            commands.append([*compiler, '-c', str(build / 'src' / source), '-o', str(obj)])
        commands.append([*nvcc, *objects, library, '-o', str(build / 'bboys')])
    (build / 'build-command.json').write_text(json.dumps(commands, indent=2) + '\n')
    if not generate_only:
        for command in commands:
            subprocess.run(command, check=True)
    print(('Generated sources only (uncompiled): ' if generate_only else '') + str(build / 'bboys'))
    return build / 'bboys'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('backend', choices=['cpu', 'cuda'])
    p.add_argument('--sort', action='store_true')
    p.add_argument('--config', type=int, choices=range(8), default=1,
                   help='1 = paper optimum d=1/8,k=7; 3 = upstream default')
    p.add_argument('--arch', default='61', help='GPU compute capability without decimal; Quadro P2000 = 61')
    p.add_argument('--taylor-only', action='store_true', help='Figure 8: force gridded Taylor; x_max must be <= 7.5')
    p.add_argument('--system-gmp-runtime', action='store_true', help='Local fallback if only GMP 6.3.0 runtime is installed')
    p.add_argument('--generate-only', action='store_true', help='Generate CUDA sources without compiling; no execution validation')
    a = p.parse_args()
    if a.backend == 'cpu' and (a.sort or a.taylor_only):
        p.error('--sort and --taylor-only require cuda')
    prepare(a.backend, a.sort, a.config, a.arch, a.taylor_only, a.system_gmp_runtime, a.generate_only)
