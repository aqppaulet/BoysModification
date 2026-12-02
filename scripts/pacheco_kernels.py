"""Generate independent CUDA variants while retaining the upstream snapshot."""
from pathlib import Path
import re


VARIANTS = {
    'cub_static128': ('cub_full', 128, False),
    'cub_static256': ('cub_full', 256, False),
}

STATIC_INDEX = """    const int tid = blockDim.x * threadIdx.y + threadIdx.x;
    const int iid = blockDim.x * blockDim.y * blockIdx.x + tid;
"""



def patch_kernels(dest: Path, block_size: int, reuse: bool) -> None:
    src = dest / 'src'
    for name in ('d_single.cu', 'd_incremental.cu'):
        path = src / name
        text = path.read_text()
        if block_size:
            text, changes = re.subn(
                r'    __shared__ int s_pid;[\s\S]+?    const int iid = [^;]+;\n',
                STATIC_INDEX, text,
            )
            if changes != 1:
                raise RuntimeError(f'Unexpected block coordinator in {name}')
        path.write_text(text)
    if block_size:
        path = src / 'd_bulk.cu'
        text = path.read_text()
        old = 'const int threadsPerBlock = 128;'
        if text.count(old) != 1:
            raise RuntimeError('Unexpected block size in d_bulk')
        text = text.replace(old, f'const int threadsPerBlock = {block_size};')
        path.write_text(text)
