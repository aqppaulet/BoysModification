"""Generate independent CUDA variants while retaining the upstream snapshot."""
from pathlib import Path
import re


VARIANTS = {
    'cub_static128': ('cub_full', 128, False),
    'cub_static256': ('cub_full', 256, False),
    'cub_reuse': ('cub_full', 0, True),
    'cub_static_reuse': ('cub_full', 128, True),
    'multisplit_static_reuse': ('multisplit', 128, True),
    'bms_static_reuse': ('multisplit_authors', 128, True),
}

STATIC_INDEX = """    const int tid = blockDim.x * threadIdx.y + threadIdx.x;
    const int iid = blockDim.x * blockDim.y * blockIdx.x + tid;
"""

# Only the small-x branch uses the downward recurrence. The input classifier
# remains unchanged. Anchor one approximation at degree n, then reuse it.
DOWNWARD = """    const double anchor = boysTaylorAnchor(n, x, g_table);
    const double exp_neg_x = exp(-x);
    const double twice_x = 2.0 * x;
    double boys = anchor;
    for (int j = n; j > 0; --j) {
        g_boys[static_cast<std::size_t>(num_inputs) * j + iid] = boys;
        boys = __fma_rn(twice_x, boys, exp_neg_x) * __drcp_rn(2 * j - 1);
    }
    g_boys[iid] = boys;
"""

ANCHOR = """static __device__ __forceinline__
double boysTaylorAnchor(Degree n, double x, const double* table)
{
    static_assert(LUT_K_MAX == 7, "This variant uses the paper's seven Taylor terms");
    const int ix = __double2uint_rd(x / LUT_XI_INTERVAL + 0.5);
    const double delta = LUT_XI_INTERVAL * ix - x;
    const double factorial_inv[] = {
        1.0, 1.0, 1.0/2.0, 1.0/6.0, 1.0/24.0, 1.0/120.0, 1.0/720.0, 1.0/5040.0
    };
    double result = table[LUT_NUM_XI * n + ix];
    double power = 1.0;
    #pragma unroll
    for (int k = 1; k <= LUT_K_MAX; ++k) {
        power *= delta;
        const double coefficient = power * factorial_inv[k];
        result = __fma_rn(table[LUT_NUM_XI * (n + k) + ix], coefficient, result);
    }
    return result;
}

"""


def patch_kernels(dest: Path, block_size: int, reuse: bool) -> None:
    src = dest / 'src'
    for name, fn in [('d_single.cu', 'sGriddedTaylorExpansion'),
                     ('d_incremental.cu', 'iGriddedTaylorExpansion')]:
        path = src / name
        text = path.read_text()
        if block_size:
            text, changes = re.subn(
                r'    __shared__ int s_pid;[\s\S]+?    const int iid = [^;]+;\n',
                STATIC_INDEX, text,
            )
            if changes != 1:
                raise RuntimeError(f'Unexpected block coordinator in {name}')
        if reuse:
            start = text.index('\n{', text.index(fn + '('))
            end = text.index('\n}', start)
            body = '    return boysTaylorAnchor(n, x, g_table);\n' if name == 'd_single.cu' else DOWNWARD
            text = text[:start] + '\n{\n' + body + text[end:]
            anchor = text.index('__device__\n', text.index('#include "constants.h"'))
            text = text[:anchor] + ANCHOR + text[anchor:]
        path.write_text(text)
    if block_size:
        path = src / 'd_bulk.cu'
        text = path.read_text()
        old = 'const int threadsPerBlock = 128;'
        if text.count(old) != 1:
            raise RuntimeError('Unexpected block size in d_bulk')
        text = text.replace(old, f'const int threadsPerBlock = {block_size};')
        path.write_text(text)
