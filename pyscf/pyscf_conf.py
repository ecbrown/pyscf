import os
import tempfile

# Default machine configuration for branch ecbrown (24-core i9-14900K, 94 GiB RAM, NVMe NOCOW scratch)
MAX_MEMORY = int(os.environ.get('PYSCF_MAX_MEMORY', 65536))  # 64 GB in MB
_NVME_SCRATCH = '/run/media/ecbrown/ssd2t2/ecbrown/scratch/pyscf'
TMPDIR = os.environ.get(
    'PYSCF_TMPDIR',
    _NVME_SCRATCH if os.path.isdir(_NVME_SCRATCH) else tempfile.gettempdir(),
)
del _NVME_SCRATCH
