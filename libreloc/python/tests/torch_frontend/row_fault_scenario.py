"""Fail submission or close on a rebound slot and check quarantine ownership."""
import ctypes
import gc
import os
import sys
import weakref

import pyreloc
import torch
from reloc_torch import RelocBackend
from test_row_scale import upload_pair

mode = int(sys.argv[1])
fault = ctypes.CDLL(os.environ['SYM_DISPATCH_FAULT_SHIM']).sym_dispatch_fault_mode
fault.argtypes = [ctypes.c_int]
backend = RelocBackend()
q = torch.ones(16, 64, dtype=torch.int8, pin_memory=True)
s = torch.ones(16, pin_memory=True)
run = backend(torch.fx.symbolic_trace(upload_pair), (q, s))
torch.cuda.synchronize()
assert torch.all(run(q, s) == 1)
torch.cuda.synchronize()
assert backend.stats()['row_scale_bindings'] == 1
submit = pyreloc.submit_dispatch_group
refs = []


def inject(group, **options):
    refs.extend(weakref.ref(t) for owners in options['owners'] for t in owners)
    if mode <= 2:
        options['caller_stream'] = None  # fail after payload submission
        fault(mode)
    try:
        return submit(group, **options)
    finally:
        fault(0)


pyreloc.submit_dispatch_group = inject
unknown = mode in (2, 6)
try:
    run(q, s)
    assert mode >= 5
    fault(mode)
    backend.close()
except (RuntimeError, pyreloc.TransferError) as error:
    assert ('completion_unknown' if unknown else 'backend_failure') in str(error), error
else:
    raise AssertionError('late failure was not propagated')
finally:
    fault(0)
assert len(refs) == 3 and not backend.diagnostics.snapshot()['fallbacks']
assert not backend._row_uploads._idle
assert backend._row_uploads._resources.stats()['typed']['quarantined'] == unknown
try:
    backend.close()
except (RuntimeError, pyreloc.TransferError):
    pass
del run, q, s, backend
gc.collect()
assert all((ref() is not None) == unknown for ref in refs)
torch.cuda.synchronize()
