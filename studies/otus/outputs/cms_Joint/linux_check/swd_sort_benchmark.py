"""Microbenchmark: does the sort LAYOUT explain the SWD cost?

Current: truth.matmul(theta.t()) -> (N, L), then torch.sort(dim=0): 256 strided
         segmented sorts down a row-major (N, L) tensor.
Proposed: theta.matmul(truth.t()) -> (L, N), then torch.sort(dim=1): the same 256
         sorts, each now along the CONTIGUOUS dimension, and no transpose needed.

Same arithmetic, same result; only the memory access pattern changes.
"""
import time
import torch

def build(n, d, device, dtype):
    t = torch.randn(n, d, device=device, dtype=dtype)
    p = torch.randn(n, d, device=device, dtype=dtype)
    return t, p

def current(t, p, L):
    theta = torch.randn(L, t.shape[1], device=t.device, dtype=t.dtype)
    theta = theta / theta.norm(dim=1, keepdim=True).clamp_min(1e-12)
    a = t.matmul(theta.t())
    b = p.matmul(theta.t())
    return torch.sort(a, dim=0)[0], torch.sort(b, dim=0)[0]

def proposed(t, p, L):
    theta = torch.randn(L, t.shape[1], device=t.device, dtype=t.dtype)
    theta = theta / theta.norm(dim=1, keepdim=True).clamp_min(1e-12)
    a = theta.matmul(t.t())
    b = theta.matmul(p.t())
    return torch.sort(a, dim=1)[0], torch.sort(b, dim=1)[0]

def timeit(fn, t, p, L, iters=20):
    fn(t, p, L)  # warmup
    if t.is_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn(t, p, L)
    if t.is_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1000.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device {device}  {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
print(f"{'N':>7} {'L':>5} {'current ms':>11} {'proposed ms':>12} {'speedup':>8} {'values equal':>13}")
for n in (4651, 16858, 24463, 46000):
    for L in (256,):
        t, p = build(n, 8, device, torch.float32)
        a0, b0 = current(t, p, L)
        a1, b1 = proposed(t, p, L)
        same = torch.allclose(torch.sort(a0, dim=0)[0], torch.sort(a1, dim=1)[0].t(), atol=1e-3)
        c = timeit(current, t, p, L)
        q = timeit(proposed, t, p, L)
        print(f"{n:>7} {L:>5} {c:>11.3f} {q:>12.3f} {c/q:>7.2f}x {str(bool(same)):>13}")

# dtype variant on the largest representative size
n, L = 24463, 256
for dtype in (torch.float32, torch.bfloat16):
    t, p = build(n, 8, device, dtype)
    c = timeit(current, t, p, L)
    q = timeit(proposed, t, p, L)
    print(f"dtype {str(dtype):>16}  current {c:7.3f} ms  proposed {q:7.3f} ms  {c/q:.2f}x")
