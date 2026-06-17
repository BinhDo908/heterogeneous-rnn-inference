"""
Phase 2b - Batch-Size Sweep: Tim diem giao GPU<->CPU va vung HC co loi
Muc dich: Tra loi cau hoi "HC co vo nghia khong, hay do workload qua nho?"

Voi moi batch_size, script:
  1. PROFILING : do W (GPU vs CPU x k cores) bang ORT
  2. ALG.2     : chay Device Selection (per-core parallel) -> HC latency L
  3. MEASURE   : do thuc GPU-only va CPU-only

Ket qua ky vong: batch cang lon -> GPU thang cac op nang -> HC bat dau co loi.

Luu y: ONNX chi export batch la truc dong (seq=96, hidden co dinh trong weights),
       nen chi quet duoc theo batch_size ma khong can train lai.

Output:
  results/phase2_batch_sweep.png   - 3 bieu do (crossover, latency, HC composition)
  results/phase2_batch_sweep.json  - so lieu
"""

import os, sys, json, time
# Thiết lập môi trường NGAY ĐẦU — để chạy thẳng trong VSCode không cần set env var.
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')   # tránh lỗi OpenMP (Anaconda + PyTorch)
try:
    sys.stdout.reconfigure(encoding='utf-8')            # in được ký tự ─ trên Windows console
except Exception:
    pass
import numpy as np
import torch
# Cho ONNXRuntime tìm thấy CUDA DLLs (cublasLt64_12.dll, cudnn64_9.dll) bundled trong torch/lib
# — nếu thiếu, ORT âm thầm rớt về CPU và mọi số "GPU" đều SAI.
os.add_dll_directory(os.path.join(os.path.dirname(torch.__file__), 'lib'))
import onnx
import onnxruntime as ort
import matplotlib.pyplot as plt
from collections import defaultdict

os.makedirs('results', exist_ok=True)

# CONFIG
ONNX_PATH    = 'models/bilstm_merged.onnx'
SEQ_LEN      = 96                       # co dinh (ONNX chi co batch dong)
BATCH_SIZES  = [8, 16, 32, 64, 128, 256]
CORE_CONFIGS = [1, 2, 4, 8]
PROFILE_RUNS = 5
BENCH_RUNS   = 200
WARMUP       = 15
HEAVY_OPS    = ['LSTM', 'MatMul', 'Gemm']   # cac op nang de theo doi crossover
PCIe_BW_MBs  = 16.0 * 1024

print('=' * 64)
print('PHASE 2b - BATCH-SIZE SWEEP')
print('=' * 64)
print(f'GPU available : {"CUDAExecutionProvider" in ort.get_available_providers()}')
print(f'Batch sizes   : {BATCH_SIZES}')
print(f'CPU configs   : {CORE_CONFIGS} cores')

# PARSE DAG (1 lan)
model_onnx = onnx.load(ONNX_PATH)
graph = model_onnx.graph
nodes = list(graph.node)
n     = len(nodes)

output_to_node = {}
for i, nd in enumerate(nodes):
    for o in nd.output:
        output_to_node[o] = i
graph_inputs = {inp.name for inp in graph.input} | \
               {init.name for init in graph.initializer}

pred = defaultdict(set)
succ = defaultdict(set)
for i, nd in enumerate(nodes):
    for inp in nd.input:
        if inp in output_to_node and inp not in graph_inputs:
            j = output_to_node[inp]
            if j != i:
                pred[i].add(j)
                succ[j].add(i)

print(f'DAG parsed    : {n} nodes')

# TOPO SORT (1 lan, BFS+DFS)
def topo_sort(n, pred, succ):
    O, marked, Q, vis = [], [False] * n, [], set()
    for i in range(n):
        if not pred[i]:
            Q.append(i); vis.add(i)
    while Q:
        v = Q.pop(0)
        if not all(marked[m] for m in pred[v]):
            Q.append(v); continue
        marked[v] = True; O.append(v)
        for c in sorted(succ[v]):
            if c not in vis and all(marked[m] for m in pred[c]):
                Q.insert(0, c) if len(pred[c]) == 1 else Q.append(c)
                vis.add(c)
    return O

O = topo_sort(n, pred, succ)

# PROFILING / MEASURE
def profile(providers, threads, batch):
    """ORT built-in profiling -> {op_type: median_ms}."""
    so = ort.SessionOptions()
    so.enable_profiling     = True
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(ONNX_PATH, sess_options=so, providers=providers)
    name = sess.get_inputs()[0].name
    feed = {name: np.random.randint(0, 20000, (batch, SEQ_LEN)).astype(np.int64)}
    sess.run(None, feed)                      # warmup
    for _ in range(PROFILE_RUNS):
        sess.run(None, feed)
    pf = sess.end_profiling()
    with open(pf) as f:
        events = json.load(f)
    try: os.remove(pf)
    except Exception: pass
    ot = defaultdict(list)
    for ev in events:
        if ev.get('cat') == 'Node' and ev.get('ph') == 'X' and 'dur' in ev:
            op = ev.get('args', {}).get('op_name', '')
            if op:
                ot[op].append(ev['dur'] / 1000.0)   # us -> ms
    return {op: float(np.median(v)) for op, v in ot.items()}

def measure(providers, threads, batch):
    """Do latency end-to-end (median ms)."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    try:
        sess = ort.InferenceSession(ONNX_PATH, sess_options=so, providers=providers)
        name = sess.get_inputs()[0].name
        feed = {name: np.random.randint(0, 20000, (batch, SEQ_LEN)).astype(np.int64)}
        for _ in range(WARMUP):
            sess.run(None, feed)
        ts = []
        for _ in range(BENCH_RUNS):
            t0 = time.perf_counter(); sess.run(None, feed)
            ts.append((time.perf_counter() - t0) * 1000)
        return float(np.median(ts))
    except Exception as e:
        print(f'    [measure WARN] {e}')
        return float('nan')

# W MATRIX + DEVICE SELECT
def build_W(gp, cps):
    dg   = float(np.mean(list(gp.values()))) if gp else 1.0
    kmax = max(CORE_CONFIGS)
    W    = np.full((n, kmax + 1), dg)
    known = sorted(CORE_CONFIGS)
    for i, nd in enumerate(nodes):
        op       = nd.op_type
        W[i][0]  = gp.get(op, dg)
        for k in CORE_CONFIGS:
            W[i][k] = cps[k].get(op, dg * 1.5)
        for k in range(1, kmax + 1):
            if k not in CORE_CONFIGS:
                lo = max((x for x in known if x <= k), default=known[0])
                hi = min((x for x in known if x >= k), default=known[-1])
                W[i][k] = W[i][lo] if lo == hi else (
                    W[i][lo] * (hi - k) / (hi - lo) +
                    W[i][hi] * (k - lo) / (hi - lo))
    return W

def mem_gpu(idx):
    tiny = {'Shape', 'Gather', 'Unsqueeze', 'Squeeze', 'Constant', 'Reshape', 'Slice'}
    return 0.05 if nodes[idx].op_type in tiny else 0.75

def comm_ms(sz=0.75):
    return sz / PCIe_BW_MBs * 1000.0

def device_select(O, W, alpha, k_prime):
    """
    Algorithm 2 (per-core parallel).
    device 0 = GPU ; device 1..k' = tung loi CPU rieng -> song song.
    Returns: L (critical path), gpu_ops (so op tren GPU).
    """
    S, AFT = {}, {}
    avail   = [0.0] * (k_prime + 1)
    devices = list(range(k_prime + 1))
    wcpu    = min(k_prime, W.shape[1] - 1)
    for vi in O:
        bj, bc, beft = 0, float('inf'), 0.0
        for j in devices:
            gpu = (j == 0)
            est = avail[j]
            for vm in pred[vi]:
                vmg  = (S.get(vm, 0) == 0)
                c    = 0.0 if vmg == gpu else comm_ms()
                est  = max(est, AFT.get(vm, 0.0) + c)
            w    = W[vi][0] if gpu else W[vi][wcpu]
            eft  = est + w
            cost = eft + alpha * (mem_gpu(vi) if gpu else 0.0)
            if cost < bc:
                bj, bc, beft = j, cost, eft
        S[vi] = bj; AFT[vi] = beft; avail[bj] = beft
    L       = max(AFT.get(i, 0.0) for i in range(n) if not succ[i])
    gpu_ops = sum(1 for s in S.values() if s == 0)
    return L, gpu_ops

# SWEEP
results = []
for B in BATCH_SIZES:
    print(f'\n--- Batch {B} ---')
    gp  = profile(['CUDAExecutionProvider', 'CPUExecutionProvider'], 4, B)
    cps = {k: profile(['CPUExecutionProvider'], k, B) for k in CORE_CONFIGS}
    W   = build_W(gp, cps)

    # k* sweep (alpha=0, Latency-Optimal)
    best_L, best_k, best_gpu = float('inf'), 0, n
    for kp in range(0, max(CORE_CONFIGS) + 1):
        L, g = device_select(O, W, 0.0, kp)
        if L < best_L:
            best_L, best_k, best_gpu = L, kp, g

    gpu_meas = measure(['CUDAExecutionProvider', 'CPUExecutionProvider'], 4, B)
    cpu_meas = measure(['CPUExecutionProvider'], best_k if best_k > 0 else 8, B)

    heavy = {}
    for op in HEAVY_OPS:
        g = gp.get(op, float('nan'))
        c = min((cps[k].get(op, float('nan')) for k in CORE_CONFIGS),
                default=float('nan'))
        heavy[op] = (g, c)

    results.append(dict(batch=B, hc_L=best_L, k_star=best_k, gpu_ops=best_gpu,
                        gpu_meas=gpu_meas, cpu_meas=cpu_meas, heavy=heavy))

    print(f'  HC: L={best_L:.3f}ms  k*={best_k}  GPU_ops={best_gpu}/{n}')
    print(f'  Measured: GPU={gpu_meas:.3f}ms  CPU={cpu_meas:.3f}ms')
    for op, (g, c) in heavy.items():
        if not (np.isnan(g) or np.isnan(c)):
            w = 'GPU' if g < c else 'CPU'
            print(f'    {op:<8} GPU={g:7.3f}  CPU={c:7.3f}  -> {w}')

# SAVE + PLOT
def clean(x):
    return None if (isinstance(x, float) and np.isnan(x)) else x

json_out = []
for r in results:
    json_out.append(dict(
        batch=r['batch'], hc_L=clean(r['hc_L']), k_star=r['k_star'],
        gpu_ops=r['gpu_ops'], gpu_meas=clean(r['gpu_meas']),
        cpu_meas=clean(r['cpu_meas']),
        heavy={op: [clean(g), clean(c)] for op, (g, c) in r['heavy'].items()}))
with open('results/phase2_batch_sweep.json', 'w') as f:
    json.dump({'n_nodes': n, 'seq_len': SEQ_LEN, 'results': json_out}, f, indent=2)
print('\n[SAVED] results/phase2_batch_sweep.json')

batches = [r['batch'] for r in results]
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle('Batch-Size Sweep - Khi nao GPU thang & HC bat dau co loi',
             fontsize=14, fontweight='bold')

# Panel 1: LSTM crossover
ax = axes[0]
lstm_gpu = [r['heavy']['LSTM'][0] for r in results]
lstm_cpu = [r['heavy']['LSTM'][1] for r in results]
ax.plot(batches, lstm_gpu, 'o-', color='#D85A30', lw=2.5, ms=8, label='LSTM tren GPU')
ax.plot(batches, lstm_cpu, 's-', color='#185FA5', lw=2.5, ms=8, label='LSTM tren CPU (best)')
ax.set_xscale('log', base=2); ax.set_xticks(batches)
ax.set_xticklabels(batches); ax.set_xlabel('Batch size', fontsize=11)
ax.set_ylabel('Time per LSTM op (ms)', fontsize=11)
ax.set_title('CROSSOVER: LSTM GPU vs CPU', fontweight='bold')
ax.legend(fontsize=10); ax.grid(alpha=0.3)
# danh dau vung GPU thang
for i in range(len(batches)):
    if not np.isnan(lstm_gpu[i]) and not np.isnan(lstm_cpu[i]):
        if lstm_gpu[i] < lstm_cpu[i]:
            ax.axvspan(batches[i]*0.85, batches[i]*1.15, alpha=0.12, color='green')

# Panel 2: end-to-end latency
ax = axes[1]
ax.plot(batches, [r['gpu_meas'] for r in results], 'o-', color='#D85A30',
        lw=2.5, ms=8, label='GPU-only (measured)')
ax.plot(batches, [r['cpu_meas'] for r in results], 's-', color='#185FA5',
        lw=2.5, ms=8, label='CPU-only (measured)')
ax.plot(batches, [r['hc_L'] for r in results], '^--', color='#1D9E75',
        lw=2.5, ms=9, label='HC (theoretical L)')
ax.set_xscale('log', base=2); ax.set_xticks(batches)
ax.set_xticklabels(batches); ax.set_xlabel('Batch size', fontsize=11)
ax.set_ylabel('Latency (ms)', fontsize=11)
ax.set_title('END-TO-END LATENCY', fontweight='bold')
ax.legend(fontsize=10); ax.grid(alpha=0.3)

# Panel 3: HC composition (GPU usage grows with batch)
ax = axes[2]
gpu_frac = [r['gpu_ops'] / n * 100 for r in results]
ax.plot(batches, gpu_frac, 'D-', color='#7F77DD', lw=2.5, ms=9)
ax.set_xscale('log', base=2); ax.set_xticks(batches)
ax.set_xticklabels(batches); ax.set_xlabel('Batch size', fontsize=11)
ax.set_ylabel('% operators scheduled on GPU by HC', fontsize=11)
ax.set_title('HC COMPOSITION: GPU usage tang theo batch', fontweight='bold')
ax.grid(alpha=0.3); ax.set_ylim(-5, 105)
for b, fr, r in zip(batches, gpu_frac, results):
    ax.annotate(f'k*={r["k_star"]}', (b, fr), fontsize=8, ha='center',
                xytext=(0, 8), textcoords='offset points')

plt.tight_layout()
plt.savefig('results/phase2_batch_sweep.png', dpi=150, bbox_inches='tight')
plt.close()
print('[SAVED] results/phase2_batch_sweep.png')

# FINAL TABLE
print(f'\n{"="*64}')
print('  SWEEP SUMMARY')
print(f'{"="*64}')
print(f'  {"Batch":>5} | {"GPU meas":>9} | {"CPU meas":>9} | {"HC L":>8} | '
      f'{"GPU ops":>8} | {"LSTM winner":>11}')
print(f'  {"-"*5}-+-{"-"*9}-+-{"-"*9}-+-{"-"*8}-+-{"-"*8}-+-{"-"*11}')
for r in results:
    g, c = r['heavy']['LSTM']
    win  = '?' if (np.isnan(g) or np.isnan(c)) else ('GPU' if g < c else 'CPU')
    print(f'  {r["batch"]:>5} | {r["gpu_meas"]:>7.3f}ms | {r["cpu_meas"]:>7.3f}ms | '
          f'{r["hc_L"]:>6.3f}ms | {r["gpu_ops"]:>4}/{n} | {win:>11}')
print(f'{"="*64}')
print('\n  Doc bieu do:')
print('   - Panel 1: noi 2 duong cat nhau = diem GPU bat dau thang LSTM')
print('   - Panel 2: HC (xanh la) thap hon ca GPU va CPU = vung HC co loi')
print('   - Panel 3: % op tren GPU tang dan = HC chuyen viec nang cho GPU')
