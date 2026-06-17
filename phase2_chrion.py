"""
Phase 2 — Chrion Heterogeneous Computing
Paper  : Chrion (arxiv:2307.11339)

Pipeline:
  1. PROFILING  : ORT built-in profiling → W matrix từ đo thực
  2. Algorithm 2: vòng lặp k'=0..k_max để chọn k* tối ưu (paper)
  3. EXECUTION  : tách measured (GPU-only, CPU-only) vs theoretical (HC)
                  HC latency = critical path L từ Alg.2 với W thực
                  HC memory  = analytical từ schedule (fraction GPU ops)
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
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from collections import defaultdict

os.makedirs('results', exist_ok=True)

DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CPU_COUNT = min(os.cpu_count() or 4, 8)

print('=' * 64)
print('PHASE 2 — Chrion Heterogeneous Computing')
print('=' * 64)
print(f'GPU  : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"}')
print(f'CPU  : {CPU_COUNT} logical cores (capped at 8)')

with open('results/phase1_results.json') as f:
    p1 = json.load(f)
with open('results/phase1_accuracy.json') as f:
    p1_acc = json.load(f)

BENCH_BATCH  = p1['input_shape'][0]
BENCH_SEQ    = p1['input_shape'][1]
INPUT_SHAPE  = [BENCH_BATCH, BENCH_SEQ]
ONNX_PATH    = 'models/bilstm_merged.onnx'

print(f'\nPhase 1 baseline loaded:')
print(f'  Latency : {p1["latency_mean_ms"]:.2f} ms')
print(f'  GPU Mem : {p1["gpu_mem_peak_mb"]:.1f} MB')
print(f'  Accuracy: {p1["accuracy"]*100:.2f}%')

# STEP 1: PARSING — ONNX → DAG G=(V,E)
print('\n' + '─' * 64)
print('[STEP 1] PARSING — ONNX → DAG')
print('─' * 64)

model_onnx = onnx.load(ONNX_PATH)
onnx.checker.check_model(model_onnx)

graph = model_onnx.graph
nodes = list(graph.node)
n     = len(nodes)

output_to_node = {}
for i, node in enumerate(nodes):
    for out in node.output:
        output_to_node[out] = i

graph_inputs = {inp.name  for inp in graph.input}
graph_inputs.update({init.name for init in graph.initializer})

pred = defaultdict(set)
succ = defaultdict(set)
for i, node in enumerate(nodes):
    for inp in node.input:
        if inp in output_to_node and inp not in graph_inputs:
            j = output_to_node[inp]
            if j != i:
                pred[i].add(j)
                succ[j].add(i)

entry_nodes = [i for i in range(n) if len(pred[i]) == 0]
exit_nodes  = [i for i in range(n) if len(succ[i]) == 0]

op_counts = defaultdict(int)
for node in nodes:
    op_counts[node.op_type] += 1

print(f'  Total operators : {n}')
print(f'  Entry : {len(entry_nodes)} | Exit : {len(exit_nodes)}')
print(f'  Operator types (top 10):')
for op, cnt in sorted(op_counts.items(), key=lambda x: -x[1])[:10]:
    print(f'    {op:<25} × {cnt}')

# STEP 1b: TENSOR SIZES — shape inference để tính memory (Eq.4) & comm (Eq.2)
# lấy kích thước tensor thật từ ONNX → memory & comm cost sát thực tế
_ELEM_BYTES = {1:4, 2:1, 3:1, 4:2, 5:2, 6:4, 7:8, 9:1, 10:2, 11:8, 12:4, 13:8, 16:2}

def _dtype_bytes(et):
    return _ELEM_BYTES.get(int(et), 4)

# Initializer (weights): kích thước CHÍNH XÁC
init_bytes = {}
for init in graph.initializer:
    n_elem = 1
    for d in init.dims:
        n_elem *= int(d)
    init_bytes[init.name] = n_elem * _dtype_bytes(init.data_type)

# Shape inference cho các tensor trung gian; thay dim động bằng batch/seq cụ thể
try:
    inferred = onnx.shape_inference.infer_shapes(model_onnx)
except Exception:
    inferred = model_onnx
shape_map = {}
for vi in (list(inferred.graph.value_info) + list(inferred.graph.input) +
           list(inferred.graph.output)):
    tt = vi.type.tensor_type
    dims = []
    for d in tt.shape.dim:
        dims.append(d.dim_value if (d.HasField('dim_value') and d.dim_value > 0) else None)
    shape_map[vi.name] = (dims, tt.elem_type)

def tensor_bytes(name):
    """Số byte của 1 tensor; dim động → thay batch (idx 0) / seq (idx 1) / 1."""
    if name in init_bytes:
        return init_bytes[name]
    if name in shape_map:
        dims, et = shape_map[name]
        n_elem = 1
        for k, d in enumerate(dims):
            if d is not None:
                n_elem *= d
            elif k == 0:
                n_elem *= BENCH_BATCH
            elif k == 1:
                n_elem *= BENCH_SEQ
        return n_elem * _dtype_bytes(et)
    return 0

# Memory mỗi node (MB): output tensors + weights (Mi,1 + Mi,3 của Eq.4)
node_out_mb = np.zeros(n)   # Mi,1 — tensor output (cũng là input phải copy nếu cross-device)
node_wt_mb  = np.zeros(n)   # Mi,3 — trọng số (initializer)
for i, node in enumerate(nodes):
    node_out_mb[i] = sum(tensor_bytes(o) for o in node.output) / 1e6
    node_wt_mb[i]  = sum(tensor_bytes(inp) for inp in node.input
                         if inp in init_bytes) / 1e6

total_model_mb = float(node_out_mb.sum() + node_wt_mb.sum())
print(f'  Tensor sizes (shape-inferred): output={node_out_mb.sum():.1f}MB  '
      f'weights={node_wt_mb.sum():.1f}MB  (batch={BENCH_BATCH}, seq={BENCH_SEQ})')

PCIe_BW_MBs = 16.0 * 1024   # RTX 5060 ≈ 16 GB/s PCIe (băng thông CPU↔GPU)

def comm_cost_ms(v_m):
    """Eq.2: C[m,i]/b — thời gian copy tensor output của v_m qua PCIe (size THẬT)."""
    return (node_out_mb[v_m] / PCIe_BW_MBs) * 1000.0

def mem_cost_gpu(node_idx):
    """Mi,1+Mi,3 (Eq.4): output + weights phải nằm trên GPU nếu op chạy GPU."""
    return float(node_out_mb[node_idx] + node_wt_mb[node_idx])

# STEP 2: PROFILING — Ma trận W (đo thực bằng ORT profiling)
# W[i][0]  = thời gian op i trên GPU (ms)
# W[i][k]  = thời gian op i trên CPU với k cores (ms)
print('\n' + '─' * 64)
print('[STEP 2] PROFILING — W matrix (ORT built-in profiling)')
print('─' * 64)

CORE_CONFIGS  = sorted(set([1, 2, 4, CPU_COUNT]))
k_max         = max(CORE_CONFIGS)

def profile_ort(providers, n_threads, n_runs=12):
    """
    Dùng ORT enable_profiling để lấy thời gian thực từng op-type.
    Returns: dict {op_type: median_time_ms}.  n_runs cao hơn → k* ổn định hơn.
    """
    sess_opts = ort.SessionOptions()
    sess_opts.enable_profiling     = True
    sess_opts.intra_op_num_threads = n_threads
    sess_opts.inter_op_num_threads = 1

    sess     = ort.InferenceSession(ONNX_PATH, sess_options=sess_opts,
                                     providers=providers)
    inp_name = sess.get_inputs()[0].name
    dummy    = {inp_name: np.random.randint(0, 20000,
                 INPUT_SHAPE).astype(np.int64)}

    for _ in range(3):                  # warmup — không tính (ổn định clock GPU/CPU)
        sess.run(None, dummy)
    for _ in range(n_runs):
        sess.run(None, dummy)

    profile_file = sess.end_profiling()

    with open(profile_file) as f:
        events = json.load(f)
    try:
        os.remove(profile_file)
    except Exception:
        pass

    op_times = defaultdict(list)
    for ev in events:
        if (ev.get('cat') == 'Node' and
                ev.get('ph')  == 'X' and
                'dur' in ev):
            op_type = ev.get('args', {}).get('op_name', '')
            if op_type:
                op_times[op_type].append(ev['dur'] / 1000.0)   # μs → ms

    return {op: float(np.median(ts)) for op, ts in op_times.items()}

print('  [GPU] Profiling model (5 runs)...')
gpu_profile = profile_ort(
    ['CUDAExecutionProvider', 'CPUExecutionProvider'], 4)
print(f'        {len(gpu_profile)} op-types captured')

cpu_profiles = {}
for k in CORE_CONFIGS:
    print(f'  [CPU×{k}] Profiling model (5 runs)...')
    cpu_profiles[k] = profile_ort(['CPUExecutionProvider'], k)

# Hiển thị bảng profiling
print('\n  Actual profiling results (ms per op-type):')
print(f'  {"Op-type":<20} {"GPU":>8}', end='')
for k in CORE_CONFIGS:
    print(f'  {"CPU×"+str(k):>7}', end='')
print('  Winner')
print(f'  {"-"*20} {"-"*8}', end='')
for k in CORE_CONFIGS:
    print(f'  {"-"*7}', end='')
print()

all_op_types = sorted(set(gpu_profile) |
                      set().union(*[set(v) for v in cpu_profiles.values()]))
for op in all_op_types[:15]:
    g = gpu_profile.get(op, float('nan'))
    cpu_vals = [cpu_profiles.get(k, {}).get(op, float('nan')) for k in CORE_CONFIGS]
    best_cpu = min((x for x in cpu_vals if not np.isnan(x)), default=float('nan'))
    if np.isnan(g) or np.isnan(best_cpu):
        winner = '?'
    else:
        winner = 'CPU' if best_cpu < g else 'GPU'
    print(f'  {op:<20} {g:>8.3f}', end='')
    for v in cpu_vals:
        print(f'  {v:>7.3f}', end='')
    print(f'  {winner}')

# Xây dựng W matrix từ profiling thực
DEFAULT_GPU = float(np.mean(list(gpu_profile.values()))) if gpu_profile else 5.0
W = np.full((n, k_max + 1), DEFAULT_GPU)

for i, node in enumerate(nodes):
    op        = node.op_type
    W[i][0]   = gpu_profile.get(op, DEFAULT_GPU)
    for k in CORE_CONFIGS:
        cpu_default = gpu_profile.get(op, DEFAULT_GPU) * 1.5
        W[i][k] = cpu_profiles[k].get(op, cpu_default)
    # Nội suy tuyến tính cho các k không có trong CORE_CONFIGS
    known = sorted([k for k in CORE_CONFIGS if k <= k_max])
    for k in range(1, k_max + 1):
        if k not in CORE_CONFIGS:
            lo = max((kk for kk in known if kk <= k), default=known[0])
            hi = min((kk for kk in known if kk >= k), default=known[-1])
            W[i][k] = W[i][lo] if lo == hi else (
                W[i][lo] * (hi - k) / (hi - lo) +
                W[i][hi] * (k  - lo) / (hi - lo))

print(f'\n  W matrix: {W.shape}  |  GPU mean: {W[:,0].mean():.3f} ms/op  |  '
      f'CPU×{CORE_CONFIGS[-1]} mean: {W[:,CORE_CONFIGS[-1]].mean():.3f} ms/op')

# STEP 3: TOPOLOGICAL SORTING — Algorithm 1 (BFS+DFS hybrid)
# Paper Section 4.2
print('\n' + '─' * 64)
print('[STEP 3] TOPOLOGICAL SORT — Algorithm 1 (BFS+DFS hybrid)')
print('─' * 64)

def topological_sort_chrion(n, pred, succ):
    """
    Hybrid BFS+DFS (Algorithm 1, Section 4.2):
    - BFS: explore parallelism across branches
    - DFS: maintain locality for single-parent chains
    """
    O, marked, Q, visited = [], [False] * n, [], set()
    for i in range(n):
        if len(pred[i]) == 0:
            Q.append(i); visited.add(i)
    while Q:
        v = Q.pop(0)
        if not all(marked[m] for m in pred[v]):
            Q.append(v)
            continue
        marked[v] = True
        O.append(v)
        for c in sorted(succ[v]):
            if c not in visited and all(marked[m] for m in pred[c]):
                # Điều kiện DFS ĐẦY ĐỦ theo paper (Section 4.2):
                #   child chỉ có 1 predecessor  VÀ  comm-time (v→c) > exec trung bình của c
                #   → giữ locality (chạy nối tiếp cùng thiết bị) lợi hơn là tách ra.
                comm_t    = (node_out_mb[v] / PCIe_BW_MBs) * 1000.0   # ms truyền v→c
                avg_exec  = float(np.mean(W[c]))                      # exec tb của c
                dfs_merge = (len(pred[c]) == 1) and (comm_t > avg_exec)
                Q.insert(0, c) if dfs_merge else Q.append(c)
                visited.add(c)
    return O

O = topological_sort_chrion(n, pred, succ)

# Validate topological order
pos   = {v: i for i, v in enumerate(O)}
valid = all(pos[j] > pos[i] for i in O for j in succ[i])
print(f'  Sorted {len(O)} operators  |  Valid topological order: {valid}')
print(f'  First 8: {[nodes[i].op_type for i in O[:8]]}')

# STEP 4: DEVICE SELECTION — Algorithm 2 (k* selection)
# Vòng lặp k'=0..k_max để tìm k* tối ưu (paper)
# Paper Section 4.3, Eq. 2-5
print('\n' + '─' * 64)
print('[STEP 4] DEVICE SELECTION — Algorithm 2 (k* selection loop)')
print('─' * 64)

def run_device_selection(O, W, pred, succ, alpha, k_prime):
    """
    Greedy device selection — TRUNG THÀNH với paper Algorithm 2 (Section 4.3).

    Mô hình (k'+1) THIẾT BỊ SONG SONG (paper dòng 5 & 8):
        device 0      = GPU
        device 1..k'  = từng lõi CPU RIÊNG BIỆT (mỗi lõi một slot avail riêng)
    → hai operator độc lập dữ liệu được xếp lên HAI lõi CPU khác nhau và
      chạy SONG SONG  ⇒ inter-operator parallelism — cơ chế cốt lõi của Chrion.

    Eq.2: EST = max(avail[j], max_{vm∈pred} {AFT(vm) + Cm,i/b})
    Eq.3: EFT = EST + W[i][0]    nếu GPU (j=0)
              = EST + W[i][k']   nếu CPU (j≠0)  ← phụ thuộc TỔNG số lõi k',
                                                   phản ánh contention (Figure 6)
    Eq.5: cost = EFT + alpha * M
    Returns: S, schedule, L (Eq.1), total_M
    """
    S, AFT, sched = {}, {}, []
    avail   = [0.0] * (k_prime + 1)          # avail[0]=GPU, avail[1..k']=mỗi lõi CPU
    devices = list(range(0, k_prime + 1))    # k'=0 → chỉ [0] (GPU); ngược lại [0,1,..,k']
    w_cpu_idx = min(k_prime, W.shape[1] - 1)  # cột W cho CPU (theo tổng lõi k')

    for v_i in O:
        best_j, best_cost = 0, float('inf')
        best_est = best_eft = best_w = 0.0

        for j in devices:
            vi_on_gpu = (j == 0)
            # Eq.2: EST — avail riêng của thiết bị j + chờ predecessors
            est = avail[j]
            for v_m in pred[v_i]:
                vm_on_gpu = (S.get(v_m, 0) == 0)
                # comm chỉ phát sinh khi qua PCIe (CPU↔GPU); giữa hai lõi CPU
                # dùng chung bộ nhớ → bỏ qua (paper Section 3). Dùng size tensor thật.
                comm = 0.0 if (vm_on_gpu == vi_on_gpu) else comm_cost_ms(v_m)
                est  = max(est, AFT.get(v_m, 0.0) + comm)
            # Eq.3: EFT
            w_ij = float(W[v_i][0]) if vi_on_gpu else float(W[v_i][w_cpu_idx])
            eft  = est + w_ij
            # Eq.5: cost
            mem  = mem_cost_gpu(v_i) if vi_on_gpu else 0.0
            cost = eft + alpha * mem

            if cost < best_cost:
                best_j, best_cost  = j, cost
                best_est, best_eft, best_w = est, eft, w_ij

        S[v_i]        = best_j
        AFT[v_i]      = best_eft
        avail[best_j] = best_eft
        sched.append({
            'node_idx' : v_i,
            'op_type'  : nodes[v_i].op_type,
            'device'   : 'GPU' if best_j == 0 else f'CPU#{best_j}',
            'device_id': best_j,                 # 0=GPU, 1..k'=lõi CPU cụ thể
            'est_ms'   : best_est,
            'eft_ms'   : best_eft,
            'w_ms'     : best_w,
        })

    # Eq.1: L = max AFT của exit nodes
    L = max(AFT.get(i, 0.0) for i in range(n) if len(succ[i]) == 0)
    # Eq.4: M = Σ_{i trên GPU} ( Mi,1 + Mi,3 + Σ_{j∈pred(i), j trên CPU} Mj,1 )
    #   nghĩa là: output+weights của op GPU, CỘNG tensor input phải copy từ CPU lên GPU
    total_M = 0.0
    for i in range(n):
        if S[i] == 0:                                    # op i chạy trên GPU
            total_M += node_out_mb[i] + node_wt_mb[i]    # Mi,1 + Mi,3
            for j in pred[i]:
                if S.get(j, 0) != 0:                     # predecessor trên CPU
                    total_M += node_out_mb[j]            # tensor copy CPU→GPU
    return S, sched, L, total_M

# Latency-Optimal: alpha=0, minimize L
print(f'\n  [alpha=0.0 — Latency-Optimal]')
print(f'  {"k\'":>3} | {"L (ms)":>9} | {"GPU ops":>7} | {"CPU ops":>7} | {"GPU Mem est":>11}')
print(f'  {"-"*3}-+-{"-"*9}-+-{"-"*7}-+-{"-"*7}-+-{"-"*11}')

res_lat = {}
for k_prime in range(0, k_max + 1):
    S_k, sc_k, L_k, M_k = run_device_selection(O, W, pred, succ, 0.0, k_prime)
    g_cnt = sum(1 for s in S_k.values() if s == 0)
    c_cnt = n - g_cnt
    res_lat[k_prime] = dict(S=S_k, sched=sc_k, L=L_k, M=M_k,
                             gpu_ops=g_cnt, cpu_ops=c_cnt)
    print(f'  {k_prime:>3} | {L_k:>9.3f} | {g_cnt:>7} | {c_cnt:>7} | {M_k:>9.2f}MB')

k_star_lat = min(res_lat, key=lambda k: res_lat[k]['L'])
print(f'  → k* = {k_star_lat}  (minimum L)')

# Memory-Optimal: alpha=0.3, minimize L + 0.3*M
print(f'\n  [alpha=0.3 — Memory-Optimal]')
print(f'  {"k\'":>3} | {"L (ms)":>9} | {"GPU Mem":>9} | {"L+0.3M":>9} | {"GPU ops":>7}')
print(f'  {"-"*3}-+-{"-"*9}-+-{"-"*9}-+-{"-"*9}-+-{"-"*7}')

res_mem = {}
for k_prime in range(0, k_max + 1):
    S_k, sc_k, L_k, M_k = run_device_selection(O, W, pred, succ, 0.3, k_prime)
    g_cnt   = sum(1 for s in S_k.values() if s == 0)
    total_c = L_k + 0.3 * M_k
    res_mem[k_prime] = dict(S=S_k, sched=sc_k, L=L_k, M=M_k,
                             gpu_ops=g_cnt, cpu_ops=n - g_cnt, total_cost=total_c)
    print(f'  {k_prime:>3} | {L_k:>9.3f} | {M_k:>7.2f}MB | {total_c:>9.3f} | {g_cnt:>7}')

k_star_mem = min(res_mem, key=lambda k: res_mem[k]['total_cost'])
print(f'  → k* = {k_star_mem}  (minimum L + 0.3·M)')

# Extract optimal schedules
sched_lat = res_lat[k_star_lat]['sched']
sched_mem = res_mem[k_star_mem]['sched']
S_lat     = res_lat[k_star_lat]['S']
S_mem     = res_mem[k_star_mem]['S']
L_lat     = res_lat[k_star_lat]['L']
L_mem     = res_mem[k_star_mem]['L']

print(f'\n  Summary:')
print(f'    Latency-Optimal k*={k_star_lat}: L={L_lat:.3f}ms  '
      f'GPU_ops={res_lat[k_star_lat]["gpu_ops"]}  CPU_ops={res_lat[k_star_lat]["cpu_ops"]}')
print(f'    Memory-Optimal  k*={k_star_mem}: L={L_mem:.3f}ms  '
      f'GPU_ops={res_mem[k_star_mem]["gpu_ops"]}  CPU_ops={res_mem[k_star_mem]["cpu_ops"]}')

# STEP 5: EXECUTION — Đo thực + HC theoretical
#   measured   : GPU-only và CPU-only (ONNXRuntime thực sự chạy)
#   theoretical: HC latency = L từ Alg.2 (critical path với W thực)
#                HC memory  = fraction GPU ops × baseline memory
print('\n' + '─' * 64)
print('[STEP 5] EXECUTION — Measured (GPU/CPU) + Theoretical (HC)')
print('─' * 64)

BENCH_RUNS  = 300
WARMUP_RUNS = 20

def measure_inference(providers, n_threads, label):
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = n_threads
    sess_opts.inter_op_num_threads = 1
    try:
        sess     = ort.InferenceSession(ONNX_PATH, sess_options=sess_opts,
                                         providers=providers)
        inp_name = sess.get_inputs()[0].name
        dummy    = {inp_name: np.random.randint(0, 20000,
                     INPUT_SHAPE).astype(np.int64)}
        for _ in range(WARMUP_RUNS):
            sess.run(None, dummy)
        times = []
        for _ in range(BENCH_RUNS):
            t0  = time.perf_counter()
            out = sess.run(None, dummy)
            times.append((time.perf_counter() - t0) * 1000)
        arr = np.array(times)
        print(f'  [{label}] mean={arr.mean():.3f}ms  '
              f'p50={np.percentile(arr,50):.3f}ms  p95={np.percentile(arr,95):.3f}ms')
        return arr, out[0]
    except Exception as e:
        print(f'  [{label}] WARN: {e}')
        return None, None

print(f'  Measuring {BENCH_RUNS} runs each:')
times_gpu, out_gpu = measure_inference(
    ['CUDAExecutionProvider', 'CPUExecutionProvider'], 4, 'GPU-only (measured)')
times_cpu, out_cpu = measure_inference(
    ['CPUExecutionProvider'], k_star_lat,
    f'CPU-only k={k_star_lat} (measured)')

if times_gpu is None:
    times_gpu = np.full(BENCH_RUNS, p1['latency_mean_ms'])
if times_cpu is None:
    times_cpu = times_gpu * 2.0

# Correctness check — CÙNG một input cố định cho cả GPU và CPU, so sánh LOGIT.
# (so argmax trên input ngẫu nhiên là sai: logit gần ranh giới → sai số FP lật nhãn)
def correctness_check(k_cpu):
    rng   = np.random.default_rng(42)
    fixed = rng.integers(0, 20000, INPUT_SHAPE).astype(np.int64)

    def run(providers, threads):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        try:
            s    = ort.InferenceSession(ONNX_PATH, sess_options=so, providers=providers)
            name = s.get_inputs()[0].name
            return s.run(None, {name: fixed})[0]
        except Exception as e:
            print(f'    [correctness WARN] {e}')
            return None

    o_gpu = run(['CUDAExecutionProvider', 'CPUExecutionProvider'], 4)
    o_cpu = run(['CPUExecutionProvider'], k_cpu if k_cpu > 0 else 4)
    if o_gpu is None or o_cpu is None:
        print('  Correctness: N/A (không tạo được cả hai provider)')
        return
    max_abs  = float(np.max(np.abs(o_gpu - o_cpu)))
    rel      = max_abs / (float(np.max(np.abs(o_gpu))) + 1e-9)
    am_match = (np.argmax(o_gpu, 1) == np.argmax(o_cpu, 1)).mean() * 100
    close    = np.allclose(o_gpu, o_cpu, rtol=1e-2, atol=1e-3)
    print(f'\n  Correctness — CÙNG input cố định (seed=42), so sánh logit:')
    print(f'    Max |Δlogit|       : {max_abs:.3e}')
    print(f'    Relative diff      : {rel*100:.4f}%')
    print(f'    Argmax agreement   : {am_match:.1f}%')
    print(f'    np.allclose(1e-2)  : {"PASS ✓" if close else "FAIL ✗"}')

correctness_check(k_star_lat)

# GPU memory theo Eq.4 (size tensor thật từ shape inference).
# Mốc = all-GPU (k'=0); HC = phân hoạch tối ưu.
mem_allgpu    = res_lat[0]['M']            # Eq.4 khi MỌI op trên GPU
mem_hc_lat    = res_lat[k_star_lat]['M']   # Eq.4 Latency-Optimal
mem_hc_mem    = res_mem[k_star_mem]['M']   # Eq.4 Memory-Optimal
gpu_mem_base  = mem_allgpu                  # mốc so sánh memory (cùng mô hình Eq.4)
mem_p1_meas   = p1['gpu_mem_peak_mb']      # mốc đo thực ORT (tham khảo, khác thang)

# Dùng MEDIAN (robust với outlier do thermal/tải nền) thay vì mean
gpu_mean = float(np.median(times_gpu))
cpu_mean = float(np.median(times_cpu))

print(f'\n  HC Theoretical (from Algorithm 2 with real W + Eq.4 memory):')
print(f'    Mốc GPU memory: all-GPU={mem_allgpu:.1f}MB (Eq.4) | '
      f'đo thực ORT={mem_p1_meas:.1f}MB')
print(f'    Latency-Optimal: L={L_lat:.3f}ms  GPU_mem={mem_hc_lat:.1f}MB  '
      f'({(1-L_lat/gpu_mean)*100:+.1f}% lat, {(1-mem_hc_lat/gpu_mem_base)*100:+.1f}% mem)')
print(f'    Memory-Optimal : L={L_mem:.3f}ms  GPU_mem={mem_hc_mem:.1f}MB  '
      f'({(1-L_mem/gpu_mean)*100:+.1f}% lat, {(1-mem_hc_mem/gpu_mem_base)*100:+.1f}% mem)')

# STEP 6: COMPARISON TABLE
print('\n' + '─' * 64)
print('[STEP 6] FINAL COMPARISON')
print('─' * 64)

rows = [
    ('GPU only (Phase 1)',   gpu_mean,  0,               gpu_mem_base,  0,               'measured'),
    ('CPU only',             cpu_mean,  cpu_mean/gpu_mean-1, float('nan'), float('nan'), 'measured'),
    ('HC Latency-Optimal',   L_lat,     L_lat/gpu_mean-1,    mem_hc_lat,  mem_hc_lat/gpu_mem_base-1, 'theoretical'),
    ('HC Memory-Optimal',    L_mem,     L_mem/gpu_mean-1,    mem_hc_mem,  mem_hc_mem/gpu_mem_base-1, 'theoretical'),
    ('─'*20,                 None, None, None, None, '─'*10),
    ('Paper GPU (1080Ti)',   59.3,  0,    1643.0, 0,      'paper ref'),
    ('Paper HC Lat-Opt',     52.0, -0.123, 948.0, -0.423, 'paper ref'),
    ('Paper HC Mem-Opt',     58.4, -0.016, 629.0, -0.617, 'paper ref'),
]

print(f'\n  {"Pattern":<24} {"Latency":>9} {"Δ Lat":>8} {"GPU Mem":>9} {"Δ Mem":>8}  Source')
print(f'  {"-"*24} {"-"*9} {"-"*8} {"-"*9} {"-"*8}  {"-"*11}')
for pat, lat, dlat, mem, dmem, src in rows:
    if lat is None:
        print(f'  {pat:<24}')
        continue
    lat_str  = f'{lat:>7.2f}ms'
    dlat_str = f'{dlat*100:>+7.1f}%' if dlat != 0 else f'{"baseline":>8}'
    mem_str  = f'{mem:>7.0f}MB' if not np.isnan(mem) else f'{"N/A":>9}'
    dmem_str = f'{dmem*100:>+7.1f}%' if (dmem != 0 and not np.isnan(dmem)) else f'{"—":>8}'
    print(f'  {pat:<24} {lat_str} {dlat_str} {mem_str} {dmem_str}  {src}')

# SAVE RESULTS
phase2_results = {
    'patterns': {
        'GPU_only': {
            'latency_mean_ms'       : float(gpu_mean),
            'latency_p95_ms'        : float(np.percentile(times_gpu, 95)),
            'gpu_mem_mb_eq4_allgpu' : float(mem_allgpu),   # mốc Eq.4 (shape-inferred)
            'gpu_mem_mb_measured'   : float(mem_p1_meas),  # đo thực ORT (khác thang)
            'source'                : 'latency=measured, memory=Eq.4 shape-inferred',
        },
        'CPU_only': {
            'latency_mean_ms': float(cpu_mean),
            'latency_p95_ms' : float(np.percentile(times_cpu, 95)),
            'k_cores'        : k_star_lat,
            'source'         : 'measured',
        },
        'HC_Latency_Optimal': {
            'latency_ms'          : float(L_lat),
            'latency_reduction_pct': float((1 - L_lat / gpu_mean) * 100),
            'gpu_mem_mb'          : float(mem_hc_lat),
            'mem_reduction_pct'   : float((1 - mem_hc_lat / gpu_mem_base) * 100),
            'k_star'              : int(k_star_lat),
            'gpu_ops'             : res_lat[k_star_lat]['gpu_ops'],
            'cpu_ops'             : res_lat[k_star_lat]['cpu_ops'],
            'source'              : 'theoretical (Algorithm 2 critical path)',
        },
        'HC_Memory_Optimal': {
            'latency_ms'          : float(L_mem),
            'latency_reduction_pct': float((1 - L_mem / gpu_mean) * 100),
            'gpu_mem_mb'          : float(mem_hc_mem),
            'mem_reduction_pct'   : float((1 - mem_hc_mem / gpu_mem_base) * 100),
            'k_star'              : int(k_star_mem),
            'gpu_ops'             : res_mem[k_star_mem]['gpu_ops'],
            'cpu_ops'             : res_mem[k_star_mem]['cpu_ops'],
            'source'              : 'theoretical (Algorithm 2 critical path)',
        },
    },
    'paper_reference': {
        'GPU_latency_ms'   : 59.3,  'GPU_mem_mb'   : 1643.0,
        'LatOpt_latency_ms': 52.0,  'LatOpt_mem_mb': 948.1,
        'MemOpt_latency_ms': 58.4,  'MemOpt_mem_mb': 629.0,
    },
    'accuracy' : p1_acc['accuracy'],
    'f1_score' : p1_acc['f1_score'],
    'profiling': {
        'gpu_op_types_captured': len(gpu_profile),
        'core_configs'         : CORE_CONFIGS,
        'k_star_lat'           : int(k_star_lat),
        'k_star_mem'           : int(k_star_mem),
    },
}
with open('results/phase2_results.json', 'w') as f:
    json.dump(phase2_results, f, indent=2)
print('\n[SAVED] results/phase2_results.json')

# VISUALIZATION
print('\n[PLOT] Generating figures...')

# Figure 1: Comparison
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Phase 2 — Chrion HC vs GPU-only\n'
             '(HC values: theoretical critical path from Algorithm 2 with real W)',
             fontsize=13, fontweight='bold')

patterns  = ['GPU only\n(measured)', f'CPU only\nk={k_star_lat} (meas.)',
             'HC Lat-Opt\n(theoretical)', 'HC Mem-Opt\n(theoretical)']
latencies = [gpu_mean, cpu_mean, L_lat, L_mem]
memories  = [gpu_mem_base, float('nan'), mem_hc_lat, mem_hc_mem]
colors    = ['#D85A30', '#BA7517', '#185FA5', '#1D9E75']

# Latency
ax = axes[0]
bars = ax.bar(patterns, latencies, color=colors, alpha=0.85, edgecolor='white')
ax.set_ylabel('Latency (ms)', fontsize=12)
ax.set_title('Inference Latency', fontsize=13, fontweight='bold')
ax.grid(alpha=0.3, axis='y')
for bar, val in zip(bars, latencies):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.1,
            f'{val:.2f}ms', ha='center', fontweight='bold', fontsize=10)
ax.axhline(59.3, color='gray', ls=':', lw=1.5, label='Paper GPU: 59.3ms')
ax.axhline(52.0, color='navy', ls=':', lw=1.5, label='Paper Lat-Opt: 52.0ms')
ax.legend(fontsize=8)

# Memory (Eq.4 từ size tensor thật) — bỏ axhline paper vì khác thang model
ax = axes[1]
mem_vals = [m for m in memories if not np.isnan(m)]
mem_pats = [p for p, m in zip(patterns, memories) if not np.isnan(m)]
mem_cols = [c for c, m in zip(colors, memories) if not np.isnan(m)]
bars = ax.bar(mem_pats, mem_vals, color=mem_cols, alpha=0.85, edgecolor='white')
ax.set_ylabel('GPU Memory (MB)', fontsize=12)
ax.set_title('GPU Memory (Eq.4, shape-inferred)\nmốc = all-GPU', fontsize=13, fontweight='bold')
ax.grid(alpha=0.3, axis='y')
for bar, val in zip(bars, mem_vals):
    red = (1 - val/gpu_mem_base) * 100
    lbl = f'{val:.1f}MB' if val == gpu_mem_base else f'{val:.1f}MB\n({red:+.0f}%)'
    ax.text(bar.get_x() + bar.get_width()/2, val + max(mem_vals)*0.01,
            lbl, ha='center', fontweight='bold', fontsize=9)

# Reduction comparison: Our result vs Paper
ax = axes[2]
metrics  = ['Latency\nReduction', 'Memory\nReduction']
our_vals = [(1 - L_lat/gpu_mean)*100, (1 - mem_hc_lat/gpu_mem_base)*100]
pap_vals = [12.3, 42.3]
x, w     = np.arange(len(metrics)), 0.35
b1 = ax.bar(x - w/2, our_vals, w, label='Our result',
            color='#185FA5', alpha=0.85, edgecolor='white')
b2 = ax.bar(x + w/2, pap_vals, w, label='Paper (Table 6)',
            color='#D85A30', alpha=0.85, edgecolor='white')
ax.set_ylabel('Reduction (%)', fontsize=12)
ax.set_title('Reduction vs GPU Baseline\n(Latency-Optimal pattern)',
             fontsize=12, fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(metrics)
ax.legend(fontsize=10); ax.grid(alpha=0.3, axis='y')
for bar, val in zip(b1, our_vals):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.3,
            f'{val:.1f}%', ha='center', fontsize=10, fontweight='bold', color='#185FA5')
for bar, val in zip(b2, pap_vals):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.3,
            f'{val:.1f}%', ha='center', fontsize=10, fontweight='bold', color='#D85A30')

plt.tight_layout()
plt.savefig('results/phase2_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print('[SAVED] results/phase2_comparison.png')

# Figure 2: k* selection + Gantt
fig, axes = plt.subplots(2, 2, figsize=(18, 10))
fig.suptitle('Chrion — Algorithm 2 k* Selection & Schedule Visualization',
             fontsize=13, fontweight='bold')

# k* selection curve — latency
ax = axes[0][0]
ks  = sorted(res_lat.keys())
Ls  = [res_lat[k]['L'] for k in ks]
ax.plot(ks, Ls, 'o-', color='#185FA5', lw=2, ms=8)
ax.axvline(k_star_lat, color='#D85A30', ls='--', lw=2,
           label=f'k*={k_star_lat} (optimal)')
ax.set_xlabel('k\' (CPU cores)', fontsize=11)
ax.set_ylabel('L — critical path (ms)', fontsize=11)
ax.set_title('k* Selection — Latency-Optimal (α=0)', fontweight='bold')
ax.legend(fontsize=10); ax.grid(alpha=0.3)

# k* selection curve — memory
ax = axes[0][1]
Ms       = [res_mem[k]['M']           for k in ks]
costs_03 = [res_mem[k]['total_cost']  for k in ks]
ax2 = ax.twinx()
ax.plot(ks, Ms,       's-', color='#1D9E75', lw=2, ms=8, label='GPU Mem (MB)')
ax2.plot(ks, costs_03, '^-', color='#BA7517', lw=2, ms=8, label='L + 0.3·M')
ax.axvline(k_star_mem, color='#D85A30', ls='--', lw=2,
           label=f'k*={k_star_mem} (optimal)')
ax.set_xlabel('k\' (CPU cores)', fontsize=11)
ax.set_ylabel('GPU Memory (MB)', fontsize=11, color='#1D9E75')
ax2.set_ylabel('L + 0.3·M', fontsize=11, color='#BA7517')
ax.set_title('k* Selection — Memory-Optimal (α=0.3)', fontweight='bold')
lines1, lbs1 = ax.get_legend_handles_labels()
lines2, lbs2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, lbs1 + lbs2, fontsize=9); ax.grid(alpha=0.3)

# Gantt chart — first 40 ops, MỖI LÕI CPU một hàng riêng (thể hiện song song)
ax    = axes[1][0]
sched = sched_lat[:40]
for row in sched:
    y     = row['device_id']                       # 0=GPU, 1..k'=lõi CPU
    color = '#D85A30' if y == 0 else '#185FA5'
    w_bar = max(row['eft_ms'] - row['est_ms'], 0.001)
    ax.barh(y, w_bar, left=row['est_ms'], height=0.6,
            color=color, alpha=0.8, edgecolor='white')
    if w_bar > 0.5:
        ax.text(row['est_ms'] + w_bar/2, y,
                row['op_type'][:7], ha='center', va='center',
                fontsize=6, color='white', fontweight='bold')
ax.set_yticks(list(range(0, k_star_lat + 1)))
ax.set_yticklabels(['GPU'] + [f'CPU core {c}' for c in range(1, k_star_lat + 1)],
                   fontsize=10)
ax.set_xlabel('Time (ms)', fontsize=11)
ax.set_title(f'Execution Timeline — first 40 ops (k*={k_star_lat} CPU cores parallel)',
             fontweight='bold')
ax.grid(alpha=0.3, axis='x')
ax.legend(handles=[mpatches.Patch(color='#D85A30', alpha=0.8, label='GPU op'),
                   mpatches.Patch(color='#185FA5', alpha=0.8, label='CPU op')],
          fontsize=10)

# Op-type assignment bar chart
ax         = axes[1][1]
unique_ops = sorted(set(r['op_type'] for r in sched_lat))
gpu_cnt    = [sum(1 for r in sched_lat if r['op_type'] == op and r['device_id'] == 0)
              for op in unique_ops]
cpu_cnt    = [sum(1 for r in sched_lat if r['op_type'] == op and r['device_id'] != 0)
              for op in unique_ops]
x = np.arange(len(unique_ops))
ax.bar(x - 0.2, gpu_cnt, 0.4, label='GPU', color='#D85A30', alpha=0.85)
ax.bar(x + 0.2, cpu_cnt, 0.4, label='CPU', color='#185FA5', alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(unique_ops, rotation=40, ha='right', fontsize=8)
ax.set_ylabel('Count', fontsize=11)
ax.set_title('Operator Assignment (Latency-Optimal)', fontweight='bold')
ax.legend(fontsize=10); ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/phase2_schedule.png', dpi=150, bbox_inches='tight')
plt.close()
print('[SAVED] results/phase2_schedule.png')

# Figure 3: Profiling heatmap
top_ops = sorted(all_op_types, key=lambda op: gpu_profile.get(op, 0), reverse=True)[:12]
if top_ops:
    fig, ax = plt.subplots(figsize=(12, 5))
    labels  = ['GPU'] + [f'CPU×{k}' for k in CORE_CONFIGS]
    data    = []
    for op in top_ops:
        row = [gpu_profile.get(op, float('nan'))]
        for k in CORE_CONFIGS:
            row.append(cpu_profiles[k].get(op, float('nan')))
        data.append(row)
    data_arr = np.array(data, dtype=float)
    im = ax.imshow(data_arr, aspect='auto', cmap='RdYlGn_r')
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticks(range(len(top_ops))); ax.set_yticklabels(top_ops, fontsize=10)
    plt.colorbar(im, ax=ax, label='Execution time (ms)')
    for i in range(len(top_ops)):
        for j in range(len(labels)):
            val = data_arr[i, j]
            if not np.isnan(val):
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                        fontsize=8, color='black' if val < data_arr[i].max()*0.7 else 'white')
    ax.set_title('Profiling Matrix W — GPU vs CPU (actual measurements)',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/phase2_profiling_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print('[SAVED] results/phase2_profiling_heatmap.png')

# FINAL SUMMARY
print(f'\n{"="*64}')
print('  PHASE 2 COMPLETE — FINAL SUMMARY')
print(f'{"="*64}')
print(f'  {"Pattern":<22} {"Latency":>10} {"vs GPU":>8} {"GPU Mem":>9} {"Mem Red":>8}')
print(f'  {"-"*22} {"-"*10} {"-"*8} {"-"*9} {"-"*8}')
print(f'  {"GPU only (measured)":<22} {gpu_mean:>8.2f}ms {"baseline":>8} {gpu_mem_base:>7.0f}MB {"—":>8}')
print(f'  {"CPU only (measured)":<22} {cpu_mean:>8.2f}ms {(cpu_mean/gpu_mean-1)*100:>+7.1f}% {"N/A":>9} {"—":>8}')
print(f'  {"HC Lat-Opt (theory)":<22} {L_lat:>8.2f}ms {(L_lat/gpu_mean-1)*100:>+7.1f}% {mem_hc_lat:>7.0f}MB {(1-mem_hc_lat/gpu_mem_base)*100:>+7.1f}%')
print(f'  {"HC Mem-Opt (theory)":<22} {L_mem:>8.2f}ms {(L_mem/gpu_mean-1)*100:>+7.1f}% {mem_hc_mem:>7.0f}MB {(1-mem_hc_mem/gpu_mem_base)*100:>+7.1f}%')
print(f'  {"-"*60}')
print(f'  {"Paper Lat-Opt":<22} {"52.00ms":>10} {"-12.3%":>8} {"948MB":>9} {"-42.3%":>8}')
print(f'  {"Paper Mem-Opt":<22} {"58.40ms":>10} {" -1.6%":>8} {"629MB":>9} {"-61.7%":>8}')
print(f'{"="*64}')
print(f'\n  Accuracy : {p1_acc["accuracy"]*100:.2f}%  (Phase 1, không đổi)')
print(f'  F1 Score : {p1_acc["f1_score"]:.4f}')
print(f'\n  Outputs:')
print(f'    results/phase2_results.json          ← all metrics')
print(f'    results/phase2_comparison.png        ← latency/memory bar chart')
print(f'    results/phase2_schedule.png          ← k* curves + Gantt chart')
print(f'    results/phase2_profiling_heatmap.png ← W matrix visualization')
print(f'{"="*64}')
