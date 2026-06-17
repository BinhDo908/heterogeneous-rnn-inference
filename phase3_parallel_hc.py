"""
Phase 3 - THUC THI SONG SONG DI CAU THAT (CPU + GPU dong thoi)
Day la phan TINH TOAN SONG SONG CHAY THAT cua do an (do wall-clock, khong mo phong).

DONG CO TU PAPER:
  "Tan dung CPU dang RANH trong cluster de BO SUNG suc tinh cho GPU khi
   phuc vu HANG NGAN request inference" (Chrion, Section 1 & 2).

KICH BAN: Concurrent Heterogeneous Serving (phuc vu request song song)
  Mot luong request chay tren GPU  ||  mot luong request chay tren CPU
  Hai luong chay DONG THOI tren 2 thread  ->  throughput = GPU + CPU.

VAN DE RESOURCE CONTENTION (phat hien quan trong):
  GPU can CPU de LAUNCH kernel. Neu CPU session chiem qua nhieu loi, thread host
  cua GPU bi DOI CPU -> GPU dung cho -> throughput GPU sup -> HC co the AM.
  => Phai TIM SO LOI CPU toi uu: du de CPU phu them, nhung khong lam doi GPU.
  Day la bai toan PHAN BO TAI NGUYEN - dung chat tinh toan song song.

CO SO KY THUAT:
  ONNXRuntime nha GIL khi goi sess.run() -> 2 thread Python THUC SU chay dong thoi.

Output: results/phase3_results.json , results/phase3_parallel.png
"""

import os, sys, json, time
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass
import numpy as np
import torch
os.add_dll_directory(os.path.join(os.path.dirname(torch.__file__), 'lib'))
import onnxruntime as ort
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor

# CONFIG
ONNX_PATH        = 'models/bilstm_merged.onnx'
SEQ_LEN          = 96
REQUEST_BATCH    = 16            # batch moi request (regime serving)
GPU_SESS_THREADS = 1            # GPU session dung IT thread -> giam tranh CPU voi GPU host
CPU_CORE_OPTIONS = [1, 2, 3, 4, 6]   # quet so loi CPU cho HC -> tim diem khong doi GPU
DURATION         = 2.0          # giay - moi phep do chay lien tuc trong khoang nay

print('=' * 64)
print('PHASE 3 - REAL HETEROGENEOUS PARALLEL SERVING (CPU || GPU)')
print('=' * 64)
cuda_ok = 'CUDAExecutionProvider' in ort.get_available_providers()
print(f'CUDA available : {cuda_ok}')
print(f'Request batch  : {REQUEST_BATCH}  |  Seq: {SEQ_LEN}')
print(f'GPU sess threads: {GPU_SESS_THREADS}  |  Quet CPU cores: {CPU_CORE_OPTIONS}')
print(f'Moi phep do    : {DURATION}s lien tuc')
if not cuda_ok:
    print('\n[FATAL] CUDA provider khong san sang.'); sys.exit(1)

# TAO SESSION
def make_session(providers, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    return ort.InferenceSession(ONNX_PATH, sess_options=so, providers=providers)

gpu_sess = make_session(['CUDAExecutionProvider', 'CPUExecutionProvider'], GPU_SESS_THREADS)
INPUT    = gpu_sess.get_inputs()[0].name
rng      = np.random.default_rng(42)
req      = rng.integers(0, 20000, (REQUEST_BATCH, SEQ_LEN)).astype(np.int64)
feed     = {INPUT: req}

# Correctness: GPU vs CPU cung 1 request
cpu_sess_chk = make_session(['CPUExecutionProvider'], 4)
o_g = gpu_sess.run(None, feed)[0]
o_c = cpu_sess_chk.run(None, feed)[0]
print(f'\nCorrectness GPU vs CPU : max|Δlogit|={np.max(np.abs(o_g-o_c)):.2e}  '
      f'allclose={np.allclose(o_g, o_c, rtol=1e-2, atol=1e-3)}')

pool = ThreadPoolExecutor(max_workers=2)

def throughput_single(sess, duration=DURATION):
    """Chay lien tuc `duration` giay, dem so request hoan thanh."""
    sess.run(None, feed)                          # warmup
    cnt, t_end = 0, time.perf_counter() + duration
    while time.perf_counter() < t_end:
        sess.run(None, feed); cnt += 1
    return cnt

def throughput_hc(cpu_sess, duration=DURATION):
    """Chay GPU-loop || CPU-loop DONG THOI tren 2 thread trong `duration` giay."""
    counters = {'gpu': 0, 'cpu': 0}
    def loop(sess, key):
        sess.run(None, feed)                      # warmup
        c, t_end = 0, time.perf_counter() + duration
        while time.perf_counter() < t_end:
            sess.run(None, feed); c += 1
        counters[key] = c
    fg = pool.submit(loop, gpu_sess, 'gpu')
    fc = pool.submit(loop, cpu_sess, 'cpu')
    fg.result(); fc.result()
    return counters['gpu'], counters['cpu']

# GPU BASELINE
print('\n--- GPU-only baseline ---')
n_gpu    = throughput_single(gpu_sess)
tput_gpu = n_gpu * REQUEST_BATCH / DURATION
print(f'  GPU-only : {n_gpu} req/{DURATION}s  ->  {tput_gpu:.0f} samples/s')

# QUET SO LOI CPU CHO HC (tim diem khong doi GPU)
print('\n--- Quet so loi CPU cho HC (CPU || GPU dong thoi) ---')
print(f'  {"CPU cores":>9} | {"CPU-only":>10} | {"GPU(HC)":>8} | {"CPU(HC)":>8} | '
      f'{"HC tput":>9} | {"vs GPU":>8}')
print(f'  {"-"*9}-+-{"-"*10}-+-{"-"*8}-+-{"-"*8}-+-{"-"*9}-+-{"-"*8}')

sweep = []
for c in CPU_CORE_OPTIONS:
    cpu_sess_c = make_session(['CPUExecutionProvider'], c)
    n_cpu_c    = throughput_single(cpu_sess_c)
    tput_cpu_c = n_cpu_c * REQUEST_BATCH / DURATION
    g_hc, c_hc = throughput_hc(cpu_sess_c)
    tput_hc_c  = (g_hc + c_hc) * REQUEST_BATCH / DURATION
    delta      = (tput_hc_c / tput_gpu - 1) * 100
    sweep.append(dict(cpu_cores=c, tput_cpu=tput_cpu_c, tput_hc=tput_hc_c,
                      gpu_hc=g_hc, cpu_hc=c_hc, delta_vs_gpu=delta))
    print(f'  {c:>9} | {tput_cpu_c:>8.0f}/s | {g_hc:>8} | {c_hc:>8} | '
          f'{tput_hc_c:>7.0f}/s | {delta:>+7.1f}%')

best = max(sweep, key=lambda s: s['tput_hc'])

# KET QUA
tput_hc_best = best['tput_hc']
speedup      = tput_hc_best / tput_gpu
tput_cpu_best = best['tput_cpu']
ideal_sum    = tput_gpu + tput_cpu_best
overlap_eff  = tput_hc_best / ideal_sum * 100

print(f'\n{"="*64}')
print('  KET QUA - SONG SONG DI CAU (concurrent serving)')
print(f'{"="*64}')
print(f'  Best HC config         : CPU={best["cpu_cores"]} cores')
print(f'  GPU-only               : {tput_gpu:.0f} samples/s')
print(f'  CPU-only (best cfg)    : {tput_cpu_best:.0f} samples/s')
print(f'  HC (CPU || GPU)        : {tput_hc_best:.0f} samples/s  ({(speedup-1)*100:+.1f}% vs GPU)')
print(f'  Overlap efficiency     : {overlap_eff:.1f}%')
print(f'  → HC speedup vs GPU    : {speedup:.3f}x')
if speedup > 1:
    print(f'  → KET LUAN: voi {best["cpu_cores"]} loi CPU, HC tang throughput {(speedup-1)*100:.0f}%')
else:
    print(f'  → KET LUAN: GPU qua nhanh (high clock) -> CPU session lam doi GPU host')
    print(f'             -> contention vuot loi ich. HC chi loi khi GPU it tai hon.')
print(f'{"="*64}')

# SAVE + PLOT
with open('results/phase3_results.json', 'w') as f:
    json.dump(dict(request_batch=REQUEST_BATCH, seq_len=SEQ_LEN, duration_s=DURATION,
                   gpu_sess_threads=GPU_SESS_THREADS, throughput_gpu=tput_gpu,
                   best_cpu_cores=best['cpu_cores'], throughput_hc_best=tput_hc_best,
                   speedup_vs_gpu=speedup, overlap_efficiency_pct=overlap_eff,
                   sweep=sweep), f, indent=2)
print('\n[SAVED] results/phase3_results.json')

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle('Phase 3 - Song song di cau CPU || GPU: anh huong cua RESOURCE CONTENTION',
             fontsize=13, fontweight='bold')

# Panel 1: HC throughput vs so loi CPU (the hien tradeoff contention)
ax = axes[0]
cores = [s['cpu_cores'] for s in sweep]
hc_t  = [s['tput_hc']   for s in sweep]
ax.plot(cores, hc_t, 'o-', color='#185FA5', lw=2.5, ms=9, label='HC (CPU || GPU)')
ax.axhline(tput_gpu, color='#D85A30', ls='--', lw=2, label=f'GPU-only: {tput_gpu:.0f}/s')
ax.scatter([best['cpu_cores']], [tput_hc_best], color='red', s=200, marker='*',
           zorder=5, label=f'Best: {best["cpu_cores"]} cores, {tput_hc_best:.0f}/s')
ax.set_xlabel('So loi CPU cho CPU session', fontsize=11)
ax.set_ylabel('Throughput (samples/s)', fontsize=11)
ax.set_title('HC throughput vs so loi CPU\n(qua nhieu loi -> doi GPU host -> tut)',
             fontweight='bold')
ax.legend(fontsize=9); ax.grid(alpha=0.3)

# Panel 2: bar chart best config
ax = axes[1]
names = ['GPU-only', 'CPU-only\n(best cfg)', 'HC\n(CPU || GPU)']
vals  = [tput_gpu, tput_cpu_best, tput_hc_best]
cols  = ['#D85A30', '#1D9E75', '#185FA5']
bars  = ax.bar(names, vals, color=cols, alpha=0.85, edgecolor='white', linewidth=1.5)
ax.axhline(ideal_sum, color='gray', ls='--', lw=1.8,
           label=f'Tong ly thuyet = {ideal_sum:.0f}')
ax.set_ylabel('Throughput (samples/s)', fontsize=11)
ax.set_title(f'Best HC config (CPU={best["cpu_cores"]} cores)\n'
             f'overlap = {overlap_eff:.0f}%', fontweight='bold')
ax.legend(fontsize=10); ax.grid(alpha=0.3, axis='y')
for bar, v in zip(bars, vals):
    ax.text(bar.get_x()+bar.get_width()/2, v + max(vals)*0.01,
            f'{v:.0f}', ha='center', fontweight='bold', fontsize=11)

plt.tight_layout()
plt.savefig('results/phase3_parallel.png', dpi=150, bbox_inches='tight')
plt.close()
pool.shutdown()
print('[SAVED] results/phase3_parallel.png')
print(f'\n  Day la TINH TOAN SONG SONG THAT (wall-clock). Quet so loi CPU cho thay')
print(f'  bai toan phan bo tai nguyen: can can bang giua dong gop CPU va tranh chap GPU host.')
