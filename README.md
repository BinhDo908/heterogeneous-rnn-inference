# Heterogeneous Computing — BiLSTM + Chrion HC
## Môn: Tính Toán Song Song

---

## Tổng quan đề tài

**Tên đề tài:** Phân tích hiệu năng RNN Inference trên kiến trúc Tính toán Dị cơ (Heterogeneous Computing)

**Paper tham chiếu:** Chrion: Optimizing Recurrent Neural Network Inference by Collaboratively Utilizing CPUs and GPUs (arxiv:2307.11339)

**Cấu trúc thực nghiệm:**
- Phase 1: Train BiLSTM cho bài toán Sentiment Analysis → đo baseline GPU-only
- Phase 2: Recreate Chrion workflow (parse → profile → Alg1 → Alg2) → lập lịch + đo song song đa lõi CPU
- Phase 2b: Batch-size sweep → tìm điểm giao GPU↔CPU, khi nào HC có lợi
- Phase 3: Thực thi SONG SONG DỊ CẤU THẬT — CPU || GPU đồng thời, đo wall-clock

**Tính toán song song trong đồ án (2 dạng, đều đo thực):**
| Dạng | Ở đâu | Kết quả |
|------|-------|---------|
| Song song đa lõi CPU (intra-operator) | Phase 2 — k* sweep | LSTM: 1 lõi 5.3ms → 4 lõi 2.3ms (~2.3x) |
| Song song dị cấu CPU‖GPU (concurrent serving) | Phase 3 | throughput +60% vs GPU-only, overlap ~94% |

---

## Cấu trúc thư mục

```
D:\Parallel Computing\
│
├── README.md                  ← file này
├── requirements.txt           ← thư viện cần cài
├── setup.bat                  ← chạy 1 lần để cài môi trường
│
├── phase1_train.py            ← train BiLSTM + đo baseline
├── phase2_chrion.py           ← Chrion HC workflow
├── models/
│   ├── bilstm_best.pt         ← PyTorch weights (từ Phase 1)
│   ├── bilstm_merged.onnx     ← ONNX model (từ Phase 1)
│   └── glove.6B.100d.txt      ← GloVe embeddings (tự download)
│
└── results/
    ├── phase1_results.json    ← latency/memory baseline
    ├── phase1_accuracy.json   ← predictions để verify correctness
    ├── phase2_results.json    ← kết quả sau HC
    └── *.png                  ← biểu đồ báo cáo
```

---

## Setup

```bash
# Chạy file setup (1 lần)
setup.bat

# Sau đó (chạy theo thứ tự):
python phase1_train.py        # ~30 phút — train + baseline + export ONNX
python phase2_chrion.py       # ~3 phút  — Chrion workflow + k* sweep (song song đa lõi CPU)
python phase2_batch_sweep.py  # ~4 phút  — điểm giao GPU↔CPU theo batch
python phase3_parallel_hc.py  # ~1 phút  — CPU‖GPU chạy SONG SONG thật, đo throughput
```

> **Lưu ý môi trường (đã nhúng sẵn trong code):** các script tự set `KMP_DUPLICATE_LIB_OK`,
> UTF-8 stdout, và trỏ ONNXRuntime tới CUDA DLLs trong `torch/lib` (nếu thiếu, ORT âm thầm
> chạy CPU → mọi số "GPU" sẽ sai). Chỉ cần chọn đúng interpreter anaconda3 là chạy được.

---

## Model: BiLSTM Sentiment Analysis

**Task:** Phân loại review phim IMDB → Positive / Negative

**Kiến trúc:**
```
Input: token IDs [batch=32, seq=400]
  → Embedding (GloVe 100d pretrained)
  → BiLSTM × 3 layers (hidden=128) + LayerNorm + Residual
  → Attention Pooling
  → Dense → 2 classes
```

**Tại sao chọn task này:** RNN phù hợp nhất với Chrion vì:
- Khi export ONNX, LSTM tạo ra 5 operator: Gather, Unsqueeze, LSTM_op, Squeeze, Concat
- Gather/Unsqueeze/Squeeze/Concat → CPU nhanh hơn GPU 10-20x (GPU kernel overhead lớn hơn compute)
- LSTM_op → GPU nhanh hơn 3.4x
- → Cơ hội schedule HC rõ ràng

---

## Chrion Workflow (Phase 2)

```
ONNX model
    ↓
[PARSING]      → DAG: G=(V,E), pred(), succ()
    ↓
[PROFILING]    → Ma trận W ∈ R^(n×(k+1)): thời gian mỗi op trên GPU/CPU×k cores
    ↓
[SORTING]      → Algorithm 1: Topological Sort (BFS+DFS hybrid) → thứ tự O
    ↓
[PARTITION]    → Algorithm 2: Device Selection (greedy minimize EFT + αM) → schedule S
    ↓
[EXECUTION]    → CPU thread pool + GPU thread pool chạy song song
    ↓
[COMPARISON]   → Latency ↓12%, GPU Memory ↓42%, Accuracy không đổi
```

---

## Metrics so sánh (theo paper Table 6)

| Metric | Phase 1 GPU-only | Phase 2 Chrion | Kỳ vọng |
|--------|-----------------|----------------|---------|
| Latency (ms) | baseline | đo được | giảm ~12% |
| GPU Memory (MB) | baseline | đo được | giảm ~42% |
| Accuracy (%) | baseline | phải bằng | không đổi |
| F1 Score | baseline | phải bằng | không đổi |

---

## Kết quả thực nghiệm

**Phase 2 — Chrion HC vs GPU-only** (latency & GPU memory, đối chiếu paper Table 6):

![Phase 2 — so sánh latency và GPU memory](results/phase2_comparison.png)

**Phase 3 — Thực thi song song dị cấu CPU‖GPU thật** (đo wall-clock; quét số lõi CPU để cân bằng giữa đóng góp của CPU và tranh chấp GPU host):

![Phase 3 — throughput CPU song song GPU](results/phase3_parallel.png)

---

## Công thức chính từ paper

**Latency tổng (Eq.1):**
L = max_{succ(v_i)=∅} { AFT(v_i) }

**EST (Eq.2):**
EST(v_i, p_j) = max( avail[j], max_{v_m ∈ pred(v_i)} { AFT(v_m) + C_{m,i}/b } )

**EFT (Eq.3):**
EFT(v_i, p_j) = W[i][0] + EST   nếu j=0 (GPU)
EFT(v_i, p_j) = W[i][k'] + EST  nếu j≠0 (CPU k' cores)

**Objective (Eq.5):**
minimize L + α×M

**α=0** → Latency-Optimal | **α lớn** → Memory-Optimal

---

## Hardware tham chiếu

| | Paper | Cấu hình của tôi |
|---|---|---|
| GPU | RTX 1080Ti (12GB) | RTX 5060 |
| CPU | Intel Xeon E5-2685 v3 (24 cores) | CPU local |
| RAM | 128 GB | RAM local |
| CUDA | 11.0 | 12.8+ |

---

## Lưu ý RTX 5060 (Blackwell sm_120)

PyTorch cần bản cu128 hoặc nightly để hỗ trợ Blackwell.
File setup.bat đã xử lý điều này tự động.
