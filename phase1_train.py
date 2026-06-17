"""
Phase 1 — BiLSTM Baseline (GPU only)
Task   : Sentiment Analysis (IMDB)
Model  : BiLSTM 3 layers + GloVe + Attention
Output : models/bilstm_best.pt
         models/bilstm_merged.onnx
         results/phase1_results.json
         results/phase1_accuracy.json
         results/phase1_summary.png
"""

import os, re, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import Counter
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              confusion_matrix, roc_curve)

# 0. SETUP
os.makedirs('models',  exist_ok=True)
os.makedirs('results', exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('='*60)
print('PHASE 1 — BiLSTM Baseline')
print('='*60)
print(f'Device : {DEVICE}')
if torch.cuda.is_available():
    print(f'GPU    : {torch.cuda.get_device_name(0)}')
    print(f'VRAM   : {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB')

# 1. CONFIG
CONFIG = {
    'num_layers' : 3,
    'batch_size' : 32,
    'io_size'    : 128,    # hidden_dim
    'seq_len'    : 400,
    'vocab_size' : 20000,
    'embed_dim'  : 100,    # GloVe dim
    'num_classes': 2,
    'epochs'     : 10,
    'lr'         : 2e-4,
    'dropout'    : 0.5,
    # theo paper Chrion Table 6
    'bench_batch': 8,
    'bench_seq'  : 96,
    'warmup_runs': 50,
    'bench_runs' : 1000,
}
PAD_IDX, UNK_IDX = 0, 1

print(f'\nConfig:')
for k,v in CONFIG.items():
    print(f'  {k:<15} = {v}')

# 2. DATA
print('\n[DATA] Loading IMDB...')
from datasets import load_dataset
raw = load_dataset('stanfordnlp/imdb')
print(f'  Train: {len(raw["train"]):,} | Test: {len(raw["test"]):,}')

def tokenize(text):
    text = text.lower()
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'[^a-z0-9\s\'\-]', ' ', text)
    return text.split()

print('[DATA] Building vocabulary...')
counter = Counter()
for item in raw['train']:
    counter.update(tokenize(item['text']))

top_words = [w for w, _ in counter.most_common(CONFIG['vocab_size'] - 2)]
word2idx  = {w: i+2 for i, w in enumerate(top_words)}
word2idx['<PAD>'] = PAD_IDX
word2idx['<UNK>'] = UNK_IDX
print(f'  Vocab: {len(word2idx):,} tokens')

class IMDBDataset(Dataset):
    def __init__(self, data, word2idx, seq_len):
        self.data, self.w2i, self.L = data, word2idx, seq_len
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        ids  = [self.w2i.get(t, UNK_IDX) for t in tokenize(item['text'])]
        ids  = ids[:self.L] if len(ids) >= self.L else ids + [PAD_IDX]*(self.L-len(ids))
        return torch.tensor(ids, dtype=torch.long), torch.tensor(item['label'], dtype=torch.long)

train_loader = DataLoader(IMDBDataset(raw['train'], word2idx, CONFIG['seq_len']),
                          batch_size=CONFIG['batch_size'], shuffle=True, num_workers=0, pin_memory=True)
test_loader  = DataLoader(IMDBDataset(raw['test'],  word2idx, CONFIG['seq_len']),
                          batch_size=CONFIG['batch_size'], shuffle=False, num_workers=0, pin_memory=True)
print(f'  Train batches: {len(train_loader):,} | Test batches: {len(test_loader):,}')

# 3. GLOVE EMBEDDINGS
GLOVE_PATH = 'models/glove.6B.100d.txt'
print(f'\n[GLOVE] Loading from {GLOVE_PATH}...')
glove = {}
with open(GLOVE_PATH, encoding='utf-8') as f:
    for line in f:
        parts = line.split()
        glove[parts[0]] = np.array(parts[1:], dtype=np.float32)

E = CONFIG['embed_dim']
emb_matrix = np.random.uniform(-0.1, 0.1, (CONFIG['vocab_size'], E)).astype(np.float32)
emb_matrix[PAD_IDX] = np.zeros(E)
found = 0
for word, idx in word2idx.items():
    if idx < CONFIG['vocab_size'] and word in glove:
        emb_matrix[idx] = glove[word]
        found += 1
print(f'  Coverage: {found:,} / {CONFIG["vocab_size"]:,} ({found/CONFIG["vocab_size"]*100:.1f}%)')
embedding_tensor = torch.FloatTensor(emb_matrix)

# 4. MODEL
class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, num_classes, dropout):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embedding  = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_drop = nn.Dropout(dropout * 0.5)
        self.lstm_layers = nn.ModuleList()
        self.norm_layers  = nn.ModuleList()
        for i in range(num_layers):
            in_dim = embed_dim if i == 0 else hidden_dim * 2
            self.lstm_layers.append(nn.LSTM(
                input_size=in_dim, hidden_size=hidden_dim,
                num_layers=1, batch_first=True, bidirectional=True))
            self.norm_layers.append(nn.LayerNorm(hidden_dim * 2))
        self.attention  = nn.Linear(hidden_dim * 2, 1)
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim*2, hidden_dim), nn.GELU(),
            nn.Dropout(dropout*0.5), nn.Linear(hidden_dim, num_classes))
        self._init_weights()

    def _init_weights(self):
        for lstm in self.lstm_layers:
            for name, p in lstm.named_parameters():
                if 'weight_ih' in name: nn.init.xavier_uniform_(p)
                elif 'weight_hh' in name: nn.init.orthogonal_(p)
                elif 'bias' in name:
                    p.data.zero_()
                    n = p.size(0)
                    p.data[n//4:n//2].fill_(1.0)

    def forward(self, x):
        out = self.embed_drop(self.embedding(x))
        for lstm, norm in zip(self.lstm_layers, self.norm_layers):
            residual = out
            out, _ = lstm(out)
            out = norm(out)
            if residual.shape[-1] == out.shape[-1]:
                out = out + residual
        attn   = torch.softmax(self.attention(out).squeeze(-1), dim=1).unsqueeze(-1)
        pooled = (out * attn).sum(dim=1)
        return self.classifier(self.dropout(pooled))

model = BiLSTMClassifier(
    vocab_size=CONFIG['vocab_size'], embed_dim=CONFIG['embed_dim'],
    hidden_dim=CONFIG['io_size'],   num_layers=CONFIG['num_layers'],
    num_classes=CONFIG['num_classes'], dropout=CONFIG['dropout']
).to(DEVICE)
model.embedding.weight.data.copy_(embedding_tensor)
model.embedding.weight.requires_grad = True

total = sum(p.numel() for p in model.parameters())
print(f'\n[MODEL] BiLSTM ready | Params: {total:,}')

# 5. TRAINING
criterion    = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer    = optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=1e-2)
total_steps  = CONFIG['epochs'] * len(train_loader)
warmup_steps = total_steps // 10

def get_lr(step):
    if step < warmup_steps: return step / max(1, warmup_steps)
    p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return max(0.0, 0.5 * (1 + np.cos(np.pi * p)))
scheduler = optim.lr_scheduler.LambdaLR(optimizer, get_lr)

def run_epoch(model, loader, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with (torch.enable_grad() if train else torch.no_grad()):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            if train: optimizer.zero_grad()
            logits = model(x)
            loss   = criterion(logits, y)
            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
            total_loss += loss.item()
            correct    += (logits.argmax(1) == y).sum().item()
            total      += y.size(0)
    return total_loss / len(loader), correct / total

history, best_acc = [], 0.0
print(f'\n{"="*64}')
print(f'  TRAINING — {CONFIG["epochs"]} epochs')
print(f'{"="*64}')
print(f'  {"Epoch":>5} | {"TrainLoss":>9} | {"TrainAcc":>8} | {"ValLoss":>7} | {"ValAcc":>7} | {"Time":>5}')
print(f'  {"-"*5}-+-{"-"*9}-+-{"-"*8}-+-{"-"*7}-+-{"-"*7}-+-{"-"*5}')

for ep in range(1, CONFIG['epochs']+1):
    t0 = time.time()
    tl, ta = run_epoch(model, train_loader, train=True)
    vl, va = run_epoch(model, test_loader,  train=False)
    dt = time.time() - t0
    tag = ' ✓ BEST' if va > best_acc else ''
    if va > best_acc:
        best_acc = va
        torch.save(model.state_dict(), 'models/bilstm_best.pt')
    history.append({'epoch':ep,'train_loss':tl,'train_acc':ta,'val_loss':vl,'val_acc':va,'time':dt})
    print(f'  {ep:>5} | {tl:>9.4f} | {ta*100:>7.2f}% | {vl:>7.4f} | {va*100:>7.2f}% | {dt:>4.0f}s{tag}')

print(f'{"="*64}')
print(f'  Best Val Accuracy: {best_acc*100:.2f}%')

# 6. ACCURACY EVALUATION
print('\n[EVAL] Running full test set evaluation...')
model.load_state_dict(torch.load('models/bilstm_best.pt'))
model.eval()

all_preds, all_labels, all_probs = [], [], []
with torch.no_grad():
    for x, y in test_loader:
        logits = model(x.to(DEVICE))
        probs  = torch.softmax(logits, dim=1)[:, 1]
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(y.numpy())
        all_probs.extend(probs.cpu().numpy())

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs  = np.array(all_probs)

acc   = accuracy_score(all_labels, all_preds)
f1    = f1_score(all_labels, all_preds)
auc   = roc_auc_score(all_labels, all_probs)
cm    = confusion_matrix(all_labels, all_preds)
prec  = cm[1,1]/(cm[1,1]+cm[0,1]) if (cm[1,1]+cm[0,1])>0 else 0
rec   = cm[1,1]/(cm[1,1]+cm[1,0]) if (cm[1,1]+cm[1,0])>0 else 0
fpr, tpr, _ = roc_curve(all_labels, all_probs)

print(f'\n{"="*52}')
print(f'  ACCURACY METRICS')
print(f'{"="*52}')
print(f'  Accuracy  : {acc*100:>7.2f} %')
print(f'  F1 Score  : {f1:>7.4f}')
print(f'  AUC-ROC   : {auc:>7.4f}')
print(f'  Precision : {prec:>7.4f}')
print(f'  Recall    : {rec:>7.4f}')
print(f'{"="*52}')

with open('results/phase1_accuracy.json', 'w') as f:
    json.dump({'accuracy':float(acc),'f1_score':float(f1),'auc_roc':float(auc),
               'precision':float(prec),'recall':float(rec),
               'predictions':all_preds.tolist(),'labels':all_labels.tolist(),
               'probabilities':all_probs.tolist()}, f, indent=2)
print('[SAVED] results/phase1_accuracy.json')

# 7. BENCHMARK INFERENCE (theo paper Table 6 setup)
print(f'\n[BENCHMARK] Input shape: ({CONFIG["bench_batch"]}, {CONFIG["bench_seq"]}) — paper Table 6')
model.eval().to(DEVICE)
bench_input = torch.randint(0, CONFIG['vocab_size'],
                             (CONFIG['bench_batch'], CONFIG['bench_seq'])).to(DEVICE)

print(f'  Warmup {CONFIG["warmup_runs"]} runs...')
torch.cuda.synchronize()
with torch.no_grad():
    for _ in range(CONFIG['warmup_runs']):
        _ = model(bench_input)
        torch.cuda.synchronize()

print(f'  Benchmarking {CONFIG["bench_runs"]} runs...')
torch.cuda.reset_peak_memory_stats()
times_ms = []
with torch.no_grad():
    for _ in range(CONFIG['bench_runs']):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record(); _ = model(bench_input); e.record()
        torch.cuda.synchronize()
        times_ms.append(s.elapsed_time(e))

times_ms = np.array(times_ms)
mem_peak = torch.cuda.max_memory_allocated() / 1024**2

PAPER_LATENCY = 59.3
PAPER_MEMORY  = 1643.0

print(f'\n{"="*60}')
print(f'  INFERENCE BENCHMARK — Phase 1 (GPU only)')
print(f'{"="*60}')
print(f'  Latency Mean  : {times_ms.mean():>8.2f} ms  ← paper: {PAPER_LATENCY} ms')
print(f'  Latency Std   : {times_ms.std():>8.2f} ms')
print(f'  Latency P50   : {np.percentile(times_ms,50):>8.2f} ms')
print(f'  Latency P95   : {np.percentile(times_ms,95):>8.2f} ms')
print(f'  Latency P99   : {np.percentile(times_ms,99):>8.2f} ms')
print(f'  GPU Mem Peak  : {mem_peak:>8.1f} MB  ← paper: {PAPER_MEMORY} MB')
print(f'{"="*60}')

phase1_results = {
    'pattern'         : 'GPU_only_baseline',
    'latency_mean_ms' : float(times_ms.mean()),
    'latency_std_ms'  : float(times_ms.std()),
    'latency_p50_ms'  : float(np.percentile(times_ms, 50)),
    'latency_p95_ms'  : float(np.percentile(times_ms, 95)),
    'latency_p99_ms'  : float(np.percentile(times_ms, 99)),
    'gpu_mem_peak_mb' : float(mem_peak),
    'accuracy'        : float(acc),
    'f1_score'        : float(f1),
    'bench_runs'      : CONFIG['bench_runs'],
    'input_shape'     : [CONFIG['bench_batch'], CONFIG['bench_seq']],
    'config'          : CONFIG,
    'paper_reference' : {'latency_ms': PAPER_LATENCY, 'gpu_mem_mb': PAPER_MEMORY}
}
with open('results/phase1_results.json', 'w') as f:
    json.dump(phase1_results, f, indent=2)
print('[SAVED] results/phase1_results.json')

# 8. EXPORT ONNX
print('\n[ONNX] Exporting...')
model.eval().cpu()
dummy_cpu = torch.randint(0, CONFIG['vocab_size'],
                           (CONFIG['bench_batch'], CONFIG['bench_seq']))
try:
    torch.onnx.export(
        model, dummy_cpu, 'models/bilstm_sentiment.onnx',
        export_params=True, opset_version=11,
        do_constant_folding=True,
        input_names=['input_ids'], output_names=['logits'],
        dynamic_axes={'input_ids': {0: 'batch'}, 'logits': {0: 'batch'}}
    )
    # Merge thành 1 file
    import onnx
    m = onnx.load('models/bilstm_sentiment.onnx')
    onnx.checker.check_model(m)
    onnx.save_model(m, 'models/bilstm_merged.onnx', save_as_external_data=False)
    size = os.path.getsize('models/bilstm_merged.onnx') / 1024**2
    op_counts = {}
    for node in m.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
    print(f'[OK] models/bilstm_merged.onnx ({size:.1f} MB)')
    print(f'  DAG nodes: {len(m.graph.node)}')
    print('  Top operators (input cho Phase 2):')
    for op, cnt in sorted(op_counts.items(), key=lambda x:-x[1])[:8]:
        print(f'    {op:<25} × {cnt}')
except Exception as e:
    print(f'[WARN] ONNX export: {e}')
    print('  Using bilstm_best.pt for Phase 2 instead')

torch.save(model.state_dict(), 'models/bilstm_best.pt')

# 9. SUMMARY FIGURE
print('\n[PLOT] Generating summary figure...')
fig = plt.figure(figsize=(18, 10))
fig.suptitle('Phase 1 — BiLSTM Baseline (GPU only) | IMDB Sentiment Analysis',
             fontsize=15, fontweight='bold')
gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.4)
eps = [h['epoch'] for h in history]

ax1 = fig.add_subplot(gs[0,0])
ax1.plot(eps,[h['train_loss'] for h in history],'o-',color='#D85A30',lw=2,label='Train')
ax1.plot(eps,[h['val_loss']   for h in history],'s-',color='#185FA5',lw=2,label='Val')
ax1.set_title('Loss',fontweight='bold'); ax1.set_xlabel('Epoch')
ax1.legend(); ax1.grid(alpha=0.3)

ax2 = fig.add_subplot(gs[0,1])
ax2.plot(eps,[h['train_acc']*100 for h in history],'o-',color='#D85A30',lw=2,label='Train')
ax2.plot(eps,[h['val_acc']*100   for h in history],'s-',color='#185FA5',lw=2,label='Val')
ax2.axhline(best_acc*100,color='gray',ls='--',lw=1)
ax2.set_title('Accuracy (%)',fontweight='bold'); ax2.set_xlabel('Epoch')
ax2.set_ylim([40,100]); ax2.legend(); ax2.grid(alpha=0.3)

ax3 = fig.add_subplot(gs[0,2])
ax3.bar(eps,[h['time'] for h in history],color='#1D9E75',alpha=0.8,edgecolor='white')
ax3.set_title('Train Time/Epoch (s)',fontweight='bold'); ax3.set_xlabel('Epoch')
ax3.grid(alpha=0.3,axis='y')

ax4 = fig.add_subplot(gs[0,3])
ax4.hist(times_ms,bins=40,color='#7F77DD',alpha=0.75,edgecolor='white')
ax4.axvline(times_ms.mean(),color='#D85A30',lw=2,label=f'Mean:{times_ms.mean():.2f}ms')
ax4.axvline(np.percentile(times_ms,95),color='#BA7517',lw=2,ls='--',label=f'P95:{np.percentile(times_ms,95):.2f}ms')
ax4.set_title('Latency Dist.',fontweight='bold'); ax4.set_xlabel('ms')
ax4.legend(fontsize=9); ax4.grid(alpha=0.3)

ax5 = fig.add_subplot(gs[1,0])
im = ax5.imshow(cm,cmap='Blues')
ax5.set_xticks([0,1]); ax5.set_yticks([0,1])
ax5.set_xticklabels(['Neg','Pos']); ax5.set_yticklabels(['Neg','Pos'])
ax5.set_xlabel('Predicted'); ax5.set_ylabel('Actual')
ax5.set_title('Confusion Matrix',fontweight='bold')
for i in range(2):
    for j in range(2):
        c = 'white' if cm[i,j]>cm.max()//2 else 'black'
        ax5.text(j,i,f'{cm[i,j]:,}',ha='center',va='center',color=c,fontweight='bold',fontsize=12)

ax6 = fig.add_subplot(gs[1,1])
ax6.plot(fpr,tpr,color='#185FA5',lw=2,label=f'AUC={auc:.3f}')
ax6.plot([0,1],[0,1],'k--',lw=1)
ax6.fill_between(fpr,tpr,alpha=0.1,color='#185FA5')
ax6.set_xlabel('FPR'); ax6.set_ylabel('TPR')
ax6.set_title('ROC Curve',fontweight='bold'); ax6.legend(fontsize=11); ax6.grid(alpha=0.3)

ax7 = fig.add_subplot(gs[1,2])
metrics={'Accuracy':acc,'F1 Score':f1,'AUC-ROC':auc,'Precision':prec,'Recall':rec}
colors=['#185FA5','#1D9E75','#7F77DD','#D85A30','#BA7517']
bars=ax7.bar(metrics.keys(),metrics.values(),color=colors,alpha=0.85,edgecolor='white')
ax7.set_ylim([0,1.15]); ax7.set_title('Classification Metrics',fontweight='bold')
ax7.axhline(0.9,color='gray',ls='--',lw=1,label='90% target')
ax7.legend(fontsize=9); ax7.grid(alpha=0.3,axis='y')
for bar,(_,v) in zip(bars,metrics.items()):
    ax7.text(bar.get_x()+bar.get_width()/2,v+0.01,f'{v:.3f}',ha='center',fontsize=10,fontweight='bold')
ax7.set_xticklabels(metrics.keys(),rotation=15)

ax8 = fig.add_subplot(gs[1,3])
ax8.axis('off')
table_data=[
    ['Accuracy',  f'{acc*100:.2f}%',       '→ Giữ nguyên'],
    ['F1 Score',  f'{f1:.4f}',             '→ Giữ nguyên'],
    ['Latency',   f'{times_ms.mean():.2f}ms', f'→ ~{times_ms.mean()*0.877:.2f}ms'],
    ['GPU Mem',   f'{mem_peak:.0f}MB',     f'→ ~{mem_peak*0.577:.0f}MB'],
    ['Paper Lat', f'{PAPER_LATENCY}ms',    '(RTX 1080Ti)'],
    ['Paper Mem', f'{PAPER_MEMORY:.0f}MB', '(RTX 1080Ti)'],
]
tbl=ax8.table(cellText=table_data,colLabels=['Metric','Phase 1','Phase 2 Target'],
              loc='center',cellLoc='center')
tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1.2,2.0)
for j in range(3):
    tbl[0,j].set_facecolor('#185FA5')
    tbl[0,j].set_text_props(color='white',fontweight='bold')
for i in range(1,len(table_data)+1):
    tbl[i,2].set_facecolor('#E1F5EE')
ax8.set_title('Phase 1 vs Phase 2 Target',fontweight='bold',pad=20)

plt.savefig('results/phase1_summary.png',dpi=150,bbox_inches='tight')
plt.close()
print('[SAVED] results/phase1_summary.png')

print(f'\n{"="*60}')
print('  PHASE 1 COMPLETE')
print(f'{"="*60}')
print(f'  Accuracy         : {acc*100:.2f}%')
print(f'  F1 Score         : {f1:.4f}')
print(f'  Latency Mean     : {times_ms.mean():.2f} ms')
print(f'  GPU Memory Peak  : {mem_peak:.1f} MB')
print(f'  Outputs saved to : results/')
print(f'  Model saved to   : models/')
print(f'{"="*60}')
print('\n→ Run phase2_chrion.py next!')
