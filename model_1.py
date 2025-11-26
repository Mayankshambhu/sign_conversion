# model_refined.py
import os
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm
from collections import Counter

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from torch import amp
import torch.optim as optim

# =======================
# DEVICE CONFIGURATION
# =======================
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print("Device:", DEVICE)
if DEVICE == 'cuda':
    print("GPU:", torch.cuda.get_device_name(torch.cuda.current_device()))

# =======================
# CONFIG
# =======================
BASE_DIR = "ISL_CSLRT_Corpus"
SENTENCE_DIR = os.path.join(BASE_DIR, "Frames_Sentence_Level")
WORD_DIR = os.path.join(BASE_DIR, "Frames_Word_Level")
IMG_SIZE = (128, 128)        # (H, W)
MAX_SEQ_LEN_SENT = 40
MAX_SEQ_LEN_WORD = 10
TEST_SPLIT = 0.2
BATCH_SIZE = 8
EPOCHS = 50
LR = 3e-4
CHECKPOINT_PATH = "dual_mode_sign_model_refined.pth"
PATIENCE = 6
GRAD_CLIP = 5.0
NUM_WORKERS = 0  # Windows safe

# =======================
# HELPERS: load frames
# =======================
def load_frames_from_dir(folder_path, img_size=IMG_SIZE):
    img_files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    frames = []
    for fname in img_files:
        p = os.path.join(folder_path, fname)
        img = cv2.imread(p)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (img_size[1], img_size[0]))
        frames.append(img)
    return np.array(frames, dtype=np.uint8)

def gather_sentence_samples():
    data, labels = [], []
    folders = [d for d in os.listdir(SENTENCE_DIR) if os.path.isdir(os.path.join(SENTENCE_DIR, d))]
    print(f"Found {len(folders)} sentence labels")
    for folder in folders:
        path = os.path.join(SENTENCE_DIR, folder)
        signers = [sf for sf in os.listdir(path) if os.path.isdir(os.path.join(path, sf))]
        for signer in signers:
            signer_path = os.path.join(path, signer)
            frames = load_frames_from_dir(signer_path)
            if frames.shape[0] > 0:
                data.append(frames)
                labels.append(folder)
    print(f"Total sentence samples: {len(data)}")
    return data, labels

def gather_word_samples():
    data, labels = [], []
    folders = [d for d in os.listdir(WORD_DIR) if os.path.isdir(os.path.join(WORD_DIR, d))]
    print(f"Found {len(folders)} word labels")
    for folder in folders:
        path = os.path.join(WORD_DIR, folder)
        frames = load_frames_from_dir(path)
        if frames.shape[0] > 0:
            data.append(frames)
            labels.append(folder)
    print(f"Total word samples: {len(data)}")
    return data, labels

# =======================
# PAD / TRUNCATE helper
# =======================
def pad_or_truncate(frames, target_len, img_size=IMG_SIZE):
    if frames is None or frames.size == 0:
        pad_shape = (target_len, img_size[0], img_size[1], 3)
        return np.zeros(pad_shape, dtype=np.uint8)
    T = frames.shape[0]
    if T >= target_len:
        return frames[:target_len]
    pad_count = target_len - T
    pad_shape = (pad_count, img_size[0], img_size[1], 3)
    pad = np.zeros(pad_shape, dtype=np.uint8)
    return np.concatenate([frames, pad], axis=0)

# =======================
# Load data
# =======================
print("Loading data from disk...")
sent_data_raw, sent_labels_raw = gather_sentence_samples()
word_data_raw, word_labels_raw = gather_word_samples()

# Align to min length as before (safe)
min_len = min(len(sent_data_raw), len(word_data_raw))
if min_len == 0:
    raise RuntimeError("One of sentence/word datasets is empty. Check directory structure.")

sent_data_raw = sent_data_raw[:min_len]
sent_labels_raw = sent_labels_raw[:min_len]
word_data_raw = word_data_raw[:min_len]
word_labels_raw = word_labels_raw[:min_len]

print("Padding/truncating sequences...")
X_sent = [pad_or_truncate(fr, MAX_SEQ_LEN_SENT) for fr in tqdm(sent_data_raw)]
X_word = [pad_or_truncate(fr, MAX_SEQ_LEN_WORD) for fr in tqdm(word_data_raw)]

X_sent = np.stack(X_sent)  # (N, T_sent, H, W, C)
X_word = np.stack(X_word)  # (N, T_word, H, W, C)

# Label encode
sent_encoder = LabelEncoder()
word_encoder = LabelEncoder()
y_sent = sent_encoder.fit_transform(sent_labels_raw)
y_word = word_encoder.fit_transform(word_labels_raw)

np.save("label_classes_sentence.npy", sent_encoder.classes_)
np.save("label_classes_word.npy", word_encoder.classes_)
print(f"Sentence classes: {len(sent_encoder.classes_)}, Word classes: {len(word_encoder.classes_)}")

# Print class counts for diagnosis
print("Sentence label counts:", Counter(y_sent))
print("Word label counts:", Counter(y_word))

# Train/val split (safe)
def safe_split(X, y, test_size=TEST_SPLIT, random_state=42):
    try:
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    except Exception:
        print("Warning: stratify failed (likely small class counts). Using unstratified split.")
        return train_test_split(X, y, test_size=test_size, random_state=random_state)

X_sent_train, X_sent_val, y_sent_train, y_sent_val = safe_split(X_sent, y_sent, test_size=TEST_SPLIT)
X_word_train, X_word_val, y_word_train, y_word_val = safe_split(X_word, y_word, test_size=TEST_SPLIT)

# =======================
# Transforms & Dataset
# =======================
train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.9, 1.0)),
    transforms.RandomRotation(12),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),  # [0,1] float32
])

val_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor()
])

class DualSignDataset(Dataset):
    def __init__(self, sent_array, word_array, sent_labels, word_labels, sent_transform=None, word_transform=None):
        assert len(sent_array) == len(word_array) == len(sent_labels) == len(word_labels)
        self.sent_array = sent_array
        self.word_array = word_array
        self.sent_labels = sent_labels
        self.word_labels = word_labels
        self.sent_transform = sent_transform
        self.word_transform = word_transform

    def __len__(self):
        return len(self.sent_array)

    def __getitem__(self, idx):
        sent_seq = self.sent_array[idx]    # (T, H, W, C) uint8
        word_seq = self.word_array[idx]

        # Apply transforms frame-by-frame (ToTensor normalizes to [0,1])
        sent_t = [self.sent_transform(f) if self.sent_transform else transforms.ToTensor()(f) for f in sent_seq]
        word_t = [self.word_transform(f) if self.word_transform else transforms.ToTensor()(f) for f in word_seq]

        sent_tensor = torch.stack(sent_t, dim=0)   # (T_sent, C, H, W)
        word_tensor = torch.stack(word_t, dim=0)   # (T_word, C, H, W)

        return sent_tensor, word_tensor, torch.tensor(self.sent_labels[idx], dtype=torch.long), torch.tensor(self.word_labels[idx], dtype=torch.long)

def collate_fn(batch):
    sent_batch = torch.stack([b[0] for b in batch], dim=0)  # (B, T, C, H, W)
    word_batch = torch.stack([b[1] for b in batch], dim=0)
    y_sent = torch.stack([b[2] for b in batch], dim=0)
    y_word = torch.stack([b[3] for b in batch], dim=0)
    return sent_batch, word_batch, y_sent, y_word

train_dataset = DualSignDataset(X_sent_train, X_word_train, y_sent_train, y_word_train,
                                sent_transform=train_transform, word_transform=train_transform)
val_dataset = DualSignDataset(X_sent_val, X_word_val, y_sent_val, y_word_val,
                              sent_transform=val_transform, word_transform=val_transform)

# =======================
# Weighted sampler to address class imbalance
# =======================
# Compute per-sample weights based on both sentence & word class frequencies (harmonic mean of inverse freq)
def make_sample_weights(y_sent_arr, y_word_arr):
    # class weights (inverse frequency)
    sent_counts = Counter(y_sent_arr)0
    word_counts = Counter(y_word_arr)
    n = len(y_sent_arr)
    sent_inv = {k: n / (v + 1e-6) for k, v in sent_counts.items()}
    word_inv = {k: n / (v + 1e-6) for k, v in word_counts.items()}
    sample_weights = []
    for s, w in zip(y_sent_arr, y_word_arr):
        # harmonic mean-like combination (to prefer samples rare in either)
        sw = 2.0 / (1.0/sent_inv[s] + 1.0/word_inv[w])
        sample_weights.append(sw)
    return np.array(sample_weights, dtype=np.float32)

sample_weights = make_sample_weights(y_sent_train, y_word_train)
sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=False, sampler=sampler,
                          collate_fn=collate_fn, num_workers=NUM_WORKERS, pin_memory=(DEVICE=='cuda'))
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn,
                        num_workers=NUM_WORKERS, pin_memory=(DEVICE=='cuda'))

# =======================
# MODEL: stronger CNN + LSTM temporal modeling + attention fusion
# =======================
class CNNEncoder(nn.Module):
    def __init__(self, in_ch=3, feat_dim=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, kernel_size=3, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
            nn.Conv2d(96, feat_dim, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))  # output (B, feat_dim, 1, 1)
        )
        self.feat_dim = feat_dim

    def forward(self, x):
        x = self.features(x)    # (B, feat_dim, 1, 1)
        return x.view(x.size(0), -1)  # (B, feat_dim)

class TemporalLSTM(nn.Module):
    def __init__(self, feat_dim=128, hidden_dim=128, num_layers=1, bidirectional=False):
        super().__init__()
        self.lstm = nn.LSTM(input_size=feat_dim, hidden_size=hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=bidirectional)
        self.out_dim = hidden_dim * (2 if bidirectional else 1)

    def forward(self, feat_seq):
        # feat_seq: (B, T, feat_dim)
        out, (h_n, _) = self.lstm(feat_seq)  # out (B, T, hidden)
        # take last timestep
        return out[:, -1, :]  # (B, out_dim)

class DualModel(nn.Module):
    def __init__(self, num_classes_sent, num_classes_word, feat_dim=128, lstm_hidden=128):
        super().__init__()
        # shared CNN extractor instance for parameter sharing (reduces params)
        self.cnn = CNNEncoder(in_ch=3, feat_dim=feat_dim)
        self.sent_lstm = TemporalLSTM(feat_dim=feat_dim, hidden_dim=lstm_hidden)
        self.word_lstm = TemporalLSTM(feat_dim=feat_dim, hidden_dim=lstm_hidden)
        # fusion
        fusion_dim = self.sent_lstm.out_dim + self.word_lstm.out_dim
        self.attn = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim//2),
            nn.ReLU(),
            nn.Linear(fusion_dim//2, 2),
            nn.Softmax(dim=1)
        )
        self.fc = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        # prediction heads
        self.sent_head = nn.Linear(128, num_classes_sent)
        self.word_head = nn.Linear(128, num_classes_word)

    def forward(self, sent, word):
        # sent: (B, T_s, C, H, W); word: (B, T_w, C, H, W)
        B, T_s, C, H, W = sent.shape
        B, T_w, C, H, W = word.shape

        # collapse time for CNN processing
        sent_flat = sent.view(B * T_s, C, H, W)
        word_flat = word.view(B * T_w, C, H, W)
        sent_feats = self.cnn(sent_flat).view(B, T_s, -1)  # (B, T_s, feat_dim)
        word_feats = self.cnn(word_flat).view(B, T_w, -1)  # (B, T_w, feat_dim)

        # temporal encoding
        sent_enc = self.sent_lstm(sent_feats)  # (B, hid)
        word_enc = self.word_lstm(word_feats)  # (B, hid)

        fused = torch.cat([sent_enc, word_enc], dim=1)  # (B, fusion_dim)
        attn_w = self.attn(fused)                       # (B, 2)
        # weighted combine (not strictly necessary but helpful)
        # expand attn to match dims
        # compute a fused representation as weighted sum of encodings (after projecting them the same size)
        # here we simply use fused as input to fc
        x = self.fc(fused)  # (B, 128)
        return self.sent_head(x), self.word_head(x)

# instantiate model
num_classes_sent = len(sent_encoder.classes_)
num_classes_word = len(word_encoder.classes_)
model = DualModel(num_classes_sent=num_classes_sent, num_classes_word=num_classes_word,
                  feat_dim=128, lstm_hidden=128).to(DEVICE)
print(model)

# =======================
# Optimizer, Loss, AMP, Scheduler
# =======================
# class weights (CrossEntropyLoss expects weight per class) using training labels
sent_class_weights = compute_class_weight('balanced', classes=np.unique(y_sent_train), y=y_sent_train)
word_class_weights = compute_class_weight('balanced', classes=np.unique(y_word_train), y=y_word_train)

sent_class_weights_t = torch.tensor(sent_class_weights, dtype=torch.float32).to(DEVICE)
word_class_weights_t = torch.tensor(word_class_weights, dtype=torch.float32).to(DEVICE)

criterion_sent = nn.CrossEntropyLoss(weight=sent_class_weights_t)
criterion_word = nn.CrossEntropyLoss(weight=word_class_weights_t)

optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)
scaler = amp.GradScaler()  # backwards-compatible

# =======================
# TRAIN/VAL LOOPS (with weighted loss, grad clip, early stopping)
# =======================
def compute_accuracy(preds, labels):
    pred_lbls = preds.argmax(dim=1)
    correct = (pred_lbls == labels).sum().item()
    return correct, labels.size(0)

best_val_loss = float('inf')
patience_counter = 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    train_c_sent = 0
    train_c_word = 0
    total = 0

    loop = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Train]", leave=False)
    for sent_batch, word_batch, y_sent_batch, y_word_batch in loop:
        sent_batch = sent_batch.to(DEVICE, non_blocking=True)
        word_batch = word_batch.to(DEVICE, non_blocking=True)
        y_sent_batch = y_sent_batch.to(DEVICE, non_blocking=True)
        y_word_batch = y_word_batch.to(DEVICE, non_blocking=True)

        optimizer.zero_grad()
        with amp.autocast():
            out_sent, out_word = model(sent_batch, word_batch)
            loss_sent = criterion_sent(out_sent, y_sent_batch)
            loss_word = criterion_word(out_word, y_word_batch)
            loss = 0.75 * loss_sent + 0.25 * loss_word

        scaler.scale(loss).backward()
        # gradient clipping
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item() * sent_batch.size(0)
        cs, ns = compute_accuracy(out_sent.detach(), y_sent_batch)
        cw, nw = compute_accuracy(out_word.detach(), y_word_batch)
        train_c_sent += cs
        train_c_word += cw
        total += sent_batch.size(0)

    train_loss = train_loss / total
    train_acc_sent = train_c_sent / total
    train_acc_word = train_c_word / total

    # validation
    model.eval()
    val_loss = 0.0
    val_c_sent = 0
    val_c_word = 0
    vtotal = 0
    with torch.no_grad():
        loop = tqdm(val_loader, desc=f"Epoch {epoch}/{EPOCHS} [Val]  ", leave=False)
        for sent_batch, word_batch, y_sent_batch, y_word_batch in loop:
            sent_batch = sent_batch.to(DEVICE, non_blocking=True)
            word_batch = word_batch.to(DEVICE, non_blocking=True)
            y_sent_batch = y_sent_batch.to(DEVICE, non_blocking=True)
            y_word_batch = y_word_batch.to(DEVICE, non_blocking=True)

            with amp.autocast():
                out_sent, out_word = model(sent_batch, word_batch)
                loss_sent = criterion_sent(out_sent, y_sent_batch)
                loss_word = criterion_word(out_word, y_word_batch)
                loss = 0.75 * loss_sent + 0.25 * loss_word

            val_loss += loss.item() * sent_batch.size(0)
            cs, _ = compute_accuracy(out_sent, y_sent_batch)
            cw, _ = compute_accuracy(out_word, y_word_batch)
            val_c_sent += cs
            val_c_word += cw
            vtotal += sent_batch.size(0)

    val_loss = val_loss / vtotal
    val_acc_sent = val_c_sent / vtotal
    val_acc_word = val_c_word / vtotal

    print(f"Epoch {epoch}/{EPOCHS}  TrainLoss: {train_loss:.4f}  ValLoss: {val_loss:.4f}  "
          f"TrainAccSent: {train_acc_sent:.4f}  ValAccSent: {val_acc_sent:.4f}  "
          f"TrainAccWord: {train_acc_word:.4f}  ValAccWord: {val_acc_word:.4f}")

    # scheduler step based on val_loss
    scheduler.step(val_loss)

    # early stopping / checkpoint
    if val_loss < best_val_loss - 1e-5:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
            'sent_classes': sent_encoder.classes_,
            'word_classes': word_encoder.classes_
        }, CHECKPOINT_PATH)
        print(f"Saved best checkpoint to {CHECKPOINT_PATH}")
    else:
        patience_counter += 1
        print(f"Patience: {patience_counter}/{PATIENCE}")
        if patience_counter >= PATIENCE:
            print("Early stopping triggered.")
            break

print("Training finished.")
