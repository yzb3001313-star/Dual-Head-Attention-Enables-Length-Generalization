"""
V02: 方案四_对偶头分叉（Dual-Head Fork）— 策略C+增强版
========================================================

基于 V01 第一性原理改进：

  V01 关键发现：
    1. 策略C (Gram-Schmidt 正交化 Q) 显著优于 A (-|QK|) 和 B (1/(1+|QK|))
       → 真正的正交操作 (dot product=0) 比启发式"求不相似"更有效
    2. 策略C sin 头极度聚焦: entropy=1.88 vs cos头 3.48, std=0.078 vs 0.017
       → sin 头在"挑选"特定结构位置，而非均匀关注
    3. cos2/sin2 > cos3/sin1 → sin 头有正面作用，但非越多越好
    4. 0% exact match → 3 epoch 严重不足

  V02 四项改进（方向已对，调优规模 + 增强表达）:

    改进1 — 策略C+（Sin 头增强）:
      OLD: Q_s_orth = Q_s - proj_K(Q_s)，用 Q_s_orth 做注意力
      NEW: 上述 + attention 输出也正交化:
        V_s_orth_contrib = out_s - (out_s · K_s_mean) / ||K_s_mean||² · K_s_mean
      → 确保 sin 头输出真正来自与 cos 路径正交的信息空间

    改进2 — 可学习 per-layer 融合权重（取代拼接→o_proj）:
      OLD: concat(cos_out, sin_out) → Linear(D, D)
      NEW: fused = α · cos_proj(cos_out) + (1-α) · sin_proj(sin_out)
           α = sigmoid(learnable_param)，初始 α=0.7（偏 cos）
      → 每层独立学 cos/sin 融合比例

    改进3 — Φ 固定 30°（方案二/三扫描确定的最优融合角）

    改进4 — 训练规模提升:
      add:  20K/3ep → 30K/4ep
      mul:  20K/3ep → 50K/6ep
"""

import math
import random
import os
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ══════════════════════════════════════════════════════════════════
# 全局配置（自包含，可实验覆写）
# ══════════════════════════════════════════════════════════════════

# --- 运算类型 ---
OP = "mul"

# --- 词表（同时包含 + 和 *） ---
PAD_TOKEN, BOS_TOKEN, EOS_TOKEN = "<PAD>", "<BOS>", "<EOS>"
EQ_TOKEN = "="
DIGIT_TOKENS = [str(d) for d in range(10)]
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN]
OPERATOR_TOKENS = ["+", "*", EQ_TOKEN]
VOCAB = SPECIAL_TOKENS + OPERATOR_TOKENS + DIGIT_TOKENS
VOCAB_SIZE = len(VOCAB)

def _build_vocab_map():
    return {tok: i for i, tok in enumerate(VOCAB)}
TOKEN2ID = _build_vocab_map()
ID2TOKEN = {i: tok for tok, i in TOKEN2ID.items()}
PAD_ID, BOS_ID, EOS_ID = TOKEN2ID[PAD_TOKEN], TOKEN2ID[BOS_TOKEN], TOKEN2ID[EOS_TOKEN]

# --- 数据长度 ---
MAX_PAD_LEN = 32
RESULT_PAD_LEN_ADD = MAX_PAD_LEN + 1
RESULT_PAD_LEN_MUL = MAX_PAD_LEN * 2

# --- 模型架构 ---
D_MODEL = 128
N_LAYERS = 3
N_HEADS = 4
D_FF = 512
MAX_SEQ_LEN = 160
DROPOUT = 0.1
K_VIEWS = 4

# --- C1 ---
C1_ENABLE = True
C1_N_PARTITIONS = 4

# --- E1 ---
E1_ENABLE = True
E1_ITERATIONS = 3

# --- Euler ---
PHI = 30  # 最优融合角（方案二/三扫描确定）

# --- 对偶头配置 ---
N_COS = 2
N_SIN = 2
SIN_STRATEGY = "C"  # 策略 C（Gram-Schmidt）为默认，含 V 正交化增强

# --- 训练 ---
TRAIN_SAMPLES = 500_000
VAL_SAMPLES = 2_000
TEST_SAMPLES = 2_000
TRAIN_MIN_DIGITS, TRAIN_MAX_DIGITS = 1, 6
TEST_SEEN_MIN, TEST_SEEN_MAX = 1, 6
TEST_UNSEEN_MIN, TEST_UNSEEN_MAX = 7, 10
BATCH_SIZE = 128
EPOCHS = 8
LR = 3e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05
GRAD_CLIP = 1.0
RANDOM_SHIFT = True


def result_pad_len(op):
    return RESULT_PAD_LEN_ADD if op == "add" else RESULT_PAD_LEN_MUL


# ══════════════════════════════════════════════════════════════════
# 数据生成
# ══════════════════════════════════════════════════════════════════

def number_to_digits(n: int, pad_len: int, reverse: bool = False) -> List[int]:
    s = str(n).zfill(pad_len)
    digits = [int(ch) for ch in s]
    if reverse:
        digits = digits[::-1]
    return digits

def generate_arithmetic_data(n_samples: int, min_digits: int, max_digits: int,
                              pad_len: int = MAX_PAD_LEN, op: str = OP) -> List[Tuple]:
    data = []
    for _ in range(n_samples):
        d1 = random.randint(min_digits, max_digits)
        d2 = random.randint(min_digits, max_digits)
        lo1, hi1 = 10 ** (d1 - 1), 10**d1 - 1
        lo2, hi2 = 10 ** (d2 - 1), 10**d2 - 1
        a = random.randint(lo1, hi1)
        b = random.randint(lo2, hi2)
        result = a + b if op == "add" else a * b
        a_digits = number_to_digits(a, pad_len, reverse=True)
        b_digits = number_to_digits(b, pad_len, reverse=True)
        r_digits = number_to_digits(result, result_pad_len(op), reverse=True)
        data.append((a_digits, b_digits, r_digits))
    return data

def build_sequence(num1_digits, num2_digits, result_digits, op=OP):
    op_id = TOKEN2ID["+" if op == "add" else "*"]
    input_ids = [BOS_ID]
    input_ids.extend(TOKEN2ID[str(d)] for d in num1_digits)
    input_ids.append(op_id)
    input_ids.extend(TOKEN2ID[str(d)] for d in num2_digits)
    input_ids.append(TOKEN2ID[EQ_TOKEN])
    target_ids = [TOKEN2ID[str(d)] for d in result_digits]
    target_ids.append(EOS_ID)
    return input_ids, target_ids

class ArithmeticDataset(Dataset):
    def __init__(self, data, training=False, op=OP):
        self.data = data
        self.training = training
        self.op = op
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        n1d, n2d, rd = self.data[idx]
        input_ids, target_ids = build_sequence(n1d, n2d, rd, op=self.op)
        full_ids = input_ids + target_ids
        input_len = len(input_ids)
        if self.training and RANDOM_SHIFT:
            max_shift = MAX_SEQ_LEN - len(full_ids)
            shift = random.randint(0, max_shift)
            full_ids = [PAD_ID] * shift + full_ids
            input_len += shift
        padded = full_ids + [PAD_ID] * (MAX_SEQ_LEN - len(full_ids))
        labels = [PAD_ID] * (input_len - 1) + target_ids
        labels = labels + [PAD_ID] * (MAX_SEQ_LEN - len(labels))
        return (torch.tensor(padded, dtype=torch.long),
                torch.tensor(labels, dtype=torch.long), input_len)

def collate_fn(batch):
    inputs, labels, lengths = zip(*batch)
    return torch.stack(inputs), torch.stack(labels), torch.tensor(lengths)

def create_dataloaders(op=OP, train_samples=TRAIN_SAMPLES, val_samples=VAL_SAMPLES,
                       test_samples=TEST_SAMPLES, batch_size=BATCH_SIZE, training=True):
    random.seed(42)
    train_data = generate_arithmetic_data(train_samples, TRAIN_MIN_DIGITS, TRAIN_MAX_DIGITS, op=op)
    val_data   = generate_arithmetic_data(val_samples, TEST_SEEN_MIN, TEST_SEEN_MAX, op=op)
    test_seen_data   = generate_arithmetic_data(test_samples, TEST_SEEN_MIN, TEST_SEEN_MAX, op=op)
    test_unseen_data = generate_arithmetic_data(test_samples, TEST_UNSEEN_MIN, TEST_UNSEEN_MAX, op=op)
    loaders = {}
    for name, data, shuffle, is_train in [
        ("train", train_data, True, training),
        ("val", val_data, False, False),
        ("test_seen", test_seen_data, False, False),
        ("test_unseen", test_unseen_data, False, False),
    ]:
        ds = ArithmeticDataset(data, training=is_train, op=op)
        loaders[name] = DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                                   collate_fn=collate_fn, num_workers=0, pin_memory=True)
    return loaders

# ══════════════════════════════════════════════════════════════════
# 基础构件
# ══════════════════════════════════════════════════════════════════

class SegmentEmbedding(nn.Module):
    def __init__(self, n_segments=4, d_model=D_MODEL):
        super().__init__()
        self.embed = nn.Embedding(n_segments, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
    def forward(self, seg_ids):
        return self.embed(seg_ids)

class RelativePositionBias(nn.Module):
    def __init__(self, n_heads=N_HEADS, max_len=MAX_SEQ_LEN):
        super().__init__()
        self.n_heads = n_heads
        num_rel = 2 * max_len - 1
        self.rel_bias = nn.Embedding(num_rel, n_heads)
        nn.init.normal_(self.rel_bias.weight, std=0.02)
    def forward(self, seq_len, device):
        positions = torch.arange(seq_len, device=device)
        rel = positions.unsqueeze(1) - positions.unsqueeze(0) + (seq_len - 1)
        bias = self.rel_bias(rel)
        return bias.permute(2, 0, 1)

def build_segment_attention_mask(seg_ids):
    B, L = seg_ids.shape
    device = seg_ids.device
    positions = torch.arange(L, device=device)
    is_result = seg_ids == 2
    result_causal = (is_result.unsqueeze(2) & is_result.unsqueeze(1) &
                     (positions.unsqueeze(0).unsqueeze(0) > positions.unsqueeze(1).unsqueeze(0)))
    non_result_to_result = ((~is_result).unsqueeze(2) & is_result.unsqueeze(1))
    mask = torch.zeros(B, L, L, device=device)
    mask[result_causal | non_result_to_result] = float('-inf')
    return mask

class OrthogonalEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.half = D_MODEL // 2
        self.embed = nn.Embedding(VOCAB_SIZE, self.half)
    def forward(self, x, num1_mask):
        e = self.embed(x)
        z = torch.zeros_like(e)
        num1 = num1_mask.unsqueeze(-1)
        proj = torch.where(num1, e, z)
        orth = torch.where(num1, z, e)
        return torch.cat([proj, orth], dim=-1)

class OrthogonalFeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(D_MODEL, D_FF), nn.GELU(), nn.Dropout(DROPOUT),
            nn.Linear(D_FF, D_MODEL), nn.Dropout(DROPOUT),
        )
        self.norm = nn.LayerNorm(D_MODEL)
    def forward(self, x):
        return self.norm(self.net(x) + x)

class CrossProductResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce = nn.Linear(D_MODEL, 16)
        self.proj = nn.Linear(256, D_MODEL)
        self.norm = nn.LayerNorm(D_MODEL)
    def forward(self, x, num1_mask, num2_mask):
        B, L, D = x.shape
        n1f = num1_mask.float().unsqueeze(-1)
        n2f = num2_mask.float().unsqueeze(-1)
        n1 = self.reduce((x * n1f).sum(dim=1) / n1f.sum(dim=1).clamp(min=1))
        n2 = self.reduce((x * n2f).sum(dim=1) / n2f.sum(dim=1).clamp(min=1))
        outer = torch.einsum('bi,bj->bij', n1, n2).reshape(B, 256)
        cp = self.proj(outer).unsqueeze(1).expand(-1, L, -1)
        return self.norm(x + cp)

class C1PartitionBlock(nn.Module):
    def __init__(self, d_model=D_MODEL, n_partitions=C1_N_PARTITIONS, phi=PHI):
        super().__init__()
        self.n_partitions = n_partitions
        self.part_dim = d_model // n_partitions
        assert d_model % n_partitions == 0
        self.part_ffns = nn.ModuleList([
            nn.Sequential(nn.Linear(self.part_dim, self.part_dim * 2), nn.GELU(),
                          nn.Linear(self.part_dim * 2, self.part_dim))
            for _ in range(n_partitions)
        ])
        self.norm = nn.LayerNorm(d_model)
        theta = math.radians(phi)
        self.cos_phi = math.cos(theta)
        self.sin_phi = math.sin(theta)
    def forward(self, x):
        parts = torch.chunk(x, self.n_partitions, dim=-1)
        transformed = [ffn(p) for ffn, p in zip(self.part_ffns, parts)]
        catted = torch.cat(transformed, dim=-1)
        out = x * self.cos_phi + catted * self.sin_phi
        return self.norm(out)

def build_ortho_masks(input_ids):
    B, L = input_ids.shape
    positions = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, -1)
    bos_pos = (input_ids == BOS_ID).float().argmax(dim=1)
    plus_char = "+" if OP == "add" else "*"
    plus_id = TOKEN2ID[plus_char]
    eq_id = TOKEN2ID[EQ_TOKEN]
    plus_pos = (input_ids == plus_id).float().argmax(dim=1)
    eq_pos = (input_ids == eq_id).float().argmax(dim=1)
    num1_mask = (positions > bos_pos.unsqueeze(1)) & (positions < plus_pos.unsqueeze(1))
    num2_mask = (positions > plus_pos.unsqueeze(1)) & (positions < eq_pos.unsqueeze(1))
    return num1_mask, num2_mask

def _compute_segment_ids(x):
    B, L = x.shape
    device = x.device
    plus_char = "+" if OP == "add" else "*"
    plus_id = TOKEN2ID[plus_char]
    eq_id = TOKEN2ID[EQ_TOKEN]
    bos_pos = (x == BOS_ID).float().argmax(dim=1)
    plus_pos = (x == plus_id).float().argmax(dim=1)
    eq_pos = (x == eq_id).float().argmax(dim=1)
    positions = torch.arange(L, device=device).unsqueeze(0).expand(B, -1)
    seg_ids = torch.full((B, L), 3, device=device, dtype=torch.long)
    num1_mask = (positions > bos_pos.unsqueeze(1)) & (positions < plus_pos.unsqueeze(1))
    seg_ids[num1_mask] = 0
    num2_mask = (positions > plus_pos.unsqueeze(1)) & (positions < eq_pos.unsqueeze(1))
    seg_ids[num2_mask] = 1
    result_end_mask = (x == EOS_ID) | (x == PAD_ID)
    for b in range(B):
        eq = int(eq_pos[b].item())
        end_candidates = (positions[b] > eq) & result_end_mask[b]
        if end_candidates.any():
            result_end = int(positions[b][end_candidates].min().item())
        else:
            result_end = L
        seg_ids[b, eq + 1:result_end] = 2
    return seg_ids


# ══════════════════════════════════════════════════════════════════
# 核心：DualHeadAttention（对偶头注意力，V02 增强版）
# ══════════════════════════════════════════════════════════════════

class DualHeadAttention(nn.Module):
    """对偶头分叉注意力（V02 增强版）。

    改进（vs V01）:
      1. 策略C+: sin 头不仅正交化 Q，还正交化 attention 输出中的 V 分量
      2. 可学习 per-layer 融合权重 α（取代拼接→o_proj）
    """

    def __init__(self, n_cos=N_COS, n_sin=N_SIN, sin_strategy=SIN_STRATEGY):
        super().__init__()
        self.n_heads = N_HEADS
        self.head_dim = D_MODEL // N_HEADS
        self.n_cos = n_cos
        self.n_sin = n_sin
        assert n_cos + n_sin == N_HEADS, f"n_cos({n_cos}) + n_sin({n_sin}) != N_HEADS({N_HEADS})"
        self.sin_strategy = sin_strategy
        self.scale = self.head_dim ** -0.5
        self.dropout = DROPOUT
        self.n_views = K_VIEWS

        # QKV projections (shared for all heads)
        self.q_proj = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.k_proj = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.v_proj = nn.Linear(D_MODEL, D_MODEL, bias=False)

        # [V02] Dual-path projections (replaces single o_proj)
        self.cos_proj = nn.Linear(self.n_cos * self.head_dim, D_MODEL, bias=False)
        if self.n_sin > 0:
            self.sin_proj = nn.Linear(self.n_sin * self.head_dim, D_MODEL, bias=False)
            self.fusion_logit = nn.Parameter(torch.tensor(0.85))  # sigmoid(0.85) ≈ 0.7

        # L-axis view projections (unchanged)
        self.view_proj = nn.ModuleList([
            nn.Linear(D_MODEL, D_MODEL) for _ in range(self.n_views)
        ])
        self.view_score = nn.Linear(D_MODEL, 1)
        self.norm = nn.LayerNorm(D_MODEL)

        # For attention analysis
        self.last_cos_attn = None
        self.last_sin_attn = None

    def _cos_attention(self, q, k, v, mask):
        """标准 cos 头注意力: softmax(QK^T/√d)."""
        B, H, L, D = q.shape
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if mask is not None:
            scores = scores + mask
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = F.dropout(attn_weights, p=self.dropout, training=self.training)
        if not self.training:
            self.last_cos_attn = attn_weights.detach()
        return torch.matmul(attn_weights, v)

    def _sin_attention_strategy_A(self, q, k, v, mask):
        """策略A: score = -|QK^T/√d| → softmax (远离相似的)."""
        B, H, L, D = q.shape
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = -torch.abs(scores)
        if mask is not None:
            scores = scores + mask
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = F.dropout(attn_weights, p=self.dropout, training=self.training)
        if not self.training:
            self.last_sin_attn = attn_weights.detach()
        return torch.matmul(attn_weights, v)

    def _sin_attention_strategy_B(self, q, k, v, mask):
        """策略B: score = 1/(1 + |QK^T/√d|) → softmax (平滑反比)."""
        B, H, L, D = q.shape
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = 1.0 / (1.0 + torch.abs(scores))
        if mask is not None:
            scores = scores + mask
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = F.dropout(attn_weights, p=self.dropout, training=self.training)
        if not self.training:
            self.last_sin_attn = attn_weights.detach()
        return torch.matmul(attn_weights, v)

    def _sin_attention_strategy_C(self, q, k, v, mask):
        """策略C+ (V02 增强): Gram-Schmidt 正交化 Q + 正交化 V 输出.

        Step 1 (原始 C): Q_s_orth = Q_s - proj_K(Q_s)
           对每个 query 减去其在 key 空间上的投影:
             q_orth_i = q_i - Σ_j (q_i·k_j) / ||k_j||² · k_j

        Step 2: 标准 attention with orthogonal Q
           attn_s = softmax(Q_s_orth · K_s^T / √d)
           out_s = attn_s · V_s

        Step 3 (新增 C+): V 输出正交化
           从 out_s 中减去沿 mean key 方向的分量:
             V_s_orth = out_s - (out_s · K_s_mean) / ||K_s_mean||² · K_s_mean
           确保 sin 头信息与 key 空间真正正交.
        """
        B, H, L, D = q.shape

        # ── Step 1: Q orthogonalization (Gram-Schmidt) ──
        qk = torch.matmul(q, k.transpose(-2, -1))                    # [B, H, L, L]
        k_norms = (k * k).sum(dim=-1, keepdim=True)                  # [B, H, L, 1]
        qk_normed = qk / (k_norms.transpose(-2, -1) + 1e-8)         # [B, H, L, L]
        q_proj = torch.matmul(qk_normed, k)                          # [B, H, L, D]
        q_orth = q - q_proj                                          # [B, H, L, D]

        # ── Step 2: Standard attention with orthogonal Q ──
        scores = torch.matmul(q_orth, k.transpose(-2, -1)) * self.scale
        if mask is not None:
            scores = scores + mask
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = F.dropout(attn_weights, p=self.dropout, training=self.training)
        if not self.training:
            self.last_sin_attn = attn_weights.detach()
        out = torch.matmul(attn_weights, v)                          # [B, H, L, D]

        # ── Step 3: V output orthogonalization (C+) ──
        k_mean = k.mean(dim=-2, keepdim=True)                        # [B, H, 1, D]
        k_mean_norm = (k_mean * k_mean).sum(dim=-1, keepdim=True)    # [B, H, 1, 1]
        proj_factor = (out * k_mean).sum(dim=-1, keepdim=True) / (k_mean_norm + 1e-8)
        out_orth = out - proj_factor * k_mean                        # [B, H, L, D]

        return out_orth

    def _t_axis_attention(self, x, seg_ids, rel_bias):
        """对偶头 T 轴注意力（V02: 分开投影 + 可学习融合权重）. """
        B, L, D = x.shape

        # Project QKV
        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        # Build attention mask
        if seg_ids is not None:
            seg_mask = build_segment_attention_mask(seg_ids).unsqueeze(1)
            mask = seg_mask + rel_bias.unsqueeze(0) if rel_bias is not None else seg_mask
        else:
            mask = rel_bias.unsqueeze(0) if rel_bias is not None else None

        # Split heads: cos vs sin
        q_cos, q_sin = q[:, :self.n_cos], q[:, self.n_cos:]
        k_cos, k_sin = k[:, :self.n_cos], k[:, self.n_cos:]
        v_cos, v_sin = v[:, :self.n_cos], v[:, self.n_cos:]

        mask_cos = mask[:, :self.n_cos] if mask is not None else None
        mask_sin = mask[:, self.n_cos:] if mask is not None else None

        # ── Cos heads: standard attention ──
        cos_out = self._cos_attention(q_cos, k_cos, v_cos, mask_cos)  # [B, n_cos, L, hd]

        # ── Sin heads: strategy-dependent ──
        sin_out = None
        if self.n_sin > 0:
            if self.sin_strategy == "A":
                sin_out = self._sin_attention_strategy_A(q_sin, k_sin, v_sin, mask_sin)
            elif self.sin_strategy == "B":
                sin_out = self._sin_attention_strategy_B(q_sin, k_sin, v_sin, mask_sin)
            elif self.sin_strategy in ("C", "C+"):
                sin_out = self._sin_attention_strategy_C(q_sin, k_sin, v_sin, mask_sin)
            else:
                raise ValueError(f"Unknown sin strategy: {self.sin_strategy}")

        # ── [V02] Dual-path projection + learnable fusion ──
        cos_flat = cos_out.transpose(1, 2).reshape(B, L, self.n_cos * self.head_dim)
        cos_contrib = self.cos_proj(cos_flat)  # [B, L, D]

        if sin_out is not None:
            sin_flat = sin_out.transpose(1, 2).reshape(B, L, self.n_sin * self.head_dim)
            sin_contrib = self.sin_proj(sin_flat)  # [B, L, D]
            alpha = torch.sigmoid(self.fusion_logit)
            out = alpha * cos_contrib + (1 - alpha) * sin_contrib
        else:
            out = cos_contrib

        return out

    def forward(self, x, seg_ids=None, rel_bias=None):
        residual = x
        t_out = self._t_axis_attention(x, seg_ids, rel_bias)
        t_out = self.norm(t_out + residual)

        # L-axis: K orthogonal views (unchanged)
        views = [proj(t_out) for proj in self.view_proj]
        stacked = torch.stack(views, dim=1)
        weights = F.softmax(self.view_score(stacked), dim=1)
        out = (weights * stacked).sum(dim=1)
        return out


# ══════════════════════════════════════════════════════════════════
# DualHeadTransformer（对偶头 Transformer，V02）
# ══════════════════════════════════════════════════════════════════

class DualHeadTransformerLayer(nn.Module):
    def __init__(self, n_cos=N_COS, n_sin=N_SIN, sin_strategy=SIN_STRATEGY):
        super().__init__()
        self.attn = DualHeadAttention(n_cos, n_sin, sin_strategy)
        self.c1 = C1PartitionBlock(D_MODEL, C1_N_PARTITIONS, PHI) if C1_ENABLE else None
        self.ff = OrthogonalFeedForward()

    def forward(self, x, seg_ids=None, rel_bias=None):
        x = self.attn(x, seg_ids=seg_ids, rel_bias=rel_bias)
        if self.c1 is not None:
            x = self.c1(x)
        x = self.ff(x)
        return x


class DualHeadTransformer(nn.Module):
    """对偶头 Transformer（V02 增强版）. """

    def __init__(self, n_cos=N_COS, n_sin=N_SIN, sin_strategy=SIN_STRATEGY):
        super().__init__()
        self.orth_embed = OrthogonalEmbedding()
        self.segment_embed = SegmentEmbedding(4, D_MODEL)
        self.rel_bias = RelativePositionBias(N_HEADS, MAX_SEQ_LEN)

        self.layers = nn.ModuleList([
            DualHeadTransformerLayer(n_cos, n_sin, sin_strategy)
            for _ in range(N_LAYERS)
        ])
        self.cross_product = CrossProductResidual()
        self.head = nn.Linear(D_MODEL, VOCAB_SIZE)

        # E1
        self.e1_enable = E1_ENABLE
        self.e1_iters = E1_ITERATIONS
        theta = math.radians(PHI)
        self.cos_phi = math.cos(theta)
        self.sin_phi = math.sin(theta)

    def forward(self, x, num1_mask, num2_mask):
        emb = self.orth_embed(x, num1_mask)
        seg_ids = _compute_segment_ids(x)
        h = emb + self.segment_embed(seg_ids)
        rel_bias = self.rel_bias(x.size(1), x.device)

        for i, layer in enumerate(self.layers):
            for _ in range(self.e1_iters if self.e1_enable else 1):
                h_new = layer(h, seg_ids=seg_ids, rel_bias=rel_bias)
                h = h * self.cos_phi + h_new * self.sin_phi
            if i == N_LAYERS // 2:
                h = self.cross_product(h, num1_mask, num2_mask)

        return self.head(h)

    def get_fusion_weights(self):
        """Return per-layer cos fusion weight α = sigmoid(fusion_logit)."""
        weights = []
        for layer in self.layers:
            if layer.attn.n_sin > 0:
                weights.append(torch.sigmoid(layer.attn.fusion_logit).item())
            else:
                weights.append(1.0)
        return weights


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ══════════════════════════════════════════════════════════════════
# 训练 & 评估
# ══════════════════════════════════════════════════════════════════

def train_model(model, loaders, epochs, device, lr=LR):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_val_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for inputs, labels, _ in loaders["train"]:
            inputs, labels = inputs.to(device), labels.to(device)
            n1_mask, n2_mask = build_ortho_masks(inputs)
            logits = model(inputs, n1_mask, n2_mask)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), labels.reshape(-1),
                                   ignore_index=PAD_ID)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            total_loss += loss.item() * inputs.size(0)
        train_loss = total_loss / len(loaders["train"].dataset)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, labels, _ in loaders["val"]:
                inputs, labels = inputs.to(device), labels.to(device)
                n1_mask, n2_mask = build_ortho_masks(inputs)
                logits = model(inputs, n1_mask, n2_mask)
                loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), labels.reshape(-1),
                                       ignore_index=PAD_ID)
                val_loss += loss.item() * inputs.size(0)
        val_loss = val_loss / len(loaders["val"].dataset)

        scheduler.step()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
        print(f"  Epoch {epoch+1:2d}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

    return best_val_loss


@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    correct_exact = 0
    correct_digits = 0
    total_digits = 0
    total = 0

    for inputs, labels, lengths in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        B, L = inputs.shape
        eq_pos = (inputs == TOKEN2ID[EQ_TOKEN]).float().argmax(dim=1)
        max_gen = int((L - eq_pos.min().item() - 1))

        generated = inputs.clone()
        for step in range(max_gen):
            n1_mask, n2_mask = build_ortho_masks(generated)
            logits = model(generated, n1_mask, n2_mask)
            for b in range(B):
                pos = eq_pos[b].item() + step
                if pos + 1 < L:
                    pred = logits[b, pos, :].argmax().item()
                    generated[b, pos + 1] = pred

        for b in range(B):
            eq = eq_pos[b].item()
            gen_answer = []
            for pos in range(eq + 1, L):
                tok = generated[b, pos].item()
                if tok == EOS_ID:
                    break
                gen_answer.append(tok)
            gt_answer = []
            for pos in range(eq, L):
                tok = labels[b, pos].item()
                if tok == EOS_ID:
                    break
                if tok == PAD_ID:
                    continue
                gt_answer.append(tok)

            max_len = max(len(gen_answer), len(gt_answer))
            gen_padded = gen_answer + [PAD_ID] * (max_len - len(gen_answer))
            gt_padded = gt_answer + [PAD_ID] * (max_len - len(gt_answer))

            if gen_padded == gt_padded:
                correct_exact += 1
            correct_digits += sum(1 for g, t in zip(gen_padded, gt_padded) if g == t and t != PAD_ID)
            total_digits += sum(1 for t in gt_padded if t != PAD_ID)
            total += 1

    exact = correct_exact / total * 100 if total > 0 else 0
    digit = correct_digits / total_digits * 100 if total_digits > 0 else 0
    return exact, digit


@torch.no_grad()
def evaluate_with_attention(model, loader, device):
    """Run one batch, capture attention weights, return stats."""
    model.eval()
    for layer in model.layers:
        layer.attn.last_cos_attn = None
        layer.attn.last_sin_attn = None

    inputs, labels, _ = next(iter(loader))
    inputs, labels = inputs.to(device), labels.to(device)
    B, L = inputs.shape
    eq_pos = (inputs == TOKEN2ID[EQ_TOKEN]).float().argmax(dim=1)

    generated = inputs.clone()
    eq_pos_val = (inputs == TOKEN2ID[EQ_TOKEN]).float().argmax(dim=1)
    max_gen = int((L - eq_pos_val.min().item() - 1))

    for step in range(max_gen):
        n1_mask, n2_mask = build_ortho_masks(generated)
        logits = model(generated, n1_mask, n2_mask)
        for b in range(B):
            pos = eq_pos_val[b].item() + step
            if pos + 1 < L:
                pred = logits[b, pos, :].argmax().item()
                generated[b, pos + 1] = pred

    stats = {}
    for layer_idx, layer in enumerate(model.layers):
        attn = layer.attn
        n_cos_actual = attn.n_cos
        n_sin_actual = attn.n_sin

        if attn.last_cos_attn is not None:
            w = attn.last_cos_attn
            stats[f"L{layer_idx}_cos"] = {
                "mean": w.mean().item(), "std": w.std().item(),
                "max": w.max().item(), "min": w.min().item(),
                "entropy": (-w * (w + 1e-10).log()).sum(dim=-1).mean().item(),
                "n_heads": n_cos_actual,
            }

        if attn.last_sin_attn is not None:
            w = attn.last_sin_attn
            stats[f"L{layer_idx}_sin"] = {
                "mean": w.mean().item(), "std": w.std().item(),
                "max": w.max().item(), "min": w.min().item(),
                "entropy": (-w * (w + 1e-10).log()).sum(dim=-1).mean().item(),
                "n_heads": n_sin_actual,
            }

    return stats


# ══════════════════════════════════════════════════════════════════
# 实验入口
# ══════════════════════════════════════════════════════════════════

def run_experiment(op, train_samples, epochs, n_cos, n_sin, sin_strategy,
                   desc="", device=None, report_file=None):
    """Run a single experiment and return results dict."""
    global OP, N_COS, N_SIN, SIN_STRATEGY

    old_op, old_cos, old_sin, old_strat = OP, N_COS, N_SIN, SIN_STRATEGY
    OP = op
    N_COS = n_cos
    N_SIN = n_sin
    SIN_STRATEGY = sin_strategy

    header = f"\n{'='*70}\n实验: {desc}\n{'='*70}"
    print(header)
    if report_file:
        report_file.write(header + "\n")

    info = (f"  OP={op}, TRAIN_SAMPLES={train_samples}, EPOCHS={epochs}, "
            f"cos={n_cos}, sin={n_sin}, strategy={sin_strategy}")
    print(info)
    if report_file:
        report_file.write(info + "\n")

    # Create model
    model = DualHeadTransformer(n_cos=n_cos, n_sin=n_sin, sin_strategy=sin_strategy)
    model = model.to(device)
    param_count = count_params(model)
    print(f"  Params: {param_count:,}")
    if report_file:
        report_file.write(f"  Params: {param_count:,}\n")

    # Data loaders
    loaders = create_dataloaders(op=op, train_samples=train_samples,
                                  batch_size=min(BATCH_SIZE, 256))

    # Train
    best_val = train_model(model, loaders, epochs, device)

    # [V02] Log per-layer fusion weights α
    fusion_weights = model.get_fusion_weights()
    fw_line = f"  Per-layer α (cos weight): {[f'{w:.4f}' for w in fusion_weights]}"
    print(fw_line)
    if report_file:
        report_file.write(fw_line + "\n")

    # Evaluate
    seen_exact, seen_digit = evaluate_model(model, loaders["test_seen"], device)
    unseen_exact, unseen_digit = evaluate_model(model, loaders["test_unseen"], device)

    result_line = (f"  Seen: {seen_exact:.1f}% exact, {seen_digit:.1f}% digit  |  "
                   f"Unseen: {unseen_exact:.1f}% exact, {unseen_digit:.1f}% digit  "
                   f"(val_loss={best_val:.4f})")
    print(result_line)
    if report_file:
        report_file.write(result_line + "\n")

    # Attention pattern analysis (use first test_unseen batch)
    attn_model = DualHeadTransformer(n_cos=n_cos, n_sin=n_sin, sin_strategy=sin_strategy)
    attn_model.load_state_dict(model.state_dict())
    attn_model = attn_model.to(device).eval()
    attn_stats = evaluate_with_attention(attn_model, loaders["test_unseen"], device)

    if attn_stats:
        attn_header = "\n  注意力模式统计（unseen 首样本）:"
        print(attn_header)
        if report_file:
            report_file.write(attn_header + "\n")
        for key in sorted(attn_stats.keys()):
            s = attn_stats[key]
            line = (f"    {key}: {s['n_heads']}头, "
                    f"mean={s['mean']:.4f}, std={s['std']:.4f}, "
                    f"entropy={s['entropy']:.4f}")
            print(line)
            if report_file:
                report_file.write(line + "\n")

    # Restore globals
    OP = old_op
    N_COS = old_cos
    N_SIN = old_sin
    SIN_STRATEGY = old_strat

    return {
        "desc": desc, "op": op, "samples": train_samples, "epochs": epochs,
        "cos": n_cos, "sin": n_sin, "strategy": sin_strategy,
        "params": param_count, "val_loss": best_val,
        "seen_exact": seen_exact, "seen_digit": seen_digit,
        "unseen_exact": unseen_exact, "unseen_digit": unseen_digit,
        "fusion_weights": fusion_weights,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print("V02: 方案四_对偶头分叉（Dual-Head Fork）— 策略C+增强版")
    print("=" * 70)

    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "V02_方案四_报告.txt")
    report_file = open(report_path, "w", encoding="utf-8")
    report_file.write("V02: 方案四_对偶头分叉 — 策略C+增强版 实验报告\n")
    report_file.write(f"Device: {device}\n")
    report_file.write("=" * 70 + "\n")

    # ── V01 对比基准 ──
    v01_benchmark = (
        "\nV01 关键数据（对比基准）:\n"
        "  Strategy C (Gram-Schmidt) on mul 20K/3ep, cos2/sin2: Seen digit=74.0%, Unseen digit=28.3% (val_loss=0.6418)\n"
        "  Strategy C sin头注意力: entropy=1.88 vs cos头 3.48, std=0.078 vs 0.017 (极度聚焦!)\n"
        "  Strategy A on mul 20K/3ep: Unseen digit=27.3%\n"
        "  Strategy B on mul 20K/3ep: Unseen digit=26.6%\n"
        "  cos2/sin2 (27.2%) > cos3/sin1 (26.9%)\n"
        "  add 20K/3ep: Seen=66.5%, Unseen=26.2%\n"
        "\nV02 改进点:\n"
        "  1. 策略C+: Q正交化 + V输出正交化 → sin头输出真正正交于key空间\n"
        "  2. 可学习per-layer融合权重α: fused = α*cos + (1-α)*sin, α_init=0.7\n"
        "  3. Φ=30°固定（方案二/三扫描确定的最优融合角）\n"
        "  4. 训练规模提升: add 20K→30K, mul 20K→50K; epoch 3→4/6\n"
    )
    print(v01_benchmark)
    report_file.write(v01_benchmark + "\n")

    all_results = []

    # ── Step 1: Quick sanity (add, small) ──
    print("\n" + ">" * 60)
    print("STEP 1: 快速验证 — OP=add, TRAIN_SAMPLES=10000, EPOCHS=2")
    print("<" * 60)
    r = run_experiment(
        op="add", train_samples=10000, epochs=2,
        n_cos=2, n_sin=2, sin_strategy="C",
        desc="sanity-add-10k-2ep", device=device, report_file=report_file,
    )
    all_results.append(r)

    # ── Step 2: Quick sanity (mul, small) ──
    print("\n" + ">" * 60)
    print("STEP 2: 快速验证 — OP=mul, TRAIN_SAMPLES=10000, EPOCHS=2")
    print("<" * 60)
    r = run_experiment(
        op="mul", train_samples=10000, epochs=2,
        n_cos=2, n_sin=2, sin_strategy="C",
        desc="sanity-mul-10k-2ep", device=device, report_file=report_file,
    )
    all_results.append(r)

    # ── Step 3: Add 30k/4ep (scaled up from V01's 20k/3ep) ──
    print("\n" + ">" * 60)
    print("STEP 3: 加法 — OP=add, TRAIN_SAMPLES=30000, EPOCHS=4")
    print("<" * 60)
    r = run_experiment(
        op="add", train_samples=30000, epochs=4,
        n_cos=2, n_sin=2, sin_strategy="C",
        desc="add-30k-4ep", device=device, report_file=report_file,
    )
    all_results.append(r)

    # ── Step 4: Mul 50k/6ep cos2/sin2 ──
    print("\n" + ">" * 60)
    print("STEP 4: 乘法 cos2/sin2 — OP=mul, TRAIN_SAMPLES=50000, EPOCHS=6")
    print("<" * 60)
    r = run_experiment(
        op="mul", train_samples=50000, epochs=6,
        n_cos=2, n_sin=2, sin_strategy="C",
        desc="mul-50k-6ep-cos2-sin2", device=device, report_file=report_file,
    )
    all_results.append(r)

    # ── Step 5: Mul 50k/6ep cos3/sin1 ──
    print("\n" + ">" * 60)
    print("STEP 5: 乘法 cos3/sin1 — OP=mul, TRAIN_SAMPLES=50000, EPOCHS=6")
    print("<" * 60)
    r = run_experiment(
        op="mul", train_samples=50000, epochs=6,
        n_cos=3, n_sin=1, sin_strategy="C",
        desc="mul-50k-6ep-cos3-sin1", device=device, report_file=report_file,
    )
    all_results.append(r)

    # ── Final Results Table ──
    summary_header = (
        f"\n\n{'='*110}\n"
        f"最终结果汇总 & V01 vs V02 对比\n"
        f"{'='*110}\n"
        f"{'实验':<28} {'OP':<5} {'cos/sin':<8} {'Seen%ex':<8} {'Seen%dig':<8} "
        f"{'Unseen%ex':<9} {'Unseen%dig':<9} {'ValLoss':<8} {'α(per-layer)':<20}\n"
        f"{'-'*110}"
    )
    print(summary_header)
    report_file.write(summary_header + "\n")

    for r in all_results:
        cos_str = f"{r['cos']}/{r['sin']}"
        fw_str = ",".join(f"{w:.3f}" for w in r.get("fusion_weights", []))
        line = (f"{r['desc']:<28} {r['op']:<5} {cos_str:<8} "
                f"{r['seen_exact']:>6.1f}%  {r['seen_digit']:>6.1f}%  "
                f"{r['unseen_exact']:>7.1f}%  {r['unseen_digit']:>7.1f}%  "
                f"{r['val_loss']:<8.4f}  {fw_str:<20}")
        print(line)
        report_file.write(line + "\n")

    # ── V01 vs V02 对比表 ──
    comparison = (
        f"\n\n{'='*80}\n"
        f"V01 vs V02 对比分析\n"
        f"{'='*80}\n"
        f"{'设置':<28} {'V01 Unseen%dig':<16} {'V02 Unseen%dig':<16} {'Δ':<10}\n"
        f"{'-'*80}"
    )
    print(comparison)
    report_file.write(comparison + "\n")

    # Map V01 benchmarks and V02 results for comparison
    comparisons = [
        ("add 20K/3ep → 30K/4ep", "26.2%", None),   # V01 add → will fill
        ("mul 20K/3ep → 50K/6ep cos2/sin2", "28.3%", None),
        ("mul 20K/3ep → 50K/6ep cos3/sin1", "26.9%", None),
    ]

    v02_map = {
        "add-30k-4ep": None, "mul-50k-6ep-cos2-sin2": None, "mul-50k-6ep-cos3-sin1": None,
    }
    for r in all_results:
        if r["desc"] in v02_map:
            v02_map[r["desc"]] = f"{r['unseen_digit']:.1f}%"

    comparisons[0] = ("add 20K/3ep → 30K/4ep", "26.2%", v02_map.get("add-30k-4ep", "N/A"))
    comparisons[1] = ("mul 20K/3ep → 50K/6ep cos2/sin2", "28.3%", v02_map.get("mul-50k-6ep-cos2-sin2", "N/A"))
    comparisons[2] = ("mul 20K/3ep → 50K/6ep cos3/sin1", "26.9%", v02_map.get("mul-50k-6ep-cos3-sin1", "N/A"))

    for label, v01_val, v02_val in comparisons:
        if v02_val and v02_val != "N/A" and v01_val.rstrip("%").replace(".", "").isdigit():
            delta = float(v02_val.rstrip("%")) - float(v01_val.rstrip("%"))
            delta_str = f"{delta:+.1f}pp"
        else:
            delta_str = "--"
        line = f"{label:<28} {v01_val:<16} {(v02_val or '--'):<16} {delta_str:<10}"
        print(line)
        report_file.write(line + "\n")

    report_file.close()
    print(f"\n报告已保存至: {report_path}")


if __name__ == "__main__":
    main()
