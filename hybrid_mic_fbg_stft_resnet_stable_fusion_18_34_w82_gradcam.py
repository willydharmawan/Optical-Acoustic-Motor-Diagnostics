import os
import random
import warnings
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.signal import stft
from skimage.transform import resize
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from torchvision.models import resnet18, resnet34
from tqdm import tqdm

warnings.filterwarnings("ignore")
np.complex = complex

# =====================
# Reproducibility
# =====================
SEED = 42

# =====================
# Training stability
# =====================
DEFAULT_LR = 3e-4
DEFAULT_DROPOUT = 0.5
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 10
EARLY_STOPPING_MIN_DELTA = 1e-3
LR_SCHEDULER_PATIENCE = 4
LR_SCHEDULER_FACTOR = 0.5

# =====================
# Ablation: ResNet depth
# =====================
# Supported depths for this script: 18, 34
MIC_RESNET_DEPTH = 18
FBG_RESNET_DEPTH = 34

# =====================
# Deployment-stable fusion
# =====================
# Feature normalization reduces branch-scale sensitivity during ONNX/TensorRT/FP16 deployment.
USE_FEATURE_NORM = True

# MIC is stronger in your experiments, so use a mild MIC-favored weighting.
# Recommended quick tests: 0.6/0.4, 0.7/0.3, and 0.8/0.2.
MIC_FUSION_WEIGHT = 0.8
FBG_FUSION_WEIGHT = 0.2

# =====================
# Explainability / Grad-CAM
# =====================
ENABLE_GRADCAM = True
GRADCAM_SAMPLES_PER_CLASS = 3

# =====================
# Paths
# =====================
SAVED_PATH = (
    f"hybrid_mic_gradcam_fbg_stft_resnet_stable_fusion_depth_"
    f"{MIC_RESNET_DEPTH}_{FBG_RESNET_DEPTH}_"
    f"w{int(MIC_FUSION_WEIGHT * 10)}{int(FBG_FUSION_WEIGHT * 10)}"
)
LOG_FOLDER = "logs"
FULL_PATH = os.path.join(SAVED_PATH, LOG_FOLDER)
os.makedirs(FULL_PATH, exist_ok=True)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =====================
# CBAM block for FBG branch
# =====================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super().__init__()
        hidden = max(in_planes // ratio, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_planes, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_planes, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        a = self.mlp(self.avg_pool(x))
        m = self.mlp(self.max_pool(x))
        return self.sigmoid(a + m)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x_cat))


class CBAM(nn.Module):
    def __init__(self, channels, ratio=8, kernel_size=3):
        super().__init__()
        self.ca = ChannelAttention(channels, ratio=ratio)
        self.sa = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


class BasicBlockCBAM(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None, use_cbam=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.use_cbam = use_cbam
        self.cbam = CBAM(planes, ratio=16, kernel_size=3) if use_cbam else None

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out, inplace=True)
        out = self.conv2(out)
        out = self.bn2(out)

        if self.use_cbam:
            out = self.cbam(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = F.relu(out, inplace=True)
        return out



class CustomResNetFBG(nn.Module):
    def __init__(self, in_ch=1, cbam_layers=(False, False, True, True), depth=18):
        super().__init__()
        self.in_planes = 64
        self.cbam_layers = cbam_layers
        self.depth = depth
        self.layers_cfg = self._resolve_layers(depth)

        self.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, self.layers_cfg[0], 1, self.cbam_layers[0])
        self.layer2 = self._make_layer(128, self.layers_cfg[1], 2, self.cbam_layers[1])
        self.layer3 = self._make_layer(256, self.layers_cfg[2], 2, self.cbam_layers[2])
        self.layer4 = self._make_layer(512, self.layers_cfg[3], 2, self.cbam_layers[3])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.out_dim = 512

        self._init_weights()

    @staticmethod
    def _resolve_layers(depth):
        if depth == 18:
            return [2, 2, 2, 2]
        if depth == 34:
            return [3, 4, 6, 3]
        raise ValueError(f"Unsupported FBG ResNet depth: {depth}. Use 18 or 34.")

    def _make_layer(self, planes, blocks, stride, use_cbam):
        downsample = None
        if stride != 1 or self.in_planes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

        layers = [BasicBlockCBAM(self.in_planes, planes, stride=stride, downsample=downsample, use_cbam=use_cbam)]
        self.in_planes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlockCBAM(self.in_planes, planes, stride=1, downsample=None, use_cbam=use_cbam))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x


def build_mic_backbone(depth):
    if depth == 18:
        model = resnet18(weights=None)
        out_dim = 512
    elif depth == 34:
        model = resnet34(weights=None)
        out_dim = 512
    else:
        raise ValueError(f"Unsupported MIC ResNet depth: {depth}. Use 18 or 34.")
    model.fc = nn.Identity()
    return model, out_dim



# =====================
# Hybrid model
# =====================

class HybridMicFBGNet(nn.Module):
    def __init__(
        self,
        num_classes=4,
        dropout=0.3,
        mic_depth=MIC_RESNET_DEPTH,
        fbg_depth=FBG_RESNET_DEPTH,
        use_feature_norm=USE_FEATURE_NORM,
        mic_weight=MIC_FUSION_WEIGHT,
        fbg_weight=FBG_FUSION_WEIGHT,
    ):
        super().__init__()

        self.mic_depth = mic_depth
        self.fbg_depth = fbg_depth
        self.use_feature_norm = use_feature_norm
        self.mic_weight = float(mic_weight)
        self.fbg_weight = float(fbg_weight)

        self.mic_branch, mic_out_dim = build_mic_backbone(mic_depth)
        self.fbg_branch = CustomResNetFBG(
            in_ch=1,
            cbam_layers=(False, False, True, True),
            depth=fbg_depth,
        )
        fbg_out_dim = self.fbg_branch.out_dim

        # LayerNorm stabilizes branch feature scale before fusion.
        # This helps reduce numerical sensitivity during ONNX/TensorRT/FP16 deployment.
        self.mic_norm = nn.LayerNorm(mic_out_dim)
        self.fbg_norm = nn.LayerNorm(fbg_out_dim)

        fusion_in_dim = mic_out_dim + fbg_out_dim
        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_in_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x_mic, x_fbg):
        mic_feat = self.mic_branch(x_mic)
        fbg_feat = self.fbg_branch(x_fbg)

        if self.use_feature_norm:
            mic_feat = self.mic_norm(mic_feat)
            fbg_feat = self.fbg_norm(fbg_feat)

        # Modality-aware weighting: MIC is dominant; FBG is complementary.
        mic_feat = self.mic_weight * mic_feat
        fbg_feat = self.fbg_weight * fbg_feat

        fused = torch.cat([mic_feat, fbg_feat], dim=1)
        return self.fusion_head(fused)



# =====================
# Feature extraction
# =====================
def minmax01(a: np.ndarray) -> np.ndarray:
    a_min, a_max = np.min(a), np.max(a)
    if a_max <= a_min:
        return np.zeros_like(a, dtype=np.float32)
    return ((a - a_min) / (a_max - a_min)).astype(np.float32)



def standardize_length(x, target_len=6000, pad_mode="reflect", center=True):
    n = len(x)
    if n == target_len:
        return x
    if n > target_len:
        if center:
            start = (n - target_len) // 2
            return x[start:start + target_len]
        return x[:target_len]
    pad_total = target_len - n
    left = pad_total // 2
    right = pad_total - left
    return np.pad(x, (left, right), mode=pad_mode)



def zscore(x, eps=1e-8):
    mu = np.mean(x)
    sd = np.std(x)
    return (x - mu) / (sd + eps)



def extract_mic_stft(file_path, target_shape=(224, 224), sample_rate=44100, duration_sec=5):
    df = pd.read_csv(file_path)
    audio_data = df.to_numpy().flatten().astype(np.float32)
    audio_data = audio_data[: sample_rate * duration_sec]

    nperseg = 1024
    _, _, Zxx = stft(audio_data, fs=sample_rate, nperseg=nperseg)
    spectrogram = 20 * np.log10(np.abs(Zxx) + 1e-10)
    resized = resize(spectrogram, target_shape, mode="reflect", anti_aliasing=True, preserve_range=True).astype(np.float32)
    resized = minmax01(resized)
    return np.stack([resized] * 3, axis=0)



def extract_fbg_stft(file_path, target_shape=(224, 224), sample_rate=3000, target_len=6000):
    df = pd.read_csv(file_path)

    if "FBG_1" in df.columns:
        signal = df["FBG_1"].to_numpy(dtype=np.float32)
    else:
        signal = df.select_dtypes(include=[np.number]).iloc[:, 0].to_numpy(dtype=np.float32)

    signal = standardize_length(signal, target_len=target_len, pad_mode="reflect", center=True)
    signal = zscore(signal)

    nperseg = 256
    _, _, Zxx = stft(signal, fs=sample_rate, nperseg=nperseg)
    spectrogram = 20 * np.log10(np.abs(Zxx) + 1e-10)
    resized = resize(spectrogram, target_shape, mode="reflect", preserve_range=True).astype(np.float32)
    resized = minmax01(resized)
    return resized[None, ...]


# =====================
# Pairing helpers
# =====================
def recursive_csv_map(root_dir):
    root_dir = Path(root_dir)
    mapping = {}
    if not root_dir.exists():
        return mapping

    for p in root_dir.rglob("*.csv"):
        rel = p.relative_to(root_dir).as_posix()
        mapping[rel] = str(p)
    return mapping



def pair_modal_files(mic_root, fbg_root, label, verbose=True):
    """
    Pair MIC and FBG csv files.

    Matching priority:
    1) same relative path under each class folder
    2) same filename
    3) same numeric index extracted from filename
    4) fallback: sorted order pairing

    The last fallback is important because some datasets use different naming
    conventions between MIC and FBG while still being stored in aligned order.
    """
    import re

    mic_map = recursive_csv_map(mic_root)
    fbg_map = recursive_csv_map(fbg_root)

    pairs = []
    used_fbg = set()

    mic_keys = sorted(mic_map.keys())
    fbg_keys = sorted(fbg_map.keys())

    # 1) exact relative-path match
    common_rel = sorted(set(mic_keys) & set(fbg_keys))
    for rel in common_rel:
        pairs.append((mic_map[rel], fbg_map[rel], label))
        used_fbg.add(rel)

    remaining_mic = [rel for rel in mic_keys if rel not in set(common_rel)]

    # 2) filename match
    if remaining_mic:
        fbg_by_name = {}
        for rel, path in fbg_map.items():
            name = Path(rel).name.lower()
            fbg_by_name.setdefault(name, []).append((rel, path))

        still_unmatched = []
        for rel in remaining_mic:
            name = Path(rel).name.lower()
            candidates = fbg_by_name.get(name, [])
            match = None
            for rel_fbg, path_fbg in candidates:
                if rel_fbg not in used_fbg:
                    match = (rel_fbg, path_fbg)
                    break
            if match is not None:
                used_fbg.add(match[0])
                pairs.append((mic_map[rel], match[1], label))
            else:
                still_unmatched.append(rel)
        remaining_mic = still_unmatched

    # 3) numeric token match from filename
    def extract_num_token(s):
        nums = re.findall(r"\d+", Path(s).stem)
        return nums[-1] if nums else None

    if remaining_mic:
        fbg_by_num = {}
        for rel, path in fbg_map.items():
            if rel in used_fbg:
                continue
            num = extract_num_token(rel)
            if num is not None:
                fbg_by_num.setdefault(num, []).append((rel, path))

        still_unmatched = []
        for rel in remaining_mic:
            num = extract_num_token(rel)
            candidates = fbg_by_num.get(num, []) if num is not None else []
            match = None
            for rel_fbg, path_fbg in candidates:
                if rel_fbg not in used_fbg:
                    match = (rel_fbg, path_fbg)
                    break
            if match is not None:
                used_fbg.add(match[0])
                pairs.append((mic_map[rel], match[1], label))
            else:
                still_unmatched.append(rel)
        remaining_mic = still_unmatched

    # 4) fallback: pair remaining files by sorted order
    if remaining_mic:
        remaining_fbg = sorted([rel for rel in fbg_keys if rel not in used_fbg])
        fallback_count = min(len(remaining_mic), len(remaining_fbg))
        for mic_rel, fbg_rel in zip(sorted(remaining_mic)[:fallback_count], remaining_fbg[:fallback_count]):
            used_fbg.add(fbg_rel)
            pairs.append((mic_map[mic_rel], fbg_map[fbg_rel], label))

    if verbose:
        print(f"MIC root: {mic_root}")
        print(f"FBG root: {fbg_root}")
        print(f"  mic csv: {len(mic_map)} | fbg csv: {len(fbg_map)} | paired: {len(pairs)}")
        if len(pairs) > 0:
            print(f"  example pair: {Path(pairs[0][0]).name}  <->  {Path(pairs[0][1]).name}")

    return pairs


# =====================
# Metrics helpers
# =====================
def compute_multiclass_auc(y_true, y_proba, num_classes):
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba)
    present = np.unique(y_true)
    if len(present) < 2:
        return float("nan")

    y_bin = label_binarize(y_true, classes=list(range(num_classes)))
    cols = present.tolist()
    y_bin = y_bin[:, cols]
    y_proba_sub = y_proba[:, cols]

    try:
        return float(roc_auc_score(y_bin, y_proba_sub, average="macro"))
    except Exception:
        return float("nan")



def compute_multiclass_report(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
    }



def predict_with_ovr_thresholds(y_proba, thresholds):
    y_proba = np.asarray(y_proba)
    thresholds = np.asarray(thresholds).reshape(-1)
    n, _ = y_proba.shape
    y_pred = np.empty(n, dtype=int)
    argmax_pred = np.argmax(y_proba, axis=1)

    for i in range(n):
        candidates = np.where(y_proba[i] >= thresholds)[0]
        if len(candidates) > 0:
            best = candidates[np.argmax(y_proba[i, candidates])]
            y_pred[i] = int(best)
        else:
            y_pred[i] = int(argmax_pred[i])
    return y_pred



def tune_multiclass_thresholds(y_true, y_proba, metric="macro_f1", grid=None, passes=2, init=0.50):
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba)
    _, k = y_proba.shape

    if grid is None:
        grid = np.linspace(0.10, 0.99, 90)

    thresholds = np.full(k, float(init), dtype=float)

    def score_fn(y_t, y_p):
        if metric == "macro_f1":
            return f1_score(y_t, y_p, average="macro")
        if metric == "balanced_acc":
            return balanced_accuracy_score(y_t, y_p)
        raise ValueError("metric must be 'macro_f1' or 'balanced_acc'")

    best_score = -1.0
    best_thresholds = thresholds.copy()

    for _ in range(passes):
        for cls_idx in range(k):
            best_t = thresholds[cls_idx]
            best_s = -1.0
            for t in grid:
                tmp = thresholds.copy()
                tmp[cls_idx] = float(t)
                y_pred_tmp = predict_with_ovr_thresholds(y_proba, tmp)
                s = score_fn(y_true, y_pred_tmp)
                if s > best_s:
                    best_s = s
                    best_t = float(t)
            thresholds[cls_idx] = best_t

        y_pred_now = predict_with_ovr_thresholds(y_proba, thresholds)
        s_now = score_fn(y_true, y_pred_now)
        if s_now > best_score:
            best_score = s_now
            best_thresholds = thresholds.copy()

    return best_thresholds


# =====================
# Plot helpers
# =====================
def plot_learning_curves(metrics_df, out_path, title):
    plt.figure(figsize=(7, 5))
    plt.plot(metrics_df["Epoch"], metrics_df["TrainAcc"], label="Train Accuracy")
    plt.plot(metrics_df["Epoch"], metrics_df["ValAcc"], label="Val Accuracy")
    plt.plot(metrics_df["Epoch"], metrics_df["TrainLoss"], label="Train Loss")
    plt.plot(metrics_df["Epoch"], metrics_df["ValLoss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Score / Loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()



def plot_roc_curves(y_true, y_proba, class_names, out_path, title):
    num_classes = len(class_names)
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba)
    present = np.unique(y_true)

    if len(present) < 2:
        return

    y_bin = label_binarize(y_true, classes=list(range(num_classes)))

    plt.figure(figsize=(7, 6))
    for c in present:
        fpr, tpr, _ = roc_curve(y_bin[:, c], y_proba[:, c])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{class_names[c]} (AUC={roc_auc:.3f})")

    fpr_micro, tpr_micro, _ = roc_curve(y_bin.ravel(), y_proba.ravel())
    auc_micro = auc(fpr_micro, tpr_micro)
    plt.plot(fpr_micro, tpr_micro, linestyle="--", label=f"micro-average (AUC={auc_micro:.3f})")
    plt.plot([0, 1], [0, 1], linestyle=":")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()



def plot_confusion(y_true, y_pred, class_names, out_path, title):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# =====================
# Dataset loading
# =====================
def load_or_build_dataset(paired_samples, cache_path):
    if os.path.exists(cache_path):
        with h5py.File(cache_path, "r") as hf:
            x_mic = hf["x_mic"][:]
            x_fbg = hf["x_fbg"][:]
            y = hf["labels"][:]
        print(f"Loaded cached dataset: {cache_path}")
        return x_mic, x_fbg, y

    mic_feats, fbg_feats, labels = [], [], []
    for mic_path, fbg_path, label in tqdm(paired_samples, desc="Extracting paired STFT features"):
        try:
            mic = extract_mic_stft(mic_path)
            fbg = extract_fbg_stft(fbg_path)
            if np.isnan(mic).any() or np.isnan(fbg).any():
                continue
            mic_feats.append(mic)
            fbg_feats.append(fbg)
            labels.append(label)
        except Exception as e:
            print(f"Skip pair due to error:\n  MIC: {mic_path}\n  FBG: {fbg_path}\n  ERROR: {e}")
            continue

    x_mic = np.asarray(mic_feats, dtype=np.float32)
    x_fbg = np.asarray(fbg_feats, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)

    with h5py.File(cache_path, "w") as hf:
        hf.create_dataset("x_mic", data=x_mic)
        hf.create_dataset("x_fbg", data=x_fbg)
        hf.create_dataset("labels", data=y)

    print(f"Saved dataset cache: {cache_path}")
    return x_mic, x_fbg, y



# =====================
# Explainability helpers: Grad-CAM for MIC and FBG branches
# =====================
class BranchGradCAM:
    """
    Grad-CAM helper for one branch of the hybrid model.

    branch_name:
      - "mic": explain MIC branch contribution
      - "fbg": explain FBG branch contribution
    target_layer:
      - model.mic_branch.layer4[-1] or model.fbg_branch.layer4[-1]
    """
    def __init__(self, model, target_layer, branch_name="mic"):
        self.model = model
        self.target_layer = target_layer
        self.branch_name = branch_name
        self.activations = None
        self.gradients = None
        self.handles = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out):
            self.activations = out.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.handles.append(self.target_layer.register_forward_hook(forward_hook))
        self.handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def __call__(self, x_mic, x_fbg, target_class=None):
        self.model.zero_grad(set_to_none=True)

        logits = self.model(x_mic, x_fbg)
        probs = torch.softmax(logits, dim=1)

        if target_class is None:
            target_class = int(torch.argmax(probs, dim=1).item())

        score = logits[:, target_class].sum()
        score.backward(retain_graph=True)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam_min = cam.amin(dim=(2, 3), keepdim=True)
        cam_max = cam.amax(dim=(2, 3), keepdim=True)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam.detach(), int(target_class), probs.detach()


def _to_2d_base_image(x_np):
    arr = np.asarray(x_np)
    if arr.ndim == 3:
        if arr.shape[0] == 1:
            return arr[0]
        return np.mean(arr, axis=0)
    if arr.ndim == 2:
        return arr
    raise ValueError(f"Unsupported image shape for Grad-CAM base: {arr.shape}")


def save_gradcam_overlay(base_2d, cam_2d, out_path, title="", alpha=0.45):
    base_2d = np.asarray(base_2d, dtype=np.float32)
    cam_2d = np.asarray(cam_2d, dtype=np.float32)

    bmin, bmax = float(np.min(base_2d)), float(np.max(base_2d))
    if bmax > bmin:
        base_2d = (base_2d - bmin) / (bmax - bmin)
    else:
        base_2d = np.zeros_like(base_2d, dtype=np.float32)

    if cam_2d.shape != base_2d.shape:
        cam_2d = resize(
            cam_2d,
            base_2d.shape,
            mode="reflect",
            anti_aliasing=True,
            preserve_range=True,
        ).astype(np.float32)

    cmin, cmax = float(np.min(cam_2d)), float(np.max(cam_2d))
    if cmax > cmin:
        cam_2d = (cam_2d - cmin) / (cmax - cmin)
    else:
        cam_2d = np.zeros_like(cam_2d, dtype=np.float32)

    plt.figure(figsize=(6, 5))
    plt.imshow(base_2d, cmap="gray", aspect="auto")
    plt.imshow(cam_2d, cmap="jet", alpha=alpha, aspect="auto")
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def pick_gradcam_indices(y, samples_per_class=3, seed=42):
    rng = np.random.RandomState(seed)
    y = np.asarray(y).astype(int)
    selected = []

    for cls in sorted(np.unique(y)):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        selected.extend(idx[:samples_per_class].tolist())

    return selected


def run_gradcam_on_samples(
    model,
    x_mic,
    x_fbg,
    y,
    class_names,
    out_dir,
    device,
    samples_per_class=3,
):
    """
    Generates MIC and FBG Grad-CAM overlays for selected test samples.

    Output:
      out_dir/gradcam/mic/*.png
      out_dir/gradcam/fbg/*.png
      out_dir/gradcam/gradcam_index.csv
    """
    if not ENABLE_GRADCAM:
        return

    gradcam_dir = os.path.join(out_dir, "gradcam")
    mic_dir = os.path.join(gradcam_dir, "mic")
    fbg_dir = os.path.join(gradcam_dir, "fbg")
    os.makedirs(mic_dir, exist_ok=True)
    os.makedirs(fbg_dir, exist_ok=True)

    model.eval()
    model.to(device)

    mic_target_layer = model.mic_branch.layer4[-1]
    fbg_target_layer = model.fbg_branch.layer4[-1]

    mic_cam = BranchGradCAM(model, mic_target_layer, branch_name="mic")
    fbg_cam = BranchGradCAM(model, fbg_target_layer, branch_name="fbg")

    selected_idx = pick_gradcam_indices(y, samples_per_class=samples_per_class, seed=SEED)
    rows = []

    for idx in selected_idx:
        mic_np = x_mic[idx]
        fbg_np = x_fbg[idx]
        true_cls = int(y[idx])

        xmic_t = torch.tensor(mic_np[None, ...], dtype=torch.float32, device=device)
        xfbg_t = torch.tensor(fbg_np[None, ...], dtype=torch.float32, device=device)

        cam_mic, pred_cls, probs = mic_cam(xmic_t, xfbg_t, target_class=None)
        cam_mic_2d = cam_mic[0, 0].detach().cpu().numpy()
        prob_pred = float(probs[0, pred_cls].detach().cpu().item())

        mic_base = _to_2d_base_image(mic_np)
        mic_out = os.path.join(
            mic_dir,
            f"idx{idx:04d}_true-{class_names[true_cls]}_pred-{class_names[pred_cls]}_mic.png"
        )
        save_gradcam_overlay(
            mic_base,
            cam_mic_2d,
            mic_out,
            title=f"MIC Grad-CAM | True: {class_names[true_cls]} | Pred: {class_names[pred_cls]}",
        )

        model.zero_grad(set_to_none=True)

        cam_fbg, _, _ = fbg_cam(xmic_t, xfbg_t, target_class=pred_cls)
        cam_fbg_2d = cam_fbg[0, 0].detach().cpu().numpy()

        fbg_base = _to_2d_base_image(fbg_np)
        fbg_out = os.path.join(
            fbg_dir,
            f"idx{idx:04d}_true-{class_names[true_cls]}_pred-{class_names[pred_cls]}_fbg.png"
        )
        save_gradcam_overlay(
            fbg_base,
            cam_fbg_2d,
            fbg_out,
            title=f"FBG Grad-CAM | True: {class_names[true_cls]} | Pred: {class_names[pred_cls]}",
        )

        rows.append({
            "sample_index": int(idx),
            "true_class": class_names[true_cls],
            "pred_class": class_names[pred_cls],
            "pred_probability": prob_pred,
            "mic_gradcam_path": mic_out,
            "fbg_gradcam_path": fbg_out,
        })

        model.zero_grad(set_to_none=True)

    mic_cam.remove()
    fbg_cam.remove()

    pd.DataFrame(rows).to_csv(os.path.join(gradcam_dir, "gradcam_index.csv"), index=False)
    print(f"[OK] Grad-CAM results saved to: {gradcam_dir}")


# =====================
# Train / Eval
# =====================
def make_weighted_sampler(y_tr):
    class_counts = np.bincount(y_tr)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[y_tr]
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


def save_training_summary(out_path, best_epoch, best_val_acc, best_val_loss, stop_epoch, note=""):
    pd.DataFrame([{
        "best_epoch": int(best_epoch),
        "best_val_acc": float(best_val_acc),
        "best_val_loss": float(best_val_loss),
        "stop_epoch": int(stop_epoch),
        "note": note,
    }]).to_csv(out_path, index=False)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    preds, targets = [], []

    for x_mic, x_fbg, yb in loader:
        x_mic = x_mic.to(device)
        x_fbg = x_fbg.to(device)
        yb = yb.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x_mic, x_fbg)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        pred = torch.argmax(logits, dim=1)
        preds.extend(pred.detach().cpu().numpy().tolist())
        targets.extend(yb.detach().cpu().numpy().tolist())

    avg_loss = total_loss / max(len(loader), 1)
    train_acc = accuracy_score(targets, preds)
    return avg_loss, train_acc



def evaluate_model(model, loader, criterion, device, num_classes):
    model.eval()
    preds, targets, proba_all = [], [], []
    total_loss = 0.0

    with torch.no_grad():
        for x_mic, x_fbg, yb in loader:
            x_mic = x_mic.to(device)
            x_fbg = x_fbg.to(device)
            yb = yb.to(device)

            logits = model(x_mic, x_fbg)
            loss = criterion(logits, yb)
            probs = torch.softmax(logits, dim=1)
            pred = torch.argmax(probs, dim=1)

            total_loss += float(loss.item())
            proba_all.append(probs.cpu().numpy())
            preds.extend(pred.cpu().numpy().tolist())
            targets.extend(yb.cpu().numpy().tolist())

    proba_all = np.concatenate(proba_all, axis=0)
    targets_np = np.array(targets)
    preds_np = np.array(preds)

    acc = accuracy_score(targets_np, preds_np)
    auc_macro = compute_multiclass_auc(targets_np, proba_all, num_classes=num_classes)
    macro_f1 = f1_score(targets_np, preds_np, average="macro")
    bal_acc = balanced_accuracy_score(targets_np, preds_np)
    avg_loss = total_loss / max(len(loader), 1)
    return targets_np, preds_np, proba_all, acc, auc_macro, macro_f1, bal_acc, avg_loss



def cross_validate_trainval(
    x_mic_trainval,
    x_fbg_trainval,
    y_trainval,
    k_folds=10,
    batch_size=16,
    epochs=50,
    lr=DEFAULT_LR,
    class_names=None,
    threshold_metric="macro_f1",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=SEED)

    if class_names is None:
        class_names = ["Brush", "High Noise", "Vibra", "OK"]
    num_classes = len(class_names)

    cv_dir = os.path.join(FULL_PATH, "cv_trainval")
    os.makedirs(cv_dir, exist_ok=True)

    best_acc_list, best_auc_list = [], []
    best_thr_macro_f1_list, best_thr_balacc_list = [], []

    for fold, (train_idx, val_idx) in enumerate(skf.split(x_mic_trainval, y_trainval), start=1):
        fold_dir = os.path.join(cv_dir, f"fold{fold}")
        os.makedirs(fold_dir, exist_ok=True)

        x_mic_tr, x_mic_va = x_mic_trainval[train_idx], x_mic_trainval[val_idx]
        x_fbg_tr, x_fbg_va = x_fbg_trainval[train_idx], x_fbg_trainval[val_idx]
        y_tr, y_va = y_trainval[train_idx], y_trainval[val_idx]

        train_ds = TensorDataset(
            torch.tensor(x_mic_tr, dtype=torch.float32),
            torch.tensor(x_fbg_tr, dtype=torch.float32),
            torch.tensor(y_tr, dtype=torch.long),
        )
        val_ds = TensorDataset(
            torch.tensor(x_mic_va, dtype=torch.float32),
            torch.tensor(x_fbg_va, dtype=torch.float32),
            torch.tensor(y_va, dtype=torch.long),
        )

        sampler = make_weighted_sampler(y_tr)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        model = HybridMicFBGNet(num_classes=num_classes, dropout=DEFAULT_DROPOUT, mic_depth=MIC_RESNET_DEPTH, fbg_depth=FBG_RESNET_DEPTH).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=LR_SCHEDULER_FACTOR,
            patience=LR_SCHEDULER_PATIENCE,
        )

        metrics_log = []
        best_acc = -1.0
        best_val_loss = float("inf")
        best_epoch = 0
        best_targets = best_preds = best_proba = None
        best_model_path = os.path.join(fold_dir, "hybrid_best.pt")
        epochs_no_improve = 0
        stop_epoch = epochs

        for epoch in range(epochs):
            current_epoch = epoch + 1
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_targets, val_preds, val_proba, val_acc, val_auc, val_macro_f1, val_bal_acc, val_loss = evaluate_model(
                model, val_loader, criterion, device, num_classes
            )

            current_lr = optimizer.param_groups[0]["lr"]
            metrics_log.append([
                current_epoch, train_loss, train_acc, val_loss, val_acc, val_auc, val_macro_f1, val_bal_acc, current_lr
            ])
            print(
                f"Fold {fold} | Epoch {current_epoch}/{epochs} "
                f"- LR: {current_lr:.6f} "
                f"- TrainLoss: {train_loss:.4f} - TrainAcc: {train_acc:.4f} "
                f"- ValLoss: {val_loss:.4f} - ValAcc: {val_acc:.4f} - ValAUC: {val_auc:.4f} "
                f"- ValF1(macro): {val_macro_f1:.4f} - ValBalAcc: {val_bal_acc:.4f}"
            )

            scheduler.step(val_loss)

            improved_loss = val_loss < (best_val_loss - EARLY_STOPPING_MIN_DELTA)
            same_loss = abs(val_loss - best_val_loss) <= EARLY_STOPPING_MIN_DELTA
            improved_acc = val_acc > best_acc

            if improved_loss or (same_loss and improved_acc):
                best_acc = val_acc
                best_val_loss = val_loss
                best_epoch = current_epoch
                best_targets, best_preds, best_proba = val_targets, val_preds, val_proba
                torch.save(model.state_dict(), best_model_path)
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
                stop_epoch = current_epoch
                print(f"Early stopping on fold {fold} at epoch {current_epoch}.")
                break

        metrics_df = pd.DataFrame(
            metrics_log,
            columns=["Epoch", "TrainLoss", "TrainAcc", "ValLoss", "ValAcc", "ValAUC", "ValMacroF1", "ValBalAcc", "LR"],
        )
        metrics_df.to_csv(os.path.join(fold_dir, "metrics.csv"), index=False)
        plot_learning_curves(metrics_df, os.path.join(fold_dir, "learning_curves.png"), f"Hybrid CV Fold {fold}")
        plot_confusion(best_targets, best_preds, class_names, os.path.join(fold_dir, "conf_matrix.png"), f"Hybrid CV Fold {fold} Confusion Matrix")
        plot_roc_curves(best_targets, best_proba, class_names, os.path.join(fold_dir, "roc.png"), f"Hybrid CV Fold {fold} ROC")
        save_training_summary(
            os.path.join(fold_dir, "training_summary.csv"),
            best_epoch=best_epoch,
            best_val_acc=best_acc,
            best_val_loss=best_val_loss,
            stop_epoch=stop_epoch,
            note="best model selected by val_loss, tie-broken by val_acc",
        )

        thresholds_fold = tune_multiclass_thresholds(
            y_true=best_targets,
            y_proba=best_proba,
            metric=threshold_metric,
            grid=np.linspace(0.10, 0.99, 90),
            passes=2,
            init=0.50,
        )
        preds_thr = predict_with_ovr_thresholds(best_proba, thresholds_fold)
        rep_thr = compute_multiclass_report(best_targets, preds_thr)

        pd.DataFrame({"class": class_names, "threshold": thresholds_fold}).to_csv(
            os.path.join(fold_dir, f"tuned_thresholds_{threshold_metric}.csv"), index=False
        )

        best_acc_list.append(best_acc)
        best_auc_list.append(compute_multiclass_auc(best_targets, best_proba, num_classes))
        best_thr_macro_f1_list.append(rep_thr["macro_f1"])
        best_thr_balacc_list.append(rep_thr["balanced_acc"])

    summary = {
        "best_acc_mean": float(np.mean(best_acc_list)),
        "best_acc_std": float(np.std(best_acc_list)),
        "best_auc_mean": float(np.nanmean(best_auc_list)),
        "best_auc_std": float(np.nanstd(best_auc_list)),
        f"thr_{threshold_metric}_macro_f1_mean": float(np.mean(best_thr_macro_f1_list)),
        f"thr_{threshold_metric}_macro_f1_std": float(np.std(best_thr_macro_f1_list)),
        f"thr_{threshold_metric}_bal_acc_mean": float(np.mean(best_thr_balacc_list)),
        f"thr_{threshold_metric}_bal_acc_std": float(np.std(best_thr_balacc_list)),
    }
    pd.DataFrame([summary]).to_csv(os.path.join(cv_dir, "cv_summary.csv"), index=False)
    print("\n=== Hybrid CV Summary ===")
    print(summary)
    return summary


def train_final_and_test(
    x_mic_trainval,
    x_fbg_trainval,
    y_trainval,
    x_mic_test,
    x_fbg_test,
    y_test,
    batch_size=16,
    epochs=50,
    lr=DEFAULT_LR,
    final_val_fraction=0.10,
    class_names=None,
    threshold_metric="macro_f1",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if class_names is None:
        class_names = ["Brush", "High Noise", "Vibra", "OK"]
    num_classes = len(class_names)

    final_dir = os.path.join(FULL_PATH, "final_trainval_test")
    os.makedirs(final_dir, exist_ok=True)

    idx_all = np.arange(len(y_trainval))
    idx_tr, idx_va = train_test_split(idx_all, test_size=final_val_fraction, random_state=SEED, stratify=y_trainval)

    train_ds = TensorDataset(
        torch.tensor(x_mic_trainval[idx_tr], dtype=torch.float32),
        torch.tensor(x_fbg_trainval[idx_tr], dtype=torch.float32),
        torch.tensor(y_trainval[idx_tr], dtype=torch.long),
    )
    val_ds = TensorDataset(
        torch.tensor(x_mic_trainval[idx_va], dtype=torch.float32),
        torch.tensor(x_fbg_trainval[idx_va], dtype=torch.float32),
        torch.tensor(y_trainval[idx_va], dtype=torch.long),
    )
    test_ds = TensorDataset(
        torch.tensor(x_mic_test, dtype=torch.float32),
        torch.tensor(x_fbg_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=make_weighted_sampler(y_trainval[idx_tr]))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = HybridMicFBGNet(num_classes=num_classes, dropout=DEFAULT_DROPOUT, mic_depth=MIC_RESNET_DEPTH, fbg_depth=FBG_RESNET_DEPTH).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=LR_SCHEDULER_FACTOR,
        patience=LR_SCHEDULER_PATIENCE,
    )

    metrics_log = []
    best_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_model_path = os.path.join(final_dir, "hybrid_best.pt")
    epochs_no_improve = 0
    stop_epoch = epochs

    for epoch in range(epochs):
        current_epoch = epoch + 1
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_targets, val_preds, val_proba, val_acc, val_auc, val_macro_f1, val_bal_acc, val_loss = evaluate_model(
            model, val_loader, criterion, device, num_classes
        )

        current_lr = optimizer.param_groups[0]["lr"]
        metrics_log.append([current_epoch, train_loss, train_acc, val_loss, val_acc, val_auc, val_macro_f1, val_bal_acc, current_lr])
        print(
            f"[FINAL TRAIN] Epoch {current_epoch}/{epochs} "
            f"- LR: {current_lr:.6f} "
            f"- TrainLoss: {train_loss:.4f} - TrainAcc: {train_acc:.4f} "
            f"- ValLoss: {val_loss:.4f} - ValAcc: {val_acc:.4f} - ValAUC: {val_auc:.4f} "
            f"- ValF1(macro): {val_macro_f1:.4f} - ValBalAcc: {val_bal_acc:.4f}"
        )

        scheduler.step(val_loss)

        improved_loss = val_loss < (best_val_loss - EARLY_STOPPING_MIN_DELTA)
        same_loss = abs(val_loss - best_val_loss) <= EARLY_STOPPING_MIN_DELTA
        improved_acc = val_acc > best_acc

        if improved_loss or (same_loss and improved_acc):
            best_acc = val_acc
            best_val_loss = val_loss
            best_epoch = current_epoch
            torch.save(model.state_dict(), best_model_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
            stop_epoch = current_epoch
            print(f"Early stopping in final training at epoch {current_epoch}.")
            break

    metrics_df = pd.DataFrame(
        metrics_log,
        columns=["Epoch", "TrainLoss", "TrainAcc", "ValLoss", "ValAcc", "ValAUC", "ValMacroF1", "ValBalAcc", "LR"],
    )
    metrics_df.to_csv(os.path.join(final_dir, "final_train_metrics.csv"), index=False)
    plot_learning_curves(metrics_df, os.path.join(final_dir, "final_learning_curves.png"), "Hybrid Final Training")
    save_training_summary(
        os.path.join(final_dir, "training_summary.csv"),
        best_epoch=best_epoch,
        best_val_acc=best_acc,
        best_val_loss=best_val_loss,
        stop_epoch=stop_epoch,
        note="best model selected by val_loss, tie-broken by val_acc",
    )

    best_model = HybridMicFBGNet(num_classes=num_classes, dropout=DEFAULT_DROPOUT, mic_depth=MIC_RESNET_DEPTH, fbg_depth=FBG_RESNET_DEPTH).to(device)
    best_model.load_state_dict(torch.load(best_model_path, map_location=device))
    best_model.eval()

    val_targets, val_preds, val_proba, val_acc, val_auc, val_macro_f1, val_bal_acc, val_loss = evaluate_model(
        best_model, val_loader, criterion, device, num_classes
    )
    test_targets, test_preds, test_proba, test_acc, test_auc, test_macro_f1, test_bal_acc, test_loss = evaluate_model(
        best_model, test_loader, criterion, device, num_classes
    )

    thresholds = tune_multiclass_thresholds(
        y_true=val_targets,
        y_proba=val_proba,
        metric=threshold_metric,
        grid=np.linspace(0.10, 0.99, 90),
        passes=2,
        init=0.50,
    )
    pd.DataFrame({"class": class_names, "threshold": thresholds}).to_csv(
        os.path.join(final_dir, f"tuned_thresholds_{threshold_metric}.csv"), index=False
    )

    test_preds_thr = predict_with_ovr_thresholds(test_proba, thresholds)
    test_report_base = compute_multiclass_report(test_targets, test_preds)
    test_report_thr = compute_multiclass_report(test_targets, test_preds_thr)

    pd.DataFrame([
        {
            "split": "test",
            "mode": "baseline_argmax",
            **test_report_base,
            "auc_macro_ovr": float(test_auc),
            "loss": float(test_loss),
        },
        {
            "split": "test",
            "mode": f"thresholded_{threshold_metric}",
            **test_report_thr,
            "auc_macro_ovr": float(test_auc),
            "loss": float(test_loss),
        },
    ]).to_csv(os.path.join(final_dir, f"test_baseline_vs_thresholded_{threshold_metric}.csv"), index=False)

    plot_confusion(
        test_targets,
        test_preds,
        class_names,
        os.path.join(final_dir, "test_conf_matrix.png"),
        f"Hybrid Test CM (Baseline) Acc={test_report_base['accuracy']:.2%}, MacroF1={test_report_base['macro_f1']:.3f}, BalAcc={test_report_base['balanced_acc']:.3f}, AUC={test_auc:.4f}",
    )
    plot_confusion(
        test_targets,
        test_preds_thr,
        class_names,
        os.path.join(final_dir, f"test_conf_matrix_thresholded_{threshold_metric}.png"),
        f"Hybrid Test CM (Thresholded-{threshold_metric}) Acc={test_report_thr['accuracy']:.2%}, MacroF1={test_report_thr['macro_f1']:.3f}, BalAcc={test_report_thr['balanced_acc']:.3f}, AUC={test_auc:.4f}",
    )
    plot_roc_curves(test_targets, test_proba, class_names, os.path.join(final_dir, "test_roc.png"), "Hybrid TEST ROC")

    with open(os.path.join(final_dir, "test_classification_report_baseline.txt"), "w") as f:
        f.write(classification_report(test_targets, test_preds, target_names=class_names, digits=4))
    with open(os.path.join(final_dir, f"test_classification_report_thresholded_{threshold_metric}.txt"), "w") as f:
        f.write(classification_report(test_targets, test_preds_thr, target_names=class_names, digits=4))

    print("\n=== FINAL TEST RESULTS (Hybrid) ===")
    print(
        f"Baseline  | Acc={test_report_base['accuracy']:.4f}, MacroF1={test_report_base['macro_f1']:.4f}, "
        f"BalAcc={test_report_base['balanced_acc']:.4f}, AUC={test_auc:.4f}"
    )
    print(
        f"Threshold | Acc={test_report_thr['accuracy']:.4f}, MacroF1={test_report_thr['macro_f1']:.4f}, "
        f"BalAcc={test_report_thr['balanced_acc']:.4f}, AUC={test_auc:.4f}"
    )

    # =====================
    # Explainability: Grad-CAM on final test samples
    # =====================
    if ENABLE_GRADCAM:
        run_gradcam_on_samples(
            model=best_model,
            x_mic=x_mic_test,
            x_fbg=x_fbg_test,
            y=y_test,
            class_names=class_names,
            out_dir=final_dir,
            device=device,
            samples_per_class=GRADCAM_SAMPLES_PER_CLASS,
        )


# =====================
# Main
# =====================
def main():
    set_seed(SEED)

    class_names = ["Brush", "High Noise", "Vibra", "OK"]
    print(f"Running stable-fusion HOA-Net with MIC ResNet-{MIC_RESNET_DEPTH} and FBG ResNet-{FBG_RESNET_DEPTH}")
    print(f"Fusion config: USE_FEATURE_NORM={USE_FEATURE_NORM}, MIC_WEIGHT={MIC_FUSION_WEIGHT}, FBG_WEIGHT={FBG_FUSION_WEIGHT}")

    mic_root = "DatasetFBGMIC/Microphone"
    fbg_root = "DatasetFBGMIC/Fbg"

    # Keep this aligned with mic_stft_resnet.py folder logic.
    dataset_specs = [
        ("DATA_L/DATA_NG_BRUSH", "DATA_L/DATA_NG_BRUSH", 0),
        ("DATA_M/DATA_NG_BRUSH", "DATA_M/DATA_NG_BRUSH", 0),
        ("DATA_S/DATA_NG_BRUSH", "DATA_S/DATA_NG_BRUSH", 0),
        ("DATA_L/DATA_NG_HIGH_NOISE", "DATA_L/DATA_NG_HIGH_NOISE", 1),
        ("DATA_M/DATA_NG_HIGH_NOISE", "DATA_M/DATA_NG_HIGH_NOISE", 1),
        ("DATA_S/DATA_NG_HIGH_NOISE", "DATA_S/DATA_NG_HIGH_NOISE", 1),
        ("DATA_L/DATA_NG_VIBRA", "DATA_L/DATA_NG_VIBRA", 2),
        ("DATA_M/DATA_NG_VIBRA", "DATA_M/DATA_NG_VIBRA", 2),
        ("DATA_S/DATA_NG_VIBRA", "DATA_S/DATA_NG_VIBRA", 2),
        ("DATA_OK", "DATA_OK", 3),
    ]

    paired_samples = []
    for mic_rel, fbg_rel, label in dataset_specs:
        mic_dir = os.path.join(mic_root, mic_rel)
        fbg_dir = os.path.join(fbg_root, fbg_rel)
        paired_samples.extend(pair_modal_files(mic_dir, fbg_dir, label, verbose=True))

    if len(paired_samples) == 0:
        raise RuntimeError(
            "No paired MIC-FBG samples were found. Check the folder names under DatasetFBGMIC/Fbg and DatasetFBGMIC/Microphone."
        )

    print(f"Total paired samples: {len(paired_samples)}")
    os.makedirs(SAVED_PATH, exist_ok=True)
    cache_path = os.path.join(SAVED_PATH, "paired_stft_features.h5")

    x_mic, x_fbg, y = load_or_build_dataset(paired_samples, cache_path)
    print("MIC features:", x_mic.shape)
    print("FBG features:", x_fbg.shape)
    print("Labels:", y.shape)

    idx_all = np.arange(len(y))
    idx_trainval, idx_test = train_test_split(idx_all, test_size=0.20, random_state=SEED, stratify=y)

    x_mic_trainval, x_mic_test = x_mic[idx_trainval], x_mic[idx_test]
    x_fbg_trainval, x_fbg_test = x_fbg[idx_trainval], x_fbg[idx_test]
    y_trainval, y_test = y[idx_trainval], y[idx_test]

    cross_validate_trainval(
        x_mic_trainval,
        x_fbg_trainval,
        y_trainval,
        k_folds=10,
        batch_size=16,
        epochs=50,
        lr=DEFAULT_LR,
        class_names=class_names,
        threshold_metric="macro_f1",
    )

    train_final_and_test(
        x_mic_trainval,
        x_fbg_trainval,
        y_trainval,
        x_mic_test,
        x_fbg_test,
        y_test,
        batch_size=16,
        epochs=50,
        lr=DEFAULT_LR,
        final_val_fraction=0.10,
        class_names=class_names,
        threshold_metric="macro_f1",
    )

if __name__ == "__main__":
    main()
