"""Reproducible anomaly detection and preprocessing pipeline for Random Forest Regressor.

Inputs (read-only):
    data/processed/dataset/train.csv
    data/processed/dataset/valid.csv
    data/processed/dataset/test.csv

Outputs:
    data/processed/valid_anomalies.csv
    data/processed/test_anomalies.csv
    data/processed/preprocessed_dataset/train.csv
    data/processed/preprocessed_dataset/valid.csv
    data/processed/preprocessed_dataset/test.csv

Design guarantees:
    1. Zero data leakage: every statistical threshold, imputer median, rare-category
       vocabulary, frequency map, and ordinal/one-hot encoder is fit strictly on train.
    2. Reproducibility: 100% deterministic transformations, canonical column order,
       explicit float precision and LF line endings produce identical SHA-256 hashes
       across repeated runs.
    3. Tailored for RandomForestRegressor: no redundant feature scaling, zero NaN/Inf
       outputs, explicit missingness indicators, multi-dimensional CPU/GPU/screen
       features, and log1p(price_vnd) target alongside raw price_vnd.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# =============================================================================
# 1. Constants & Schema Contracts
# =============================================================================

RAW_16_COLS: list[str] = [
    "price_vnd",
    "brand",
    "cpu_model",
    "cpu_model_normalized",
    "ram_gb",
    "ssd_gb",
    "hdd_gb",
    "gpu_model",
    "gpu_model_normalized",
    "gpu_vram_gb",
    "screen_size_in",
    "screen_width_px",
    "screen_height_px",
    "condition_type",
    "cosmetic_condition",
    "cosmetic_condition_group",
]

CORE_6_COLS: list[str] = [
    "cpu_model_normalized",
    "ram_gb",
    "ssd_gb",
    "gpu_model_normalized",
    "screen_size_in",
    "screen_width_px",
]

UNKNOWN_LABEL: str = "Unknown"

# Used-laptop cosmetic regexes (aligned with split_pipeline/config.py)
REGEX_REPAIR: str = (
    r"(?i)(?:sửa chữa|thay thế linh kiện|thay linh kiện|thay main|đã được bảo hành)"
)
REGEX_BATTERY: str = (
    r"(?i)(?:hiệu suất pin không bằng|chai pin|pin kém|pin yếu)"
)
REGEX_SEVERE: str = (
    r"(?i)(?:hở màn hình|mẻ cạnh|nổ sơn|bở nát|cấn móp nhiều)"
)

REGEX_ENTRY_CPU: str = r"Celeron|Pentium|Atom|Athlon|\bN\d{3,4}\b"

STANDARD_SSD_SIZES: list[int] = [
    0, 32, 64, 120, 128, 240, 250, 256, 480, 500, 512,
    750, 1024, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 8192,
]

INTEL_ARCH_TO_LINE: dict[str, str] = {
    "arrow lake": "Core Ultra",
    "meteor lake": "Core Ultra",
    "lunar lake": "Core Ultra",
    "panther lake": "Core Ultra",
    "wildcat lake": "Core (series)",
}

CPU_TIER_ORD_MAP: dict[str, float] = {
    "n/a": 1.0,
    "i3": 2.0,
    "m3": 2.0,
    "3": 2.0,
    "Lite": 2.0,
    "i5": 3.0,
    "m5": 3.0,
    "5": 3.0,
    "Base": 3.0,
    "Plus": 3.5,
    "i7": 4.0,
    "m7": 4.0,
    "7": 4.0,
    "X7": 4.5,
    "Pro": 4.0,
    "Elite": 4.5,
    "i9": 5.0,
    "9": 5.0,
    "X9": 5.5,
    "Max": 5.0,
    "Ultra": 5.5,
}

CPU_POWER_ORD_MAP: dict[str, float] = {
    UNKNOWN_LABEL: 0.0,
    "U": 1.0,
    "P": 2.0,
    "H": 3.0,
    "HX": 4.0,
}

SEVERITY_PRIORITY: dict[str, int] = {"error": 3, "mild": 2, "watch": 1}


# =============================================================================
# 2. Helper Utilities
# =============================================================================

def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw_csv(path: Path) -> pd.DataFrame:
    """Read dataset CSV with UTF-8 BOM handling and schema validation."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    if list(df.columns) != RAW_16_COLS:
        raise ValueError(
            f"Schema mismatch in {path}: expected {RAW_16_COLS}, got {list(df.columns)}"
        )
    return df


def save_deterministic_csv(df: pd.DataFrame, path: Path) -> None:
    """Write CSV deterministically with UTF-8-SIG and LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")


def _fmt_vnd(val: float) -> str:
    return f"{val:,.0f}đ".replace(",", ".")


def _fmt_num(val: Any) -> str:
    return "thiếu" if pd.isna(val) else f"{val:g}"


def _row_signature(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Create exact string key across columns without triggering pandas dtype warnings."""
    parts = [df[c].astype("object").where(df[c].notna(), "NA").astype(str) for c in cols]
    out = parts[0]
    for p in parts[1:]:
        out = out + "|" + p
    return out


# =============================================================================
# 3. Deterministic CPU & GPU Parsers (Stateless — Zero Leakage)
# =============================================================================

def normalize_cpu_text(raw: Any) -> str:
    """Lowercase CPU string, remove trademark symbols, and fix common crawl typos."""
    s = str(raw).strip().lower()
    s = s.lstrip(":").strip()
    s = s.replace("®", " ").replace("™", " ")
    s = re.sub(r"(core|ryzen|intel)tm\b", r"\1 ", s)
    s = re.sub(r"\bi(intel)\b", r"\1", s)
    s = re.sub(r"\badm\b", "amd", s)
    s = re.sub(r"\bryze\b", "ryzen", s)
    s = re.sub(r"\bryzen al\b", "ryzen ai", s)
    s = re.sub(r"\bcoreultra\b", "core ultra", s)
    s = re.sub(r"\bcore-i(\d)", r"core i\1", s)
    s = re.sub(r"intel, celeron", "intel celeron", s)
    return re.sub(r"\s+", " ", s)


def parse_cpu_record(raw: Any, laptop_brand: Any = None) -> dict[str, Any]:
    """Parse CPU string into brand, line, tier, raw power suffix, generation, and status.

    Logic mirrors notebooks/eda_train.ipynb so EDA findings transfer 1-to-1 to modeling.
    """
    out: dict[str, Any] = {
        "cpu_brand": UNKNOWN_LABEL,
        "cpu_line": UNKNOWN_LABEL,
        "cpu_tier": UNKNOWN_LABEL,
        "cpu_power": UNKNOWN_LABEL,
        "cpu_gen": np.nan,
        "cpu_status": "missing",
    }
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return out
    t = normalize_cpu_text(raw)
    if not t or t == "nan":
        return out
    out["cpu_status"] = "partial"

    # 1. Junk UI labels or GPU/core text crawled into CPU field
    if t in {"ai đề xuất", "dòng cpu", "bộ vi xử lý", "công nghệ"}:
        out["cpu_status"] = "junk"
        return out
    if re.search(r"\b(arc|iris|adreno)\b", t) or (
        re.match(r"^(gpu|cpu) \d+ (lõi|nhân)", t) and "hiệu năng" not in t
    ):
        out["cpu_status"] = "junk"
        if "intel" in t:
            out["cpu_brand"] = "Intel"
        elif "qualcomm" in t:
            out["cpu_brand"] = "Qualcomm"
        return out

    # 2a. Bare 'm3'/'m5'/'m7' on non-Apple laptops -> Intel Core m
    if re.fullmatch(r"m[1-9]", t) and laptop_brand not in (None, "Apple"):
        if t in {"m3", "m5", "m7"}:
            out.update(
                cpu_brand="Intel", cpu_line="Core m", cpu_tier=t, cpu_status="inferred"
            )
        return out

    # 2b. Apple Silicon (M1..M6 + Base/Pro/Max/Ultra, A18 Pro)
    m_apple = re.search(r"\bm([1-9])\b(?:\s*(pro|max|ultra))?", t)
    a_pro = re.search(r"\ba(1\d)\s*pro\b", t)
    if (
        (m_apple and not re.search(r"intel|amd|ryzen|core|snapdragon|celeron|pentium", t))
        or a_pro
        or "apple" in t
    ):
        out["cpu_brand"] = "Apple"
        if a_pro:
            out.update(
                cpu_line="Apple A",
                cpu_tier="Pro",
                cpu_gen=float(a_pro.group(1)),
                cpu_status="ok",
            )
        elif m_apple:
            out.update(
                cpu_line="Apple M",
                cpu_tier=m_apple.group(2).capitalize() if m_apple.group(2) else "Base",
                cpu_gen=float(m_apple.group(1)),
                cpu_status="ok",
            )
        return out

    if re.match(r"^(cpu )?\d+ (lõi|nhân)", t) and "hiệu năng" in t:
        if laptop_brand == "Apple":
            out.update(cpu_brand="Apple", cpu_line="Apple M", cpu_status="inferred")
        else:
            out["cpu_status"] = "junk"
        return out

    # 3. Non-Apple ARM (NVIDIA Spark N1X, Microsoft SQ, Qualcomm Snapdragon X)
    if "rtx spark" in t or re.search(r"\bn1x\b", t):
        out.update(cpu_brand="NVIDIA", cpu_line="RTX Spark (N1X)")
        return out
    if re.search(r"microsoft|\bsq[123]\b", t):
        out.update(cpu_brand="Qualcomm", cpu_line="Microsoft SQ")
        return out
    if (
        re.search(r"snapdragon|qualcomm|oryon|\bx[12][ep]?[- ]?\d|\bx2e|\bx1e|\bx1p", t)
        and not re.search(r"intel|ryzen|amd", t)
    ):
        out.update(cpu_brand="Qualcomm", cpu_line="Snapdragon X")
        if "elite" in t or "extreme" in t or re.search(r"\bx[12]e", t):
            tier = "Elite"
        elif "plus" in t or "xplus" in t or "x-plus" in t or re.search(r"\bx[12]p", t):
            tier = "Plus"
        elif "lite" in t:
            tier = "Lite"
        else:
            tier = "Base"
        out["cpu_tier"], out["cpu_status"] = tier, "ok"
        if t in {"snapdragon"} or "oryon gen" in t:
            out["cpu_tier"], out["cpu_status"] = UNKNOWN_LABEL, "partial"
        else:
            out["cpu_gen"] = 2.0 if re.search(r"snapdragon x2|\bx2", t) else 1.0
        return out

    # 4. AMD
    if re.search(r"ryzen|\bamd\b|\br[3579][- ]\d|\br[3579] ", t) and not re.search(
        r"\bintel\b", t
    ):
        out["cpu_brand"] = "AMD"
        if re.search(r"\bpro a\d+|\ba\d+-\d+", t):
            out.update(cpu_line="AMD A-series", cpu_tier="n/a", cpu_status="ok")
            return out
        if "ai max" in t:
            out.update(
                cpu_line="Ryzen AI Max", cpu_tier="Max", cpu_status="ok", cpu_gen=3.0
            )
            return out
        if "ryzen ai" in t and not re.search(r"ryzen\s*[3579]\s*\d{4}", t):
            out["cpu_line"] = "Ryzen AI"
            if re.search(r"\bhx\b", t):
                out["cpu_power"] = "HX"
            k = re.search(r"ryzen ai\s*([3579])\b", t)
            if k:
                out.update(cpu_tier=k.group(1), cpu_status="ok")
            n = re.search(r"\b(\d{3})\b", t[t.find("ai") :])
            out["cpu_gen"] = float(n.group(1)[0]) if k and n else np.nan
            return out
        out["cpu_line"] = "Ryzen"
        k = (
            re.search(r"ryzen\s*-?\s*([3579])\b", t)
            or re.search(r"\br([3579])\b", t)
            or re.search(r"ryzen\s*([3579])", t)
        )
        if k:
            out.update(cpu_tier=k.group(1), cpu_status="ok")
        mm = re.search(
            r"\b(\d{4})\s*([a-z]{1,2})?\b", re.sub(r"\d+\.\d+\s*ghz|\d+\s*mb", "", t)
        )
        if mm and not re.search(r"\d{4}\s*gb", t):
            out["cpu_gen"] = float(mm.group(1)[0])
            if mm.group(2) in {"u", "h", "hs", "hx", "b"}:
                out["cpu_power"] = mm.group(2).upper()
        return out

    # 5. Intel
    out["cpu_brand"] = "Intel"
    if re.search(r"\bultra(?![a-z])", t):
        out["cpu_line"] = "Core Ultra"
        k = re.search(r"ultra\s*(?:processor\s*)?-?\s*([uxh]?)\s*([3579])\b", t)
        if k:
            out["cpu_tier"] = ("X" + k.group(2)) if k.group(1) == "x" else k.group(2)
            out["cpu_status"] = "ok"
        mm = re.search(
            r"(?<![\d.])(\d{3})\s*(hx|h|u|v)?\b", re.sub(r"\d+\.\d+\s*ghz", "", t)
        )
        if mm:
            out["cpu_gen"] = float(mm.group(1)[0])
            if mm.group(2):
                out["cpu_power"] = mm.group(2).upper()
        else:
            for arch, series_num in (
                ("meteor", 1.0),
                ("arrow", 2.0),
                ("lunar", 2.0),
                ("panther", 3.0),
            ):
                if arch in t:
                    out["cpu_gen"] = series_num
        return out

    k_i = re.search(r"(?<![a-z])i([3579])(?![0-9a-z])", t)
    k_m = re.search(r"core\s*m([3579])\b", t)
    k_new = re.search(r"\bcore\s*-?\s*([3579])(?![0-9a-z])", t)
    if k_i:
        out.update(cpu_line="Core i", cpu_tier="i" + k_i.group(1), cpu_status="ok")
    elif k_m:
        out.update(cpu_line="Core m", cpu_tier="m" + k_m.group(1), cpu_status="ok")
    elif re.search(r"core\s*2\s*(duo|quad)", t):
        out.update(cpu_line="Core 2", cpu_tier="n/a", cpu_status="ok")
        return out
    elif k_new:
        out.update(cpu_line="Core (series)", cpu_tier=k_new.group(1), cpu_status="ok")
    elif "celeron" in t:
        out.update(cpu_line="Celeron", cpu_tier="n/a", cpu_status="ok")
        return out
    elif "pentium" in t:
        out.update(cpu_line="Pentium", cpu_tier="n/a", cpu_status="ok")
        return out
    elif "xeon" in t:
        out.update(cpu_line="Xeon", cpu_tier="n/a", cpu_status="ok")
        return out
    else:
        for arch, line in INTEL_ARCH_TO_LINE.items():
            if arch in t:
                out.update(cpu_line=line, cpu_status="inferred")
        if re.fullmatch(r"(\d{4}[a-z]\d?|\d{4}[a-z]{1,2}|n\d{4}|\d+ - n\d{4})", t):
            out["cpu_brand"] = UNKNOWN_LABEL
        return out

    # 6. Generation & power suffix for Core i / Core (series)
    tt = re.sub(
        r"\d+[.,]\d+\s*ghz|\d+\s*ghz|\d+\s*mb|\d+\s*(nhân|luồng|cores|threads)|\bgen\s*\d+|\d+th\b",
        " ",
        t,
    )
    if out["cpu_line"] == "Core i":
        tt2 = re.sub(r"i[3579]", " ", tt, count=1)
        mm = re.search(
            r"(?<![\d.])(\d{4,5})\s*(hx|hk|hq|mq|qm|h|u|p|g\d|y\d*|m)?(?![a-z0-9])",
            tt2,
        )
        mn = re.search(r"(?<![a-z0-9])(n\d{3})(?![a-z0-9])", tt2)
        if mm:
            code = mm.group(1)
            gen = int(code[:2]) if len(code) == 5 or code[0] == "1" else int(code[0])
            out["cpu_gen"] = float(gen)
            if mm.group(2):
                out["cpu_power"] = mm.group(2).upper()
        elif mn:
            out["cpu_power"], out["cpu_gen"] = "N", 12.0
        else:
            tg = (
                re.search(r"(\d{1,2})(?:th| gen|st|nd|rd)", t)
                or re.search(r"thế hệ(?: thứ)? (\d{1,2})", t)
                or re.search(r"\bgen (\d{1,2})", t)
            )
            if tg:
                out["cpu_gen"] = float(tg.group(1))
    elif out["cpu_line"] == "Core (series)":
        mm = re.search(r"(?<![\d.])(\d{3})\s*(hx|h|u|v)?\b", tt)
        mn = re.search(r"\b(n\d{3})\b", tt)
        if mm:
            out["cpu_gen"] = float(mm.group(1)[0])
            if mm.group(2):
                out["cpu_power"] = mm.group(2).upper()
        elif mn:
            out["cpu_power"] = "N"
        if "raptor lake" in t and not mm:
            out["cpu_gen"] = 1.0
    return out


def map_cpu_power_class(raw_suffix: Any) -> str:
    """Group x86 CPU power suffixes into U / P / H / HX / Unknown."""
    if not isinstance(raw_suffix, str) or raw_suffix == UNKNOWN_LABEL:
        return UNKNOWN_LABEL
    s = raw_suffix.upper()
    if s == "HX":
        return "HX"
    if s in {"H", "HS", "HQ", "HK", "MQ", "QM"}:
        return "H"
    if s == "P":
        return "P"
    if s.startswith("G") or s in {"U", "Y", "N", "V", "M", "B"}:
        return "U"
    return UNKNOWN_LABEL


def build_cpu_line_tier(brand: str, line: str, tier: str) -> str:
    """Construct compact CPU segment label (cpu_line_tier)."""
    if brand == UNKNOWN_LABEL or line == UNKNOWN_LABEL:
        return UNKNOWN_LABEL
    if tier in ("n/a", UNKNOWN_LABEL):
        return line
    if line == "Core i":
        return "Core " + tier
    if line == "Core (series)":
        return "Core " + tier + " (series)"
    if line == "Core m":
        return "Core " + tier
    if line == "Apple M":
        return "Apple M " + tier
    return f"{line} {tier}"


def parse_gpu_record(raw_norm: Any, raw_orig: Any = None) -> dict[str, Any]:
    """Repair known GPU crawl typos and extract structured GPU features."""
    g = "" if pd.isna(raw_norm) else str(raw_norm).strip()
    if not g and raw_orig is not None and not pd.isna(raw_orig):
        g = str(raw_orig).strip()

    # Deterministic repairs for invalid GPU names identified in EDA
    if "RTX 1650" in g:
        g = g.replace("RTX 1650", "GTX 1650")
    if re.search(r"GTX 30(\d0)", g):
        g = re.sub(r"GTX 30(\d0)", r"RTX 30\1", g)
    if "RTX 6144" in g:
        g = "NVIDIA Blackwell RTX"

    out: dict[str, Any] = {
        "gpu_model_clean": g if g else "Missing",
        "gpu_type": "missing",
        "gpu_brand": "Missing",
        "gpu_is_discrete": 0,
        "gpu_series_gen": 0.0,
        "gpu_series_tier": 0.0,
        "gpu_is_ti_super": 0,
        "apple_gpu_cores": np.nan,
        "vram_hint": np.nan,
    }
    if not g:
        return out

    gl = g.lower()

    # Apple GPU core text (e.g., '10 nhân GPU', 'GPU 40 lõi')
    m_cores = re.search(r"(\d+)\s*(?:nhân|nhận|lõi|core)", gl)
    if (
        (m_cores and any(k in gl for k in ("gpu", "nhân", "nhận", "lõi")))
        or "neural" in gl
        or gl.startswith("apple")
    ):
        out["gpu_type"] = "apple"
        out["gpu_brand"] = "Apple"
        if m_cores:
            out["apple_gpu_cores"] = float(m_cores.group(1))
        return out

    # NVIDIA Blackwell RTX (6144-core Spark/GB10)
    if "blackwell rtx" in gl:
        out.update(
            gpu_type="nvidia_discrete",
            gpu_brand="NVIDIA",
            gpu_is_discrete=1,
            gpu_series_gen=50.0,
            gpu_series_tier=90.0,
        )
        return out

    # NVIDIA consumer GeForce RTX / GTX 4-digit models
    m_rtx = re.search(r"\b(rtx|gtx)\s*(\d{4})\b", gl)
    if m_rtx:
        num = int(m_rtx.group(2))
        gen = float(num // 100)
        tier = float(num % 100)
        is_ti = 1 if re.search(r"\b(ti|super)\b", gl) else 0
        if is_ti:
            tier += 5.0
        out.update(
            gpu_type="nvidia_discrete",
            gpu_brand="NVIDIA",
            gpu_is_discrete=1,
            gpu_series_gen=gen,
            gpu_series_tier=tier,
            gpu_is_ti_super=is_ti,
        )
        m_v = re.search(r"(\d+)\s*gb\s*gddr", gl)
        if m_v:
            out["vram_hint"] = float(m_v.group(1))
        return out

    # NVIDIA MX series
    m_mx = re.search(r"\bmx\s*(\d{3})\b", gl)
    if m_mx:
        num = int(m_mx.group(1))
        out.update(
            gpu_type="nvidia_discrete",
            gpu_brand="NVIDIA",
            gpu_is_discrete=1,
            gpu_series_gen=float(num // 100),
            gpu_series_tier=float(num % 100),
        )
        return out

    # NVIDIA Workstation (Quadro, RTX A/T/P/PRO/Ada/Blackwell)
    if (
        "quadro" in gl
        or "rtx pro" in gl
        or re.search(r"\brtx\s+[atp]\d{3,4}\b", gl)
        or re.search(r"\brtx\s+\d{3,4}\s+ada\b", gl)
    ):
        out.update(
            gpu_type="nvidia_discrete",
            gpu_brand="NVIDIA",
            gpu_is_discrete=1,
            gpu_series_gen=45.0 if ("ada" in gl or "blackwell" in gl) else 35.0,
            gpu_series_tier=70.0,
            gpu_is_ti_super=1,
        )
        m_v = re.search(r"(\d+)\s*gb\s*gddr", gl)
        if m_v:
            out["vram_hint"] = float(m_v.group(1))
        return out

    # AMD Discrete (Radeon RX / Radeon Pro)
    if re.search(r"radeon\s+rx\s*(\d{3,4})|radeon\s+pro", gl):
        m_rx = re.search(r"rx\s*(\d{3,4})", gl)
        gen = float(int(m_rx.group(1)) // 100) if m_rx else 60.0
        tier = float(int(m_rx.group(1)) % 100) if m_rx else 50.0
        out.update(
            gpu_type="amd_discrete",
            gpu_brand="AMD",
            gpu_is_discrete=1,
            gpu_series_gen=gen,
            gpu_series_tier=tier,
        )
        return out

    # Intel Arc Discrete (Arc A/Bxxx)
    if re.search(r"\barc\s+[ab]\d{3}", gl):
        out.update(
            gpu_type="other",
            gpu_brand="Intel",
            gpu_is_discrete=1,
            gpu_series_gen=30.0,
            gpu_series_tier=50.0,
        )
        return out

    # Integrated GPUs
    if any(k in gl for k in ("intel", "uhd", "iris", "arc", "hd graphics")):
        out.update(gpu_type="integrated", gpu_brand="Intel", gpu_is_discrete=0)
        return out
    if "radeon" in gl or "amd" in gl:
        out.update(gpu_type="integrated", gpu_brand="AMD", gpu_is_discrete=0)
        return out
    if "adreno" in gl or "qualcomm" in gl:
        out.update(gpu_type="integrated", gpu_brand="Qualcomm", gpu_is_discrete=0)
        return out
    if "geforce" in gl or "nvidia" in gl:
        out.update(gpu_type="nvidia_discrete", gpu_brand="NVIDIA", gpu_is_discrete=1)
        return out

    out.update(gpu_type="other", gpu_brand="Other", gpu_is_discrete=0)
    return out


# =============================================================================
# 4. Zero-Leakage Anomaly Detector (22 Rules from eda_train.ipynb)
# =============================================================================

def _extract_anomaly_cpu_tier(s: Any) -> str | None:
    sl = str(s).strip().lower()
    if not sl or sl == "nan" or "đề xuất" in sl:
        return None
    m = re.search(r"\bapple\s+m([1-6])(?:\s+(pro|max|ultra))?\b", sl) or re.search(
        r"^m([1-6])(?:\s+(pro|max|ultra))?\b", sl
    )
    if m and not re.search(r"intel|amd|ryzen|core", sl):
        return f"Apple M{m.group(1)}" + (
            (" " + m.group(2).capitalize()) if m.group(2) else ""
        )
    m = re.search(r"ultra\s*(?:processor\s*)?-?\s*x?\s*([579])\b", sl)
    if m:
        return f"Core Ultra {m.group(1)}"
    m = re.search(r"(?<![a-z])i([3579])(?![0-9a-z])", sl)
    if m:
        return f"Core i{m.group(1)}"
    m = re.search(r"\bcore\s*-?\s*([3579])(?![0-9a-z])", sl)
    if m and "ryzen" not in sl:
        return f"Core {m.group(1)}"
    m = re.search(r"ryzen(?:\s+ai)?\s*-?\s*([3579])\b", sl)
    if m:
        return f"Ryzen {m.group(1)}"
    if "celeron" in sl or "pentium" in sl:
        return "Celeron/Pentium"
    if "snapdragon" in sl:
        return "Snapdragon"
    return None


def _extract_anomaly_intel_gen(s: Any) -> float:
    m = re.search(r"i[3579][-\s]*(\d{4,5})", str(s), re.I)
    if not m:
        return np.nan
    num = m.group(1)
    g = int(num[:2]) if len(num) == 5 or num[0] == "1" else int(num[0])
    return float(g) if 1 <= g <= 14 else np.nan


def _ram_bucket(r: Any) -> str | None:
    if pd.isna(r):
        return None
    if r <= 8:
        return "<=8GB"
    if r <= 16:
        return "16GB"
    if r <= 32:
        return "24-32GB"
    return ">=48GB"


def _add_cpu_brand_hint(c: str) -> str:
    if c.startswith("Ryzen"):
        return "AMD " + c
    if c.startswith("Core"):
        return "Intel " + c
    return "Intel Core " + c


def _explain_ssd_combo(v: float) -> str:
    for a in (128, 256, 512, 1024, 2048, 4096):
        for b in (8, 16, 32, 64, 128, 256, 512):
            if a + b == v:
                return f"có thể là tổng {a}GB + {b}GB (ổ chính cộng ổ phụ hoặc bộ nhớ đệm)"
    return "không khớp tổ hợp ổ thường gặp nào"


class AnomalyDetector:
    """Detect the 22 EDA anomaly rules on any split using thresholds fit strictly on train."""

    def __init__(self) -> None:
        self.high_price_thresholds_: dict[str, float] = {}
        self.cpu_tier_fences_: dict[tuple[str, str], tuple[int, float, float, float]] = {}
        self.cpu_ram_fences_: dict[tuple[str, str, str], tuple[int, float, float, float]] = {}
        self.is_fitted_: bool = False

    def fit(self, train_df: pd.DataFrame) -> AnomalyDetector:
        """Fit all statistical IQR thresholds exclusively on train_df."""
        df = train_df[RAW_16_COLS].copy()
        df["log_price"] = np.log1p(df["price_vnd"].astype(float))

        # 1. High-price watch threshold (Q3 + 2*IQR on log1p price) per condition
        self.high_price_thresholds_ = {}
        for cond in ("new", "used"):
            g = df.loc[df["condition_type"] == cond, "log_price"]
            q1, q3 = float(g.quantile(0.25)), float(g.quantile(0.75))
            self.high_price_thresholds_[cond] = float(np.expm1(q3 + 2.0 * (q3 - q1)))

        # 2. CPU-tier Tukey fences (1.5*IQR on log1p price)
        df["cpu_tier_cp"] = df["cpu_model_normalized"].fillna("").apply(_extract_anomaly_cpu_tier)
        df["ram_bucket_cp"] = df["ram_gb"].apply(_ram_bucket)

        self.cpu_tier_fences_ = {}
        for (cond, tier), grp in df.dropna(subset=["cpu_tier_cp"]).groupby(
            ["condition_type", "cpu_tier_cp"]
        ):
            if len(grp) < 8:
                continue
            q1, q3 = float(grp["log_price"].quantile(0.25)), float(grp["log_price"].quantile(0.75))
            iqr = q3 - q1
            self.cpu_tier_fences_[(str(cond), str(tier))] = (
                int(len(grp)),
                float(grp["price_vnd"].median()),
                q1 - 1.5 * iqr,
                q3 + 1.5 * iqr,
            )

        self.cpu_ram_fences_ = {}
        for (cond, tier, rb), grp in df.dropna(subset=["cpu_tier_cp", "ram_bucket_cp"]).groupby(
            ["condition_type", "cpu_tier_cp", "ram_bucket_cp"]
        ):
            if len(grp) < 5:
                continue
            q1, q3 = float(grp["log_price"].quantile(0.25)), float(grp["log_price"].quantile(0.75))
            iqr = q3 - q1
            self.cpu_ram_fences_[(str(cond), str(tier), str(rb))] = (
                int(len(grp)),
                float(grp["price_vnd"].median()),
                q1 - 1.5 * iqr,
                q3 + 1.5 * iqr,
            )

        self.is_fitted_ = True
        return self

    def detect(self, df_in: pd.DataFrame, split_name: str) -> pd.DataFrame:
        """Flag anomalies in df_in using train-fitted thresholds. Returns 21-column DataFrame."""
        if not self.is_fitted_:
            raise RuntimeError("AnomalyDetector must be fitted on train before calling detect().")

        df = df_in[RAW_16_COLS].copy().reset_index(drop=True)
        log_price = np.log1p(df["price_vnd"].astype(float))
        cpu = df["cpu_model_normalized"].fillna("")
        gpu = df["gpu_model_normalized"].fillna("")

        results: dict[int, dict[str, list[str]]] = {}

        def add_flag(mask: pd.Series, rule_name: str, severity: str, note_fn, action: str) -> None:
            for idx in df.index[mask]:
                row = df.loc[idx]
                entry = results.setdefault(
                    int(idx), {"loai": [], "muc": [], "ghi_chu": [], "xu_ly": []}
                )
                entry["loai"].append(rule_name)
                entry["muc"].append(severity)
                entry["ghi_chu"].append(note_fn(row))
                entry["xu_ly"].append(action)

        # --- ERROR rules ---
        # 1. Exact duplicate rows within this split
        sig = _row_signature(df, RAW_16_COLS)
        first_seen: dict[str, int] = {}
        first_idx_list: list[int] = []
        for idx, k in zip(df.index, sig):
            if k not in first_seen:
                first_seen[k] = int(idx)
            first_idx_list.append(first_seen[k])
        first_idx = pd.Series(first_idx_list, index=df.index)
        is_dup = first_idx != df.index
        add_flag(
            is_dup,
            "duplicate_row",
            "error",
            lambda r: (
                f"Trùng 100% cả 16 cột với dòng {first_idx[r.name]} "
                f"(cùng giá {_fmt_vnd(r['price_vnd'])}, cùng cấu hình)."
            ),
            "khử trùng: giữ 1 bản (hoặc dùng GroupKFold)",
        )

        # 2. Price placeholder == 1,000,000 VND
        add_flag(
            df["price_vnd"] == 1_000_000,
            "price_placeholder",
            "error",
            lambda r: (
                f"Giá đúng 1.000.000đ cho máy {r['condition_type']}, "
                f"RAM {_fmt_num(r['ram_gb'])}GB, SSD {_fmt_num(r['ssd_gb'])}GB: "
                "khả năng cao là giá đặt cọc/giữ chỗ."
            ),
            "loại khỏi train hoặc kiểm tra lại nguồn",
        )

        # 3 & 4. New laptop price < 5M (split by entry CPU vs non-entry CPU)
        is_entry_cpu = cpu.str.contains(REGEX_ENTRY_CPU, regex=True)
        is_new_cheap = (df["condition_type"] == "new") & (df["price_vnd"] < 5_000_000)
        add_flag(
            is_new_cheap & ~is_entry_cpu,
            "new_price_too_low",
            "error",
            lambda r: (
                f"Máy mới giá {_fmt_vnd(r['price_vnd'])} nhưng CPU '{r['cpu_model_normalized']}', "
                f"RAM {_fmt_num(r['ram_gb'])}GB, SSD {_fmt_num(r['ssd_gb'])}GB: "
                "giá quá thấp so với cấu hình."
            ),
            "kiểm tra thủ công; nhiều khả năng loại",
        )
        add_flag(
            is_new_cheap & is_entry_cpu,
            "new_price_low_entry_cpu",
            "watch",
            lambda r: (
                f"Máy mới giá {_fmt_vnd(r['price_vnd'])}; CPU '{r['cpu_model_normalized']}' "
                "thuộc dòng phổ thông giá rẻ nên mức giá có thể hợp lệ."
            ),
            "giữ; theo dõi",
        )

        # 5. RAM >= 32GB with price < 8M
        add_flag(
            (df["ram_gb"] >= 32) & (df["price_vnd"] < 8_000_000),
            "high_ram_low_price",
            "error",
            lambda r: (
                f"RAM {_fmt_num(r['ram_gb'])}GB nhưng giá chỉ {_fmt_vnd(r['price_vnd'])}: "
                "cấu hình và giá mâu thuẫn."
            ),
            "kiểm tra thủ công; nhiều khả năng loại",
        )

        # 6. CPU starts with ':' (crawl codename leak)
        def _note_cpu_colon(r: pd.Series) -> str:
            c = str(r["cpu_model_normalized"]).strip()
            detail = (
                "chỉ là tên kiến trúc/thế hệ chip của Intel"
                if ("Lake" in c and "Core" not in c and "Ryzen" not in c)
                else "chỉ ghi dòng chip"
            )
            return (
                f"cpu_model = '{r['cpu_model']}': bắt đầu bằng dấu ':' và {detail}, "
                "thiếu mã model cụ thể."
            )

        add_flag(
            cpu.str.match(r"^\s*:"),
            "cpu_colon_codename",
            "error",
            _note_cpu_colon,
            "crawl lại cột CPU hoặc để NaN",
        )

        # 7. CPU contains UI label 'Đề xuất'
        add_flag(
            cpu.str.contains("Đề xuất"),
            "cpu_ui_label",
            "error",
            lambda r: f"cpu_model = '{r['cpu_model']}': nhãn giao diện bị crawl nhầm vào cột CPU.",
            "đổi thành NaN hoặc crawl lại",
        )

        # 8. cpu_model present but cpu_model_normalized lost
        add_flag(
            df["cpu_model"].notna() & df["cpu_model_normalized"].isna(),
            "cpu_norm_lost",
            "error",
            lambda r: (
                f"cpu_model = '{r['cpu_model']}' còn nguyên nhưng cpu_model_normalized bị trống."
            ),
            "bổ sung quy tắc chuẩn hóa cho mã này",
        )

        # 9. Invalid GPU names
        def _note_gpu_invalid(r: pd.Series) -> str:
            g = str(r["gpu_model_normalized"])
            if "RTX 6144" in g:
                hint = "6144 là số nhân Blackwell hoặc giá trị bị nhầm thành số hiệu GPU"
            elif "RTX 1650" in g:
                hint = "RTX 1650 không tồn tại, khả năng cao là GTX 1650"
            else:
                hint = "GTX 30xx không tồn tại, khả năng cao là RTX 30xx"
            return f"gpu_model_normalized = '{g}' không phải tên GPU hợp lệ: {hint}."

        add_flag(
            gpu.str.contains(r"RTX 6144|GTX 30\d0|RTX 1650", regex=True),
            "gpu_invalid_name",
            "error",
            _note_gpu_invalid,
            "sửa tên GPU theo cpu/gpu_model gốc hoặc để NaN",
        )

        # 10. HDD == 512 or 1280 likely SSD
        add_flag(
            df["hdd_gb"].isin([512, 1280]),
            "hdd_likely_ssd",
            "error",
            lambda r: (
                f"hdd_gb = {_fmt_num(r['hdd_gb'])}GB (ssd_gb = {_fmt_num(r['ssd_gb'])}): "
                "khả năng cao là SSD bị ghi nhầm vào cột HDD."
            ),
            "kiểm tra; cân nhắc chuyển sang ssd_gb",
        )

        # 11 & 12. Sparse rows (missing >= 5/6 or == 4/6 core specs)
        n_miss_core = df[CORE_6_COLS].isna().sum(axis=1)

        def _note_sparse(r: pd.Series) -> str:
            miss_list = [c for c in CORE_6_COLS if pd.isna(r[c])]
            return (
                f"Thiếu {len(miss_list)}/6 trường cấu hình chính ({', '.join(miss_list)}), "
                f"giá {_fmt_vnd(r['price_vnd'])}."
            )

        add_flag(n_miss_core >= 5, "sparse_row_severe", "error", _note_sparse, "loại, hoặc điền lại từ nguồn")
        add_flag(n_miss_core == 4, "sparse_row", "mild", _note_sparse, "giữ, thêm cờ *_is_missing")

        # --- MILD rules ---
        # 13. CPU missing brand prefix
        cpu_no_brand = cpu.str.match(r"^i\d") | cpu.str.match(r"^(Ryzen|Ultra|Core)\b")
        add_flag(
            cpu_no_brand,
            "cpu_missing_brand",
            "mild",
            lambda r: (
                f"cpu_model_normalized = '{r['cpu_model_normalized']}' thiếu tên hãng "
                f"(nên viết '{_add_cpu_brand_hint(str(r['cpu_model_normalized']))}')."
            ),
            "chuẩn hóa: thêm tên hãng",
        )

        # 14. Apple GPU core count text
        add_flag(
            gpu.str.contains(r"nhân|nhận|lõi|Lõi|Neural", regex=True),
            "gpu_apple_core_text",
            "mild",
            lambda r: (
                f"gpu_model_normalized = '{r['gpu_model_normalized']}': ghi số nhân GPU Apple."
            ),
            "tách số nhân ra cột riêng, đặt loại GPU = 'Apple'",
        )

        # 15. Non-standard SSD capacity
        add_flag(
            df["ssd_gb"].notna() & ~df["ssd_gb"].isin(STANDARD_SSD_SIZES),
            "ssd_nonstandard",
            "mild",
            lambda r: (
                f"ssd_gb = {_fmt_num(r['ssd_gb'])}GB không phải mức dung lượng phổ biến: "
                f"{_explain_ssd_combo(float(r['ssd_gb']))}."
            ),
            "chuẩn hóa về mức gần nhất hoặc để NaN",
        )

        # 16. Brand label issue
        add_flag(
            df["brand"].isin(["intel", "Hãng khác"]),
            "brand_label_issue",
            "mild",
            lambda r: (
                "brand = 'intel': hãng CPU, không phải hãng laptop."
                if r["brand"] == "intel"
                else f"brand = 'Hãng khác': nhóm gộp hãng nhỏ (CPU: {r['cpu_model_normalized']})."
            ),
            "chuẩn hóa: gộp thành 'Other'",
        )

        # --- WATCH rules (using train-fitted thresholds) ---
        # 17. Extreme high price (> Q3 + 2*IQR on log1p price from train)
        high_thresh_series = df["condition_type"].map(self.high_price_thresholds_)
        add_flag(
            df["price_vnd"] > high_thresh_series,
            "price_extreme_high",
            "watch",
            lambda r: (
                f"Giá {_fmt_vnd(r['price_vnd'])} vượt ngưỡng "
                f"{_fmt_vnd(self.high_price_thresholds_[r['condition_type']])} "
                f"của nhóm {r['condition_type']} (Q3 + 2×IQR trên log giá học từ train); "
                f"RAM {_fmt_num(r['ram_gb'])}GB, SSD {_fmt_num(r['ssd_gb'])}GB, hãng {r['brand']}."
            ),
            "giữ; theo dõi (dùng log giá / mô hình ít nhạy với outlier)",
        )

        # 18. Extreme hardware specs
        def _note_hw_extreme(r: pd.Series) -> str:
            items = []
            if pd.notna(r["ram_gb"]) and r["ram_gb"] >= 128:
                items.append(f"RAM {_fmt_num(r['ram_gb'])}GB")
            if pd.notna(r["ssd_gb"]) and r["ssd_gb"] >= 4096:
                items.append(f"SSD {_fmt_num(r['ssd_gb'])}GB")
            if pd.notna(r["gpu_vram_gb"]) and r["gpu_vram_gb"] >= 24:
                items.append(f"VRAM {_fmt_num(r['gpu_vram_gb'])}GB")
            return f"{', '.join(items)}: cấu hình workstation/flagship, giá {_fmt_vnd(r['price_vnd'])}."

        add_flag(
            (df["ram_gb"] >= 128) | (df["ssd_gb"] >= 4096) | (df["gpu_vram_gb"] >= 24),
            "hardware_extreme",
            "watch",
            _note_hw_extreme,
            "giữ; theo dõi",
        )

        # 19. Rare RAM values
        add_flag(
            df["ram_gb"].isin([2, 6, 20]),
            "ram_rare_value",
            "watch",
            lambda r: f"RAM {_fmt_num(r['ram_gb'])}GB hiếm gặp (giá {_fmt_vnd(r['price_vnd'])}).",
            "giữ; kiểm tra",
        )

        # 20. Odd screen size
        add_flag(
            df["screen_size_in"].isin([10.0, 20.0]),
            "screen_size_odd",
            "watch",
            lambda r: f"Màn hình {_fmt_num(r['screen_size_in'])} inch ít gặp (giá {_fmt_vnd(r['price_vnd'])}).",
            "kiểm tra",
        )

        # 21 & 22. Price vs CPU tier (Tukey 1.5*IQR fences learned strictly on train)
        cpu_tier_cp = cpu.apply(_extract_anomaly_cpu_tier)
        cpu_gen_cp = cpu.apply(_extract_anomaly_intel_gen)
        ram_bucket_cp = df["ram_gb"].apply(_ram_bucket)
        already_flagged = set(results.keys())

        for idx in df.index:
            if int(idx) in already_flagged:
                continue
            cond = str(df.at[idx, "condition_type"])
            tier = cpu_tier_cp.at[idx]
            if tier is None:
                continue
            key = (cond, tier)
            if key not in self.cpu_tier_fences_:
                continue
            n_t, med_t, lo_t, hi_t = self.cpu_tier_fences_[key]
            lp = float(log_price.at[idx])
            if lo_t <= lp <= hi_t:
                continue

            is_low = lp < lo_t
            rule_name = "price_low_vs_cpu_tier" if is_low else "price_high_vs_cpu_tier"
            price_val = float(df.at[idx, "price_vnd"])
            ratio = price_val / med_t
            gen = cpu_gen_cp.at[idx]
            rb = ram_bucket_cp.at[idx]
            rkey = (cond, tier, rb) if rb is not None else None

            ok_by_ram = False
            med_r = None
            if rkey is not None and rkey in self.cpu_ram_fences_:
                _, med_r, lo_r, hi_r = self.cpu_ram_fences_[rkey]
                if (is_low and lp >= lo_r and ratio >= 0.45) or ((not is_low) and lp <= hi_r):
                    ok_by_ram = True

            prefix = (
                f"Giá {_fmt_vnd(price_val)} = {ratio:.2f}× trung vị {_fmt_vnd(med_t)} "
                f"của nhóm {cond} / {tier} (n_train={n_t}); lệch {'thấp' if is_low else 'cao'} "
                "ngoài rào 1.5×IQR."
            )
            if is_low and pd.notna(gen) and gen <= 8:
                sev = "watch"
                note = f"{prefix} CPU thế hệ {int(gen)} (đời cũ), giá thấp có thể hợp lệ."
                act = "giữ; theo dõi (CPU đời cũ)"
            elif (
                is_low
                and round(ratio, 2) < 0.40
                and (cond == "new" or (pd.notna(gen) and gen >= 9))
            ):
                sev = "error"
                note = (
                    f"{prefix} Giá dưới 40% trung vị và là máy mới hoặc CPU đời >= 9, "
                    "khả năng cao là giá trả góp/đặt cọc hoặc sai giá."
                )
                act = "kiểm tra thủ công; nhiều khả năng loại hoặc sửa giá"
            elif is_low and cond == "used" and round(ratio, 2) < 0.40 and pd.isna(gen):
                sev = "mild"
                note = f"{prefix} Không xác định được đời CPU nên cần đối chiếu cpu_model gốc."
                act = "kiểm tra lại cpu_model gốc hoặc giá"
            elif ok_by_ram:
                sev = "watch"
                note = (
                    f"{prefix} Trong cùng nhóm RAM ({rb}, trung vị {_fmt_vnd(med_r)}) "
                    "mức giá nằm trong ngưỡng bình thường."
                )
                act = "giữ; theo dõi"
            else:
                sev = "mild"
                ram_txt = (
                    f" Với cùng RAM ({rb}) trung vị {_fmt_vnd(med_r)} vẫn lệch."
                    if med_r is not None
                    else " Nhóm RAM ít mẫu để đối chiếu thêm."
                )
                note = f"{prefix}{ram_txt} Cần kiểm tra lại giá hoặc tên CPU."
                act = "kiểm tra giá hoặc CPU gốc"

            results[int(idx)] = {
                "muc": [sev],
                "loai": [rule_name],
                "ghi_chu": [note],
                "xu_ly": [act],
            }

        # Assemble 21-column anomaly table
        flagged_idx = sorted(results.keys())
        out = df.loc[flagged_idx, RAW_16_COLS].copy()
        out.insert(0, f"{split_name}_row_index", flagged_idx)
        out.insert(
            1,
            "severity",
            [max(results[i]["muc"], key=lambda m: SEVERITY_PRIORITY[m]) for i in flagged_idx],
        )
        out.insert(2, "anomaly_types", [";".join(results[i]["loai"]) for i in flagged_idx])
        out.insert(3, "note", [" | ".join(results[i]["ghi_chu"]) for i in flagged_idx])
        out.insert(
            4,
            "suggested_action",
            [" | ".join(dict.fromkeys(results[i]["xu_ly"])) for i in flagged_idx],
        )
        return out.reset_index(drop=True)


# =============================================================================
# 5. Reproducible Preprocessing Pipeline for Random Forest Regressor
# =============================================================================

class LaptopPreprocessor(BaseEstimator, TransformerMixin):
    """Deterministic, leak-free preprocessing pipeline tailored for RandomForestRegressor."""

    HW_NUM_COLS: tuple[str, ...] = (
        "ram_gb",
        "ssd_gb",
        "hdd_gb",
        "gpu_vram_gb",
        "screen_size_in",
        "screen_width_px",
        "screen_height_px",
    )
    CPU_NUM_COLS: tuple[str, ...] = ("cpu_gen", "cpu_tier_ord")
    FREQ_ENCODE_COLS: tuple[str, ...] = (
        "brand_clean",
        "cpu_line_tier",
        "cpu_line_gen",
        "gpu_model_clean",
    )
    OHE_COLS: tuple[str, ...] = (
        "brand_grouped",
        "cosmetic_group",
        "cpu_brand",
        "cpu_line_grouped",
        "cpu_power_class",
        "cpu_status",
        "gpu_type",
        "gpu_brand",
    )
    INTERMEDIATE_STR_COLS: tuple[str, ...] = (
        "brand_clean",
        "brand_grouped",
        "cosmetic_group",
        "cpu_brand",
        "cpu_line",
        "cpu_line_grouped",
        "cpu_power_class",
        "cpu_status",
        "cpu_line_tier",
        "cpu_line_gen",
        "gpu_model_clean",
        "gpu_type",
        "gpu_brand",
    )

    def __init__(
        self,
        filter_train_errors: bool = True,
        min_brand_freq: int = 15,
        min_cpu_line_freq: int = 15,
        include_targets: bool = True,
    ) -> None:
        self.filter_train_errors = filter_train_errors
        self.min_brand_freq = min_brand_freq
        self.min_cpu_line_freq = min_cpu_line_freq
        self.include_targets = include_targets

    @staticmethod
    def filter_training_rows(df_train: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
        """Remove exact duplicates and severe unambiguous errors on train ONLY.

        Never called on valid or test to keep evaluation unbiased.
        """
        df = df_train[RAW_16_COLS].copy().reset_index(drop=True)
        n_initial = len(df)

        # 1. Exact 16-column duplicates (keep first)
        sig = _row_signature(df, RAW_16_COLS)
        mask_dup = sig.duplicated(keep="first")

        # 2. Unambiguous severe errors
        cpu_s = df["cpu_model_normalized"].fillna("")
        is_entry_cpu = cpu_s.str.contains(REGEX_ENTRY_CPU, regex=True)

        mask_placeholder = df["price_vnd"] == 1_000_000
        mask_new_low = (df["condition_type"] == "new") & (df["price_vnd"] < 5_000_000) & ~is_entry_cpu
        mask_high_ram_low = (df["ram_gb"] >= 32) & (df["price_vnd"] < 8_000_000)
        mask_sparse_severe = df[CORE_6_COLS].isna().sum(axis=1) >= 5

        mask_drop = (
            mask_dup | mask_placeholder | mask_new_low | mask_high_ram_low | mask_sparse_severe
        )
        filtered = df.loc[~mask_drop].copy().reset_index(drop=True)

        stats = {
            "n_initial": int(n_initial),
            "n_exact_duplicate": int(mask_dup.sum()),
            "n_price_placeholder": int(mask_placeholder.sum()),
            "n_new_price_too_low": int(mask_new_low.sum()),
            "n_high_ram_low_price": int(mask_high_ram_low.sum()),
            "n_sparse_row_severe": int(mask_sparse_severe.sum()),
            "n_total_removed": int(mask_drop.sum()),
            "n_remaining": int(len(filtered)),
        }
        return filtered, stats

    @staticmethod
    def _extract_stateless(df_in: pd.DataFrame) -> pd.DataFrame:
        """Apply stateless domain repairs, missing flags, and structured CPU/GPU parsing."""
        df = df_in[RAW_16_COLS].copy().reset_index(drop=True)
        out = pd.DataFrame(index=df.index)

        is_used = df["condition_type"] == "used"
        raw_cc = df["cosmetic_condition"].fillna("").astype(str)

        # 1. Missingness indicators (captured strictly before any imputation)
        out["ram_is_missing"] = df["ram_gb"].isna().astype(np.int8)
        out["storage_is_missing"] = (df["ssd_gb"].isna() | df["hdd_gb"].isna()).astype(np.int8)
        out["gpu_is_missing"] = df["gpu_model_normalized"].isna().astype(np.int8)
        out["gpu_vram_is_missing"] = df["gpu_vram_gb"].isna().astype(np.int8)
        out["screen_size_is_missing"] = df["screen_size_in"].isna().astype(np.int8)
        out["screen_res_is_missing"] = (
            df["screen_width_px"].isna() | df["screen_height_px"].isna()
        ).astype(np.int8)
        out["cosmetic_is_missing"] = (
            is_used & df["cosmetic_condition_group"].isna()
        ).astype(np.int8)
        out["missing_core_count"] = df[CORE_6_COLS].isna().sum(axis=1).astype(np.int8)

        # 2. Used-laptop cosmetic text flags (always 0 for new)
        out["has_repair_note"] = (
            is_used & raw_cc.str.contains(REGEX_REPAIR, regex=True)
        ).astype(np.int8)
        out["has_battery_note"] = (
            is_used & raw_cc.str.contains(REGEX_BATTERY, regex=True)
        ).astype(np.int8)
        out["has_severe_defect_note"] = (
            is_used & raw_cc.str.contains(REGEX_SEVERE, regex=True)
        ).astype(np.int8)

        # 3. Deterministic domain repairs
        ssd = df["ssd_gb"].astype(float).copy()
        hdd = df["hdd_gb"].astype(float).copy()
        swap_hdd_to_ssd = hdd.isin([512.0, 1280.0]) & (ssd.isna() | (ssd == 0.0))
        ssd.loc[swap_hdd_to_ssd] = hdd.loc[swap_hdd_to_ssd]
        hdd.loc[swap_hdd_to_ssd] = 0.0

        out["is_new"] = (df["condition_type"] == "new").astype(np.int8)
        out["brand_clean"] = (
            df["brand"]
            .replace({"intel": "Other", "Hãng khác": "Other"})
            .fillna("Other")
            .astype(str)
        )
        out["cosmetic_group"] = np.where(
            df["condition_type"] == "new",
            "new",
            df["cosmetic_condition_group"].fillna("unknown_used").astype(str),
        )

        # 4. CPU multi-dimensional parsing (fallback to raw cpu_model when normalized is NaN)
        cpu_input = df["cpu_model_normalized"].where(
            df["cpu_model_normalized"].notna(), df["cpu_model"]
        )
        cpu_df = pd.DataFrame(
            [parse_cpu_record(c, b) for c, b in zip(cpu_input, df["brand"])],
            index=df.index,
        )
        cpu_power_class = cpu_df["cpu_power"].map(map_cpu_power_class)

        out["cpu_is_missing"] = cpu_df["cpu_status"].isin(["missing", "junk"]).astype(np.int8)
        out["cpu_brand"] = cpu_df["cpu_brand"].astype(str)
        out["cpu_line"] = cpu_df["cpu_line"].astype(str)
        out["cpu_power_class"] = cpu_power_class.astype(str)
        out["cpu_status"] = cpu_df["cpu_status"].astype(str)
        out["cpu_gen"] = cpu_df["cpu_gen"].astype(float)
        out["cpu_tier_ord"] = cpu_df["cpu_tier"].map(CPU_TIER_ORD_MAP).astype(float)
        out["cpu_power_ord"] = cpu_power_class.map(CPU_POWER_ORD_MAP).fillna(0.0).astype(float)
        out["cpu_is_apple_silicon"] = (cpu_df["cpu_brand"] == "Apple").astype(np.int8)
        out["cpu_line_tier"] = [
            build_cpu_line_tier(b, l, t)
            for b, l, t in zip(cpu_df["cpu_brand"], cpu_df["cpu_line"], cpu_df["cpu_tier"])
        ]
        out["cpu_line_gen"] = [
            f"{l}_{'?' if pd.isna(g) else int(g)}"
            for l, g in zip(cpu_df["cpu_line"], cpu_df["cpu_gen"])
        ]

        # 5. GPU repair & structured parsing
        gpu_df = pd.DataFrame(
            [
                parse_gpu_record(gn, go)
                for gn, go in zip(df["gpu_model_normalized"], df["gpu_model"])
            ],
            index=df.index,
        )
        out["gpu_model_clean"] = gpu_df["gpu_model_clean"].astype(str)
        out["gpu_type"] = gpu_df["gpu_type"].astype(str)
        out["gpu_brand"] = gpu_df["gpu_brand"].astype(str)
        out["gpu_is_discrete"] = gpu_df["gpu_is_discrete"].astype(np.int8)
        out["gpu_series_gen"] = gpu_df["gpu_series_gen"].astype(float)
        out["gpu_series_tier"] = gpu_df["gpu_series_tier"].astype(float)
        out["gpu_is_ti_super"] = gpu_df["gpu_is_ti_super"].astype(np.int8)
        out["apple_gpu_cores"] = gpu_df["apple_gpu_cores"].astype(float)

        # Smart pre-imputation VRAM rules:
        # - Recover explicit VRAM hint from GPU text (e.g. '6GB GDDR7') if missing
        # - Set 0 ONLY for confirmed integrated/Apple GPUs (NEVER for discrete or missing GPUs)
        vram = df["gpu_vram_gb"].astype(float).copy()
        vram = vram.where(vram.notna(), gpu_df["vram_hint"])
        is_confirmed_non_discrete = (
            vram.isna()
            & (out["gpu_is_discrete"] == 0)
            & out["gpu_type"].isin(["integrated", "apple"])
        )
        vram.loc[is_confirmed_non_discrete] = 0.0

        # 6. Base hardware numerical columns
        out["ram_gb"] = df["ram_gb"].astype(float)
        out["ssd_gb"] = ssd
        out["hdd_gb"] = hdd
        out["gpu_vram_gb"] = vram
        out["screen_size_in"] = df["screen_size_in"].astype(float)
        out["screen_width_px"] = df["screen_width_px"].astype(float)
        out["screen_height_px"] = df["screen_height_px"].astype(float)
        return out

    def fit(self, X: pd.DataFrame, y: Any = None) -> LaptopPreprocessor:
        """Fit all imputation statistics and categorical encoders strictly on train."""
        if self.filter_train_errors:
            df_fit, self.filter_stats_ = self.filter_training_rows(X)
        else:
            df_fit = X[RAW_16_COLS].copy().reset_index(drop=True)
            self.filter_stats_ = {
                "n_initial": int(len(df_fit)),
                "n_total_removed": 0,
                "n_remaining": int(len(df_fit)),
            }

        st = self._extract_stateless(df_fit)

        # 1. Discrete GPU VRAM hierarchical imputer (strictly from discrete GPUs with VRAM > 0)
        disc = st[(st["gpu_is_discrete"] == 1) & (st["gpu_vram_gb"] > 0)]
        self.vram_by_model_: dict[str, float] = (
            disc.groupby("gpu_model_clean")["gpu_vram_gb"].median().to_dict()
        )
        self.vram_by_series_: dict[tuple[str, float, float], float] = (
            disc.groupby(["gpu_brand", "gpu_series_gen", "gpu_series_tier"])["gpu_vram_gb"]
            .median()
            .to_dict()
        )
        self.vram_disc_global_: float = float(disc["gpu_vram_gb"].median())

        # 2. Hardware numeric hierarchical medians: (is_new, brand_clean) -> is_new -> global
        self.hw_med_cb_: dict[str, dict[tuple[int, str], float]] = {}
        self.hw_med_c_: dict[str, dict[int, float]] = {}
        self.hw_med_g_: dict[str, float] = {}
        for col in self.HW_NUM_COLS:
            self.hw_med_cb_[col] = (
                st.groupby(["is_new", "brand_clean"])[col].median().dropna().to_dict()
            )
            self.hw_med_c_[col] = st.groupby("is_new")[col].median().dropna().to_dict()
            self.hw_med_g_[col] = float(st[col].median())

        # 3. CPU numeric hierarchical medians: (is_new, cpu_line) -> is_new -> global
        self.cpu_med_cl_: dict[str, dict[tuple[int, str], float]] = {}
        self.cpu_med_c_: dict[str, dict[int, float]] = {}
        self.cpu_med_g_: dict[str, float] = {}
        for col in self.CPU_NUM_COLS:
            self.cpu_med_cl_[col] = (
                st.groupby(["is_new", "cpu_line"])[col].median().dropna().to_dict()
            )
            self.cpu_med_c_[col] = st.groupby("is_new")[col].median().dropna().to_dict()
            self.cpu_med_g_[col] = float(st[col].median())

        # 4. Apple GPU cores imputer
        apple_rows = st[(st["cpu_is_apple_silicon"] == 1) & st["apple_gpu_cores"].notna()]
        self.apple_cores_by_tier_: dict[str, float] = (
            apple_rows.groupby("cpu_line_tier")["apple_gpu_cores"].median().dropna().to_dict()
        )
        self.apple_cores_global_: float = (
            float(apple_rows["apple_gpu_cores"].median()) if len(apple_rows) > 0 else 10.0
        )

        # 5. Rare-category grouping vocabularies
        b_vc = st["brand_clean"].value_counts()
        self.brand_keep_: set[str] = set(b_vc[b_vc >= self.min_brand_freq].index)
        l_vc = st["cpu_line"].value_counts()
        self.cpu_line_keep_: set[str] = set(l_vc[l_vc >= self.min_cpu_line_freq].index)

        st_grouped = st.copy()
        st_grouped["brand_grouped"] = st_grouped["brand_clean"].where(
            st_grouped["brand_clean"].isin(self.brand_keep_), "Other"
        )
        st_grouped["cpu_line_grouped"] = st_grouped["cpu_line"].where(
            st_grouped["cpu_line"].isin(self.cpu_line_keep_), "Other"
        )

        # 6. Frequency & deterministic Ordinal ID maps for high-cardinality columns
        self.freq_maps_: dict[str, dict[str, float]] = {}
        self.ord_maps_: dict[str, dict[str, int]] = {}
        n_rows = float(len(st_grouped))
        for col in self.FREQ_ENCODE_COLS:
            vc = st_grouped[col].value_counts()
            self.freq_maps_[col] = {str(k): float(v) / n_rows for k, v in vc.items()}
            ordered_vals = sorted(vc.index, key=lambda x: (-int(vc[x]), str(x)))
            self.ord_maps_[col] = {str(v): idx for idx, v in enumerate(ordered_vals)}

        # 7. One-Hot fixed sorted vocabularies
        self.ohe_vocab_: dict[str, list[str]] = {
            col: sorted(st_grouped[col].astype(str).unique().tolist())
            for col in self.OHE_COLS
        }

        self.is_fitted_ = True
        # Dry-run on fitted train to capture canonical schema and prune constant / duplicate columns
        full_train_feats = self._transform_core(df_fit)
        kept_cols: list[str] = []
        seen_sigs: set[bytes] = set()
        self.dropped_redundant_cols_: list[str] = []
        for col in full_train_feats.columns:
            arr = full_train_feats[col].to_numpy()
            if pd.Series(arr).nunique(dropna=False) <= 1:
                self.dropped_redundant_cols_.append(col)
                continue
            sig = arr.astype(np.float64).tobytes()
            if sig in seen_sigs:
                self.dropped_redundant_cols_.append(col)
                continue
            seen_sigs.add(sig)
            kept_cols.append(col)
        self.feature_columns_: list[str] = kept_cols
        return self

    def _transform_core(self, df_in: pd.DataFrame) -> pd.DataFrame:
        """Transform raw 16-column DataFrame into numeric feature matrix (0 NaN, 0 Inf)."""
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("LaptopPreprocessor must be fitted before calling transform().")

        df = self._extract_stateless(df_in)

        # 1. Impute missing VRAM for discrete GPUs
        m_dv = (df["gpu_is_discrete"] == 1) & df["gpu_vram_gb"].isna()
        if m_dv.any():
            filled_vram = []
            for mod, gb, sg, st_val in zip(
                df.loc[m_dv, "gpu_model_clean"],
                df.loc[m_dv, "gpu_brand"],
                df.loc[m_dv, "gpu_series_gen"],
                df.loc[m_dv, "gpu_series_tier"],
            ):
                val = self.vram_by_model_.get(mod)
                if val is None or np.isnan(val):
                    val = self.vram_by_series_.get((gb, sg, st_val))
                if val is None or np.isnan(val):
                    val = self.vram_disc_global_
                filled_vram.append(val)
            df.loc[m_dv, "gpu_vram_gb"] = filled_vram

        # 2. Impute remaining hardware numerics hierarchically
        for col in self.HW_NUM_COLS:
            na_mask = df[col].isna()
            if na_mask.any():
                vals = []
                for inew, br in zip(df.loc[na_mask, "is_new"], df.loc[na_mask, "brand_clean"]):
                    val = self.hw_med_cb_[col].get((int(inew), str(br)))
                    if val is None or np.isnan(val):
                        val = self.hw_med_c_[col].get(int(inew))
                    if val is None or np.isnan(val):
                        val = self.hw_med_g_[col]
                    vals.append(val)
                df.loc[na_mask, col] = vals

        # 3. Impute CPU numerics hierarchically
        for col in self.CPU_NUM_COLS:
            na_mask = df[col].isna()
            if na_mask.any():
                vals = []
                for inew, cl in zip(df.loc[na_mask, "is_new"], df.loc[na_mask, "cpu_line"]):
                    val = self.cpu_med_cl_[col].get((int(inew), str(cl)))
                    if val is None or np.isnan(val):
                        val = self.cpu_med_c_[col].get(int(inew))
                    if val is None or np.isnan(val):
                        val = self.cpu_med_g_[col]
                    vals.append(val)
                df.loc[na_mask, col] = vals

        # 4. Impute Apple GPU cores (0 for non-Apple)
        df.loc[df["cpu_is_apple_silicon"] == 0, "apple_gpu_cores"] = 0.0
        na_apple = (df["cpu_is_apple_silicon"] == 1) & df["apple_gpu_cores"].isna()
        if na_apple.any():
            df.loc[na_apple, "apple_gpu_cores"] = [
                self.apple_cores_by_tier_.get(str(t), self.apple_cores_global_)
                for t in df.loc[na_apple, "cpu_line_tier"]
            ]

        # 5. Derived numeric features (computed post-imputation for strict algebraic consistency)
        df["total_storage_gb"] = df["ssd_gb"] + df["hdd_gb"]
        df["has_hdd"] = (df["hdd_gb"] > 0).astype(np.int8)
        df["screen_megapixels"] = (df["screen_width_px"] * df["screen_height_px"]) / 1e6
        df["screen_aspect_ratio"] = df["screen_width_px"] / np.maximum(
            df["screen_height_px"], 1.0
        )
        df["screen_ppi"] = np.sqrt(
            df["screen_width_px"] ** 2 + df["screen_height_px"] ** 2
        ) / np.maximum(df["screen_size_in"], 1.0)

        # 6. Rare-category grouping
        df["brand_grouped"] = df["brand_clean"].where(
            df["brand_clean"].isin(self.brand_keep_), "Other"
        )
        df["cpu_line_grouped"] = df["cpu_line"].where(
            df["cpu_line"].isin(self.cpu_line_keep_), "Other"
        )

        # 7. Frequency + Ordinal ID + One-Hot encoding
        base_num = df.drop(columns=list(self.INTERMEDIATE_STR_COLS)).copy()
        encoded_cols: dict[str, Any] = {}

        for col in self.FREQ_ENCODE_COLS:
            encoded_cols[f"{col}_freq"] = (
                df[col].astype(str).map(self.freq_maps_[col]).fillna(0.0).round(6)
            )
            encoded_cols[f"{col}_ord_id"] = (
                df[col].astype(str).map(self.ord_maps_[col]).fillna(-1).astype(np.int32)
            )

        for col in self.OHE_COLS:
            series_str = df[col].astype(str)
            for cat_val in self.ohe_vocab_[col]:
                safe_name = re.sub(r"[^0-9A-Za-z]+", "_", cat_val).strip("_")
                encoded_cols[f"ohe_{col}_{safe_name}"] = (series_str == cat_val).astype(np.int8)

        out = pd.concat([base_num, pd.DataFrame(encoded_cols, index=df.index)], axis=1)

        # Round continuous floats for clean deterministic serialization
        for col in ("screen_megapixels", "screen_aspect_ratio", "screen_ppi"):
            out[col] = out[col].round(6)

        return out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform any split (valid/test/inference) without dropping rows."""
        df_clean = X[RAW_16_COLS].copy().reset_index(drop=True)
        feat_df = self._transform_core(df_clean)
        feat_df = feat_df[self.feature_columns_]

        if self.include_targets:
            feat_df = feat_df.copy()
            feat_df["price_vnd"] = df_clean["price_vnd"].astype(np.int64)
            feat_df["log_price_vnd"] = np.log1p(df_clean["price_vnd"].astype(float)).round(8)
        return feat_df

    def fit_transform_train(self, df_train: pd.DataFrame) -> pd.DataFrame:
        """Fit on train (with optional error filtering) and return preprocessed train."""
        self.fit(df_train)
        if self.filter_train_errors:
            df_filtered, _ = self.filter_training_rows(df_train)
        else:
            df_filtered = df_train[RAW_16_COLS].copy().reset_index(drop=True)
        return self.transform(df_filtered)


# =============================================================================
# 6. End-to-End Pipeline Runner & Reproducibility Verification
# =============================================================================

def run_full_pipeline(
    dataset_dir: Path,
    anomaly_out_dir: Path,
    preprocessed_out_dir: Path,
    filter_train_errors: bool = True,
) -> dict[str, Any]:
    """Run anomaly detection (valid/test) and preprocessing (train/valid/test)."""
    train_raw = load_raw_csv(dataset_dir / "train.csv")
    valid_raw = load_raw_csv(dataset_dir / "valid.csv")
    test_raw = load_raw_csv(dataset_dir / "test.csv")

    # 1. Anomaly detection (thresholds fit strictly on train)
    detector = AnomalyDetector().fit(train_raw)
    train_anom = detector.detect(train_raw, "train")
    valid_anom = detector.detect(valid_raw, "valid")
    test_anom = detector.detect(test_raw, "test")

    valid_anom_path = anomaly_out_dir / "valid_anomalies.csv"
    test_anom_path = anomaly_out_dir / "test_anomalies.csv"
    save_deterministic_csv(valid_anom, valid_anom_path)
    save_deterministic_csv(test_anom, test_anom_path)

    # 2. Preprocessing pipeline (fit strictly on train)
    preprocessor = LaptopPreprocessor(
        filter_train_errors=filter_train_errors,
        min_brand_freq=15,
        min_cpu_line_freq=15,
        include_targets=True,
    )
    train_proc = preprocessor.fit_transform_train(train_raw)
    valid_proc = preprocessor.transform(valid_raw)
    test_proc = preprocessor.transform(test_raw)

    # 3. Hard integrity assertions before exporting
    for name, df_p in (("train", train_proc), ("valid", valid_proc), ("test", test_proc)):
        assert list(df_p.columns) == list(train_proc.columns), f"Column mismatch in {name}"
        n_na = int(df_p.isna().sum().sum())
        assert n_na == 0, f"Found {n_na} NaN values in preprocessed {name}"
        num_vals = df_p.to_numpy(dtype=float)
        assert np.isfinite(num_vals).all(), f"Found non-finite values in preprocessed {name}"

    assert len(valid_proc) == len(valid_raw), "Valid row count must be preserved 100%"
    assert len(test_proc) == len(test_raw), "Test row count must be preserved 100%"

    train_out = preprocessed_out_dir / "train.csv"
    valid_out = preprocessed_out_dir / "valid.csv"
    test_out = preprocessed_out_dir / "test.csv"
    save_deterministic_csv(train_proc, train_out)
    save_deterministic_csv(valid_proc, valid_out)
    save_deterministic_csv(test_proc, test_out)

    hashes = {
        "valid_anomalies.csv": sha256_file(valid_anom_path),
        "test_anomalies.csv": sha256_file(test_anom_path),
        "preprocessed_dataset/train.csv": sha256_file(train_out),
        "preprocessed_dataset/valid.csv": sha256_file(valid_out),
        "preprocessed_dataset/test.csv": sha256_file(test_out),
    }

    return {
        "detector": detector,
        "preprocessor": preprocessor,
        "train_anom": train_anom,
        "valid_anom": valid_anom,
        "test_anom": test_anom,
        "train_proc": train_proc,
        "valid_proc": valid_proc,
        "test_proc": test_proc,
        "hashes": hashes,
    }


def verify_reproducibility(dataset_dir: Path, reference_hashes: dict[str, str]) -> bool:
    """Re-run full pipeline into an isolated temp directory and verify exact SHA-256 match."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        res2 = run_full_pipeline(
            dataset_dir=dataset_dir,
            anomaly_out_dir=tmp_path,
            preprocessed_out_dir=tmp_path / "preprocessed_dataset",
        )
        for key, ref_hash in reference_hashes.items():
            if res2["hashes"][key] != ref_hash:
                raise AssertionError(
                    f"Reproducibility check FAILED for {key}: {res2['hashes'][key]} != {ref_hash}"
                )
    return True


def main(argv: list[str] | None = None) -> None:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Run reproducible anomaly detection and preprocessing pipeline."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=base_dir / "dataset",
        help="Directory containing train.csv, valid.csv, test.csv",
    )
    parser.add_argument(
        "--anomaly-out-dir",
        type=Path,
        default=base_dir,
        help="Output directory for valid_anomalies.csv and test_anomalies.csv",
    )
    parser.add_argument(
        "--preprocessed-out-dir",
        type=Path,
        default=base_dir / "preprocessed_dataset",
        help="Output directory for preprocessed train/valid/test CSVs",
    )
    parser.add_argument(
        "--verify-reproducibility",
        action="store_true",
        help="Run a second isolated execution and assert 100%% SHA-256 match.",
    )
    args = parser.parse_args(argv)

    res = run_full_pipeline(
        dataset_dir=args.dataset_dir,
        anomaly_out_dir=args.anomaly_out_dir,
        preprocessed_out_dir=args.preprocessed_out_dir,
    )

    print("=== ANOMALY DETECTION SUMMARY (fit strictly on train) ===")
    for name, df_a, total in (
        ("train (check)", res["train_anom"], 11877),
        ("valid", res["valid_anom"], len(res["valid_proc"])),
        ("test", res["test_anom"], len(res["test_proc"])),
    ):
        sev = df_a["severity"].value_counts().to_dict()
        print(
            f"  {name:14s}: {len(df_a):4d} / {total:5d} ({len(df_a)/total*100:4.1f}%) | "
            f"error={sev.get('error', 0)}, mild={sev.get('mild', 0)}, watch={sev.get('watch', 0)}"
        )

    print("\n=== TRAIN ROW FILTERING STATS ===")
    for k, v in res["preprocessor"].filter_stats_.items():
        print(f"  {k}: {v}")

    print("\n=== PREPROCESSED DATASET SHAPES ===")
    print(f"  train: {res['train_proc'].shape}")
    print(f"  valid: {res['valid_proc'].shape}")
    print(f"  test : {res['test_proc'].shape}")
    print(f"  feature_count: {len(res['preprocessor'].feature_columns_)} (+ 2 target cols)")

    print("\n=== SHA-256 CHECKSUMS ===")
    for k, h in res["hashes"].items():
        print(f"  {k:34s}: {h}")

    if args.verify_reproducibility:
        verify_reproducibility(args.dataset_dir, res["hashes"])
        print("\n[REPRODUCIBILITY] PASS — 100% bit-for-bit SHA-256 match across 2 independent runs.")


if __name__ == "__main__":
    main()
