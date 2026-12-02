"""Refine the existing normalized laptop CSV while preserving source row indices."""

import argparse
import csv
import re
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path


SOURCE_COLUMNS = (
    "price_vnd", "brand", "cpu_model", "cpu_model_normalized", "ram_gb",
    "ssd_gb", "hdd_gb", "gpu_model", "gpu_model_normalized", "screen_size_in",
    "screen_width_px", "screen_height_px", "condition_type", "cosmetic_condition",
    "cosmetic_condition_group",
)
VRAM = "gpu_vram_gb"
OUTPUT_COLUMNS = list(SOURCE_COLUMNS)
OUTPUT_COLUMNS.insert(OUTPUT_COLUMNS.index("gpu_model_normalized") + 1, VRAM)
AUDIT_COLUMNS = ["orig_row_index", "status", "column", "before", "after", "reason"]
MISSING = "NaN"
STORAGE_MAP = dict(zip(
    ("1000", "2000", "3000", "4000", "6000", "8000"),
    ("1024", "2048", "3072", "4096", "6144", "8192"),
))
APPLE = re.compile(r"(?:Apple\s+)?M\d+(?:\s+(?:Pro|Max|Ultra))?", re.I)
DISCRETE = re.compile(
    r"\b(?:GeForce\s+)?(?:(?:RTX|GTX|GT)\s*\d{3,4}(?:\s*(?:Ti(?:\s+SUPER)?|SUPER))?"
    r"|(?:RTX\s+|Quadro\s+)[ATPM]\d{3,4}|MX\s*\d{3}[A-Z]?"
    r"|(?:Intel\s+)?Arc\s+[AB]\d{3}M?"
    r"|(?:Radeon\s+)?(?:RX\s*\d{3,4}(?:\s*(?:XTX|XT|M|S))?|Radeon\s+Pro\s+\w+))\b",
    re.I,
)
INTEGRATED = re.compile(
    r"\b(?:Intel\s+(?:(?:Iris\s+Xe|UHD|HD|Arc)(?:\s+Graphics)?(?:\s+\d{3,4}[A-Z]?)?"
    r"|Graphics)(?:\s+tích\s+hợp)?|AMD\s+Radeon(?:\s+\d{3}M)?\s+Graphics"
    r"|(?:Qualcomm\s+)?Adreno(?:\s+\d{3,4})?)\b",
    re.I,
)
CAPACITY = re.compile(r"(?<![\w.])\d+(?:\.\d+)?\s*(?:GB|MB)\b", re.I)
NON_DEDICATED = re.compile(r"\b(?:shared|unified|system memory|RAM|chia sẻ|hợp nhất)\b", re.I)
CAPACITY_LIMIT = re.compile(r"\b(?:up to|tối đa)\s+\d+(?:\.\d+)?\s*(?:GB|MB)\b", re.I)
RTX_ADA = re.compile(r"\bRTX\s+(500|1000|2000|4000)\s+Ada\b", re.I)
MAX_Q = re.compile(r"\bMax[- ]Q\b", re.I)
INTEGRATED_MODEL = re.compile(
    r"(?:Intel\s+(?:Iris\s+Xe|UHD|HD|Arc|Graphics)|Iris\s+Xe\s+Graphics|"
    r"UHD\s+Graphics|(?:AMD\s+)?Radeon\s+(?:610|660|680|740|760|780|820|840|860|880|890)M|"
    r"(?:Qualcomm\s+)?Adreno)(?:\s+Graphics)?(?:\s+\d{3}[A-Z]?)?",
    re.I,
)
INTEGRATED_DESCRIPTION = re.compile(r"\b(?:integrated|onboard)\b|\btích hợp\b(?!\s+AI)", re.I)
POSSIBLE_DISCRETE = re.compile(
    r"\b(?:GeForce|NVIDIA|Quadro|Radeon\s+Pro|dedicated|discrete|card rời|GPU rời|"
    r"Arc\s+[AB]\d{3}M?)\b",
    re.I,
)
LEGACY_DISCRETE_VRAM = re.compile(
    r"\b(?:Radeon\s+5[23]0|Quadro\s+M1000M)\s+(\d+)\s*GB\s+GDDR5\b",
    re.I,
)
METADATA = re.compile(
    r"\b(?:NVIDIA|AMD|Quadro|GeForce|Laptop|GPU|Graphics|dedicated|of|"
    r"GDDR\dX?|SDRAM|VRAM|AI|TOPS|Max(?:imum)?\s+Graphics\s+Power|"
    r"Bus\s+Width|Boost\s+Clock|MHz|GHz|bit|integrated|shared|unified|memory|chia sẻ|hợp nhất)\b|"
    r"\d+(?:\.\d+)?\s*(?:W|MHz|GHz|(?:AI\s+)?TOPS|[- ]*bit)\b",
    re.I,
)


def clean(value):
    normalized = " ".join(unicodedata.normalize("NFC", value).split())
    return "" if normalized.casefold() in {"", "nan"} else normalized


def normalize_cpu(row):
    raw = clean(row["cpu_model"])
    current = clean(row["cpu_model_normalized"])
    if re.match(r"Intel Core Ultra 9[ -]+290HX Plus\b", raw, re.I):
        return "Intel Core Ultra 9 290HX Plus"
    if re.match(r"Intel (?:Core\s+m[35]\b|Celeron\s+M1000\b)", raw, re.I):
        return raw
    if re.search(r"\b\d{4,5}[A-Z0-9]*/\d{4,5}[A-Z0-9]*\b", raw, re.I):
        return raw
    apple = (
        APPLE.fullmatch(raw)
        or re.match(r"(?:Chip\s+|CPU\s+)?(Apple\s+M\d+(?:\s+(?:Pro|Max|Ultra))?)\b", raw, re.I)
        or re.match(r"(M\d+(?:\s+(?:Pro|Max|Ultra))?)\s+\d+\s*(?:lõi|nhân|cores?)\b", raw, re.I)
    )
    if apple or APPLE.fullmatch(current):
        if apple and row["brand"].casefold() == "apple" and clean(row["screen_size_in"]) not in {"12", "12.0"}:
            model = apple.group(1) if apple.lastindex else apple.group()
            return "Apple " + re.sub(r"^Apple\s+", "", model, flags=re.I).title()
        return MISSING
    return current or MISSING


def discrete_name(token):
    token = re.sub(r"^GeForce\s+", "", token, flags=re.I).upper()
    token = re.sub(r"^(RTX|GTX|GT|MX|RX)\s*(?=\d)", r"\1 ", token)
    token = re.sub(r"(?<=\d)\s*TI\b", " Ti", token)
    if token.startswith(("RADEON", "RX ")):
        token = re.sub(r"^RADEON\b", "Radeon", token)
        return ("AMD " if token.startswith("Radeon") else "AMD Radeon ") + token
    if token.startswith(("QUADRO", "RTX A")):
        return "NVIDIA " + token.replace("QUADRO", "Quadro")
    if re.match(r"(?:INTEL )?ARC ", token):
        return "Intel Arc " + token.rsplit(" ", 1)[-1]
    return "NVIDIA GeForce " + token


def normalize_gpu(row):
    raw = clean(row["gpu_model"])
    current = clean(row["gpu_model_normalized"])
    # Some scraped descriptions concatenate GDDR6 with the next GPU vendor.
    raw = re.sub(r"(GDDR\dX?)(?=AMD|Intel|NVIDIA)", r"\1 ", raw, flags=re.I)
    discrete = list(DISCRETE.finditer(raw))
    integrated = [
        part for part in INTEGRATED.finditer(raw)
        if not any(part.start() < match.end() and match.start() < part.end() for match in discrete)
    ]
    apple_gpu = bool(
        row["brand"].casefold() == "apple"
        and APPLE.fullmatch(row["cpu_model_normalized"])
        and re.match(r"(?:(?:Apple\s+)?GPU\s+)?\d+\s*(?:lõi|nhân|core[s]?)\b", raw, re.I)
    )
    residual = METADATA.sub("", CAPACITY.sub("", INTEGRATED.sub("", DISCRETE.sub("", raw))))
    fully_parsed = not re.search(r"[\w]", residual)
    if fully_parsed and (discrete or integrated):
        names = [discrete_name(match.group()) for match in discrete]
        names.extend(re.sub(r"\s+tích\s+hợp$", "", match.group(), flags=re.I) for match in integrated)
        current = " + ".join(dict.fromkeys(names))
    ada = RTX_ADA.search(raw)
    if ada and current == f"NVIDIA GeForce RTX {ada[1]}":
        current = f"NVIDIA RTX {ada[1]} Ada Generation"
    if MAX_Q.search(raw) and current and not MAX_Q.search(current):
        current += " Max-Q"
    if not discrete:
        legacy_vram = LEGACY_DISCRETE_VRAM.search(raw)
        if legacy_vram and not NON_DEDICATED.search(raw) and len(CAPACITY.findall(raw)) == 1:
            return current or MISSING, str(int(legacy_vram[1])), ""
        only_integrated = integrated and fully_parsed and (not CAPACITY.search(raw) or NON_DEDICATED.search(raw))
        explicitly_integrated = (
            not POSSIBLE_DISCRETE.search(raw)
            and not CAPACITY.search(raw)
            and (INTEGRATED_DESCRIPTION.search(raw) or INTEGRATED_MODEL.fullmatch(raw.strip(" :")))
        )
        return current or MISSING, "0" if apple_gpu or only_integrated or explicitly_integrated else MISSING, ""
    if len(discrete) != 1:
        return current or MISSING, MISSING, "Có nhiều GPU rời trong mô tả."
    match = discrete[0]
    following = [part.start() for part in integrated if part.start() > match.end()]
    preceding = [part.end() for part in integrated if part.end() < match.start()]
    segment = raw[max(preceding, default=0):min(following, default=len(raw))]
    if NON_DEDICATED.search(segment) or CAPACITY_LIMIT.search(segment):
        return current or MISSING, MISSING, "Mô tả có bộ nhớ chia sẻ, bộ nhớ hệ thống hoặc dung lượng tối đa."
    values = set()
    for number, unit in re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(GB|MB)\b(?!\s*/\s*s\b)", segment, re.I):
        amount = float(number) / (1024 if unit.upper() == "MB" else 1)
        if amount > 0:
            values.add(amount)
    if len(values) != 1:
        reason = "Mô tả có nhiều dung lượng VRAM khác nhau." if values else ""
        return current or MISSING, MISSING, reason
    return current or MISSING, format(values.pop(), ".12g"), ""


def transform(rows):
    audit = []
    first_seen = {}
    for index, row in enumerate(rows):
        original = row.copy()

        def record(status, column, before, after, reason):
            audit.append(dict(zip(AUDIT_COLUMNS, (index, status, column, before, after, reason))))

        def update(column, value, reason):
            before = row.get(column, "")
            if before != value:
                row[column] = value
                record("changed", column, before, value, reason)

        update("cpu_model_normalized", normalize_cpu(row), "Chuẩn hóa theo hãng và mã trong mô tả CPU gốc.")
        if row["cpu_model_normalized"] == MISSING and clean(row["cpu_model"]):
            record("review", "cpu_model_normalized", row["cpu_model"], MISSING,
                   "Mô tả CPU cần đối chiếu với hãng và cấu hình máy.")
        gpu, vram, reason = normalize_gpu(row)
        update("gpu_model_normalized", gpu, "Chuẩn hóa tên GPU và tách thông số mô tả.")
        update(VRAM, vram, "Trích bộ nhớ riêng từ mô tả GPU hoặc ghi trạng thái thiếu.")
        if reason:
            record("review", VRAM, "", vram, reason)

        width = clean(row["screen_width_px"])
        height = clean(row["screen_height_px"])
        if width and height:
            w, h = int(width), int(height)
            if w < h:
                update("screen_width_px", height, "Đưa cạnh dài của độ phân giải lên trước.")
                update("screen_height_px", width, "Đưa cạnh ngắn của độ phân giải xuống sau.")
            if not 1.3 <= max(w, h) / min(w, h) <= 2:
                record("review", "screen_width_px", f"{width} × {height}", "", "Tỷ lệ màn hình cần đối chiếu.")
        for column in ("ssd_gb", "hdd_gb"):
            if row[column] in STORAGE_MAP:
                update(column, STORAGE_MAP[row[column]], "Thống nhất mốc dung lượng theo quy ước gom nhóm.")

        price = int(row["price_vnd"])
        if (
            (row["condition_type"] == "new" and price < 3_000_000)
            or (row["condition_type"] == "used" and price <= 4_900_000
                and clean(original["cpu_model_normalized"]).casefold() == "apple m1")
            or (3_000_000 <= price <= 4_490_000 and re.search(r"RTX\s*(3060|4060|5070)\b", gpu, re.I))
        ):
            record("review", "price_vnd", row["price_vnd"], "", "Giá cần đối chiếu tin đăng.")
        if row["brand"].casefold() == "intel":
            record("review", "brand", row["brand"], "", "Cần xác minh hãng máy.")
        if not any(clean(row[key]) for key in ("cpu_model", "ram_gb", "ssd_gb", "gpu_model", "screen_size_in")):
            record("review", "", "", "", "Thiếu đồng thời năm thông số phần cứng chính.")
        key = tuple(row[column] for column in OUTPUT_COLUMNS)
        if key in first_seen:
            record("review", "", "", "", f"Trùng bản ghi đã chuẩn hóa ở dòng {first_seen[key]}.")
        else:
            first_seen[key] = index
    return audit


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def stage_csv(path, columns, rows):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False,
    ) as handle:
        stage = Path(handle.name)
        try:
            writer = csv.DictWriter(handle, columns)
            writer.writeheader()
            writer.writerows(rows)
        except Exception:
            handle.close()
            stage.unlink()
            raise
    return stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    if args.audit.resolve() in {args.input.resolve(), args.output.resolve()}:
        parser.error("--audit must differ from both data paths")

    source_columns, source = read_csv(args.input)
    if source_columns not in (list(SOURCE_COLUMNS), OUTPUT_COLUMNS):
        parser.error("CSV schema does not match the expected normalized laptop columns")
    rows = [row.copy() for row in source]
    audit = transform(rows)
    again = [row.copy() for row in rows]
    transform(again)
    if again != rows:
        raise ValueError("Normalization is not idempotent")

    staged = stage_csv(args.output, OUTPUT_COLUMNS, rows)
    staged_audit = None
    try:
        columns, saved = read_csv(staged)
        mutable = {"cpu_model_normalized", "gpu_model_normalized", "ssd_gb", "hdd_gb",
                   "screen_width_px", "screen_height_px"}
        unchanged = set(SOURCE_COLUMNS) - mutable
        if columns != OUTPUT_COLUMNS or saved != rows or len(saved) != len(source):
            raise ValueError("Written CSV does not match validated normalization output")
        if any(old[key] != new[key] for old, new in zip(source, saved) for key in unchanged):
            raise ValueError("Source values or row order changed")
        staged_audit = stage_csv(args.audit, AUDIT_COLUMNS, audit)
        staged_audit.replace(args.audit)
        staged.replace(args.output)
    finally:
        staged.unlink(missing_ok=True)
        if staged_audit is not None:
            staged_audit.unlink(missing_ok=True)
    print(f"Rows: {len(rows)}")
    print("Changes:", dict(Counter(item["column"] for item in audit if item["status"] == "changed")))
    print("VRAM:", dict(Counter("missing" if row[VRAM] == MISSING else
                                "zero" if row[VRAM] == "0" else "positive" for row in rows)))


if __name__ == "__main__":
    main()
