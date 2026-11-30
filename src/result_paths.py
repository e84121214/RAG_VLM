"""Shared result names and a local HTML entry point; no retrieval logic."""

import html
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "outputs"
CATEGORIES = {"main": "01_主實驗", "fusion": "02_RRF調參", "eval": "03_單方法評估",
              "comparison": "04_跨條件比較", "case": "05_案例分析", "rerank": "06_重排序實驗"}
METHODS = {"bm25": "BM25", "semantic": "語義", "hybrid": "混合"}


def timestamp():
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")


def safe_name(value):
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(value)).strip(" .") or "未記錄"


def testset_label(testset):
    stem = Path(str(testset).replace("\\", "/")).stem
    return {"rag_testset_v1": "原始v1", "rag_testset_colloquial_v1": "口語v1",
            "rag_testset_colloquial_v2": "口語v2"}.get(stem, safe_name(stem))


def result_path(kind, data, output_root=None, stamp=None, *, allow_existing=False):
    root = Path(output_root) if output_root is not None else ROOT
    label = testset_label(data.get("testset", "未記錄"))
    chunk = data.get("chunking") or {}
    size, overlap = chunk.get("size_chars", "未記錄"), chunk.get("overlap_chars", "未記錄")
    condition = f"{size}字_重疊{overlap}"
    fixed = f"固定_{label}_{condition}"
    if kind == "main":
        title = f"{fixed}_RRF60與1比1_比較檢索方法"
        variable = "檢索方法：BM25、語義、混合"
    elif kind == "fusion":
        title = f"{fixed}_每路20名_比較RRF常數與權重"
        variable = "RRF 常數與 BM25：語義權重；使用同一份候選"
    elif kind == "rerank":
        constant = data.get("rrf_constant", 10)
        weights = data.get("rrf_weights", [2, 1])
        title = f"{fixed}_每路20名聯集_RRF{constant:g}與{weights[0]:g}比{weights[1]:g}_比較RRF與reranker"
        if data.get("question_filter"):
            title += "_僅" + "與".join(data["question_filter"])
        variable = "同一候選聯集：原RRF、指定參數RRF、reranker；另列兩路檢索對照"
    else:
        method = METHODS.get(data.get("mode"), "未記錄")
        title = f"{fixed}_方法{method}_單次評估"
        variable = "單一條件紀錄，未在檔案內比較變因"
    folder = root / CATEGORIES[kind] / f"題庫_{label}" / f"片段{condition}"
    if kind == "eval":
        folder /= f"方法_{METHODS.get(data.get('mode'), '未記錄')}"
    folder /= stamp or timestamp()
    folder.mkdir(parents=True, exist_ok=allow_existing)
    data["organization"] = {"category": kind, "title": title, "variable": variable,
                            "fixed": {"testset": label, "chunking": chunk},
                            "output_root": str(root.resolve())}
    return folder / f"{title}.json"


def update_index(output_root=None):
    root = Path(output_root) if output_root is not None else ROOT
    root.mkdir(parents=True, exist_ok=True)
    esc = lambda x: html.escape(str(x), quote=True)
    sections = []
    for kind, folder in CATEGORIES.items():
        rows = []
        for p in sorted((root / folder).rglob("*.json"), reverse=True):
            data = json.loads(p.read_bytes())
            org = data.get("organization")
            if not org:
                continue
            links = []
            for ext, label in ((".html", "閱讀報告"), (".md", "文字總表"), (".json", "資料")):
                target = p.with_suffix(ext)
                if target.exists():
                    links.append(f'<a href="{esc(target.relative_to(root).as_posix())}">{label}</a>')
            rows.append(f'<tr><td>{esc(data.get("created_at", data.get("date", "舊紀錄")))}</td>'
                        f'<td>{esc(org["title"])}</td><td>{esc(org["variable"])}</td>'
                        f'<td>{"　".join(links)}</td></tr>')
        # Case notes and historic cross-condition tables need no new JSON schema.
        if kind in ("comparison", "case"):
            for p in sorted((root / folder).rglob("*.md")):
                if not p.with_suffix(".json").exists() or not json.loads(p.with_suffix(".json").read_bytes()).get("organization"):
                    rows.append(f'<tr><td>整理筆記</td><td>{esc(p.stem)}</td><td>既有結果分析，未重跑模型</td>'
                                f'<td><a href="{esc(p.relative_to(root).as_posix())}">閱讀</a></td></tr>')
        sections.append(f'<h2>{esc(folder)}</h2><table><tr><th>時間</th><th>固定條件與比較項目</th>'
                        f'<th>操縱／比較變因</th><th>檔案</th></tr>{"".join(rows)}</table>')
    page = '''<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>實驗結果導覽</title>
    <style>body{font:17px/1.6 "Microsoft JhengHei",sans-serif;margin:32px;color:#263844}
    table{border-collapse:collapse;width:100%}td,th{border:1px solid #c6d2da;padding:10px;text-align:left}
    th{background:#dbe7ed}a{color:#17648a}td{overflow-wrap:anywhere}</style>
    <h1>實驗結果導覽</h1><p>主實驗按題庫、片段大小與重疊分類，每輪報告比較三種檢索方法。
    RRF 調參固定兩路候選。單方法評估另列。日期資料夾代表不同執行，不覆寫舊結果。</p>
    <p><a href="分類說明.md">分類與執行說明</a>　<a href="90_歷史封存/">歷史封存</a></p>'''
    (root / "00_結果導覽.html").write_text(page + "".join(sections) + "</html>", encoding="utf-8")
