"""One-time, offline migration of the pre-2026-11-22 output layout.

Creates an exact ZIP archive and a path/hash manifest before generating readable
copies. Does not delete source folders; removal is a separate verified step.
"""

import hashlib
import json
import re
import zipfile
from pathlib import Path
from urllib.parse import unquote

from export_rankings import save_reports
from fusion_experiment import render_report as render_fusion
from chunk_experiment import render_report as render_chunks
from result_paths import ROOT, CATEGORIES, result_path, update_index


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def run():
    root = ROOT.resolve()
    project = root.parent
    sources = sorted(p for name in ("analysis", "evaluations", "experiments", "rankings")
                     for p in (root / name).rglob("*") if p.is_file())
    sources += list(root.glob("*.log"))
    archive_dir = root / "90_歷史封存"
    archive_dir.mkdir(exist_ok=True)
    archive = archive_dir / "20261122_重分類前完整原檔.zip"
    original = {p: p.read_bytes() for p in sources}
    if not archive.exists():
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
            for p, raw in original.items():
                z.writestr(p.relative_to(root).as_posix(), raw)
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist()) == {p.relative_to(root).as_posix() for p in original}, "封存與來源清單不同"
        assert all(z.read(p.relative_to(root).as_posix()) == raw for p, raw in original.items())

    mapping, generated, snapshots, counts = {}, set(), {}, {}
    data = {p: json.loads(raw) for p, raw in original.items() if p.suffix == ".json"}

    def register(old, new, siblings=False):
        mapping[old] = new
        if siblings:
            for ext in (".html", ".md"):
                if old.with_suffix(ext) in original:
                    mapping[old.with_suffix(ext)] = new.with_suffix(ext)

    # Exact ranking payloads are shared, while all original renderings stay in ZIP.
    for p, d in data.items():
        if d.get("schema_version") != 1 or "rrf_comparison" not in (d.get("questions") or [{}])[0]:
            continue
        payload = {k: d.get(k) for k in ("questions", "chunking", "document_sha256",
                   "pool_per_method", "rrf_constant", "rrf_weights", "model_id", "model_revision")}
        key = digest(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode())
        if key in snapshots:
            target = snapshots[key]
        else:
            stamp = re.sub(r"[^0-9]", "", d["created_at"])[:20]
            target = result_path("main", d, root, stamp, allow_existing=True)
            d["migration"] = {"original_path": str(p), "original_sha256": digest(original[p])}
            if "derived_from_snapshot" in d:
                d["migration"]["derived_from_snapshot_original"] = d.pop("derived_from_snapshot")
            save_reports(d, target)
            generated.add(target)
            snapshots[key] = target
        register(p, target, True)
    counts["主實驗"] = len(snapshots)

    def resolve(value, owner=None):
        value = unquote(str(value)).replace("\\", "/")
        if "/outputs/" in value:
            candidate = root / value.split("/outputs/", 1)[1]
        elif value.startswith("outputs/"):
            candidate = project / value
        elif owner is not None and not re.match(r"^[A-Za-z]:|^/", value):
            candidate = owner.parent / value
        else:
            candidate = Path(value)
        candidate = candidate.resolve()
        if candidate in mapping:
            return mapping[candidate]
        # Some old cross-comparison sources stored a relative path without outputs/.
        matches = [target for old, target in mapping.items() if old.name == Path(value).name]
        return matches[0] if matches and len(set(matches)) == 1 else candidate

    def rewrite(value, owner):
        if isinstance(value, dict):
            return {k: v if k in ("migration", "organization") else rewrite(v, owner)
                    for k, v in value.items()}
        if isinstance(value, list):
            return [rewrite(v, owner) for v in value]
        if isinstance(value, str) and ("outputs/" in value.replace("\\", "/") or
                                      "outputs\\" in value):
            target = resolve(value, owner)
            if target.is_relative_to(root):
                return str(target)
        return value

    for p, d in data.items():
        if "trials" not in d or "snapshot_file" not in d:
            continue
        source = resolve(d["snapshot_file"], p)
        snapshot = json.loads(source.read_bytes())
        d.update(testset=snapshot["testset"], snapshot_file=str(source),
                 snapshot_original_sha256=d["snapshot_sha256"],
                 snapshot_sha256=digest(source.read_bytes()))
        target = result_path("fusion", d, root, re.sub(r"[^0-9]", "", d["created_at"])[:20], allow_existing=True)
        target.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        target.with_suffix(".html").write_text(render_fusion(d), encoding="utf-8")
        register(p, target, True)
        generated.add(target)

    # Legacy single-method files have no recorded chunking. Never infer it from a filename.
    for p, d in data.items():
        if p.parent.name != "evaluations":
            continue
        d["migration"] = {"original_path": str(p), "original_sha256": digest(original[p]),
                          "note": "舊檔未記錄的條件保留未記錄；模式以 JSON 內容為準"}
        target = result_path("eval", d, root, p.stem, allow_existing=True)
        target.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        mapping[p] = target
        generated.add(target)

    cross = root / CATEGORIES["comparison"]
    cases = root / CATEGORIES["case"] / "題庫_口語v2"
    for p, raw in original.items():
        if p in mapping or "analysis" not in p.parts:
            continue
        name = p.name
        if "chunking_review_20261115" in p.parts:
            if name.startswith("comparison_"):
                target = cross / "固定RRF60與1比1_比較題庫_chunking_檢索方法" / ("固定RRF60與1比1_比較三份題庫與兩組chunking" + p.suffix)
            else:
                target = cases / "固定口語v2_比較3000與1500" / (
                    "固定口語v2_比較3000與1500_Q06與Q23_" + ("數值明細" if p.suffix == ".json" else "案例說明") + p.suffix)
        elif "manual_review" in p.parts:
            labels = {"Q06_bm25_score_breakdown": "分析Q06_BM25詞項加分",
                      "Q06_Q23_Q17_review": "案例閱讀順序_Q06_Q23_Q17",
                      "Q06_Q23_Q17_RRF_fulltext": "比較Q06_Q23_Q17混合排名全文"}
            label = labels.get(p.stem, p.stem)
            target = cases / "固定口語v2_3000字_重疊500" / ("固定口語v2_3000字_" + label + p.suffix)
        elif name == "summary.json":
            target = cross / "固定3000字_重疊500_比較題庫與檢索方法" / "固定3000字_重疊500_比較三份題庫與三種方法.json"
        else:
            target = cross / "進度整理" / "20261114_進度統整與待辦.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        mapping[p] = target
        generated.add(target)

    for p, d in data.items():
        if "groups" not in d:
            continue
        ranking = resolve(d["ranking_snapshot"], p)
        if len(d["groups"]) == 1:
            register(p, ranking, True)  # Superseded by the complete, same-condition report.
            continue
        folder = cross / "固定原始v1_比較chunking與檢索方法" / p.parent.name
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "固定原始v1_比較chunking與三種檢索方法.json"
        register(p, target, True)
        d = rewrite(d, p)
        d["organization"] = {"category": "comparison", "title": target.stem,
                              "variable": "chunking；三種方法分別對照"}
        for group in d["groups"]:
            sp = Path(group["ranking_snapshot"])
            if sp.exists():
                group["snapshot_sha256"] = digest(sp.read_bytes())
        target.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        target.with_suffix(".html").write_text(render_chunks(d), encoding="utf-8")
        generated.add(target)

    # All new analysis references use actual relocated files. Original bytes remain in archive.
    for old, target in mapping.items():
        if target not in generated:
            continue
        if old.suffix == ".json" and target.suffix == ".json" and "analysis" in old.parts:
            d = rewrite(json.loads(target.read_bytes()), old)
            target.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        elif old.suffix in (".md", ".html") and "analysis" in old.parts:
            content = original[old].decode("utf-8-sig")
            def link(match):
                value = match[1]
                if value.startswith(("https:", "http:", "#", "data:")):
                    return match[0]
                path, sep, fragment = value.partition("#")
                dest = resolve(path.strip("<>"), old)
                return match[0].replace(value, dest.as_posix() + (sep + fragment if sep else ""))
            if old.suffix == ".md":
                content = re.sub(r"\]\(([^)]+)\)", link, content)
            else:
                content = re.sub(r'(?:href|src)="([^"]+)"', link, content)
            target.write_text(content, encoding="utf-8")

    records = []
    for p, raw in original.items():
        records.append({"old_path": str(p), "sha256": digest(raw),
                        "archive_entry": p.relative_to(root).as_posix(),
                        "new_path": str(mapping[p]) if p in mapping else None})
    manifest = {"archive": str(archive), "archive_sha256": digest(archive.read_bytes()),
                "original_file_count": len(original), "main_run_count": counts["主實驗"],
                "files": records}
    (archive_dir / "20261122_新舊路徑與雜湊對照.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (archive_dir / "20261122_新舊路徑對照.md").write_text(
        "# 新舊路徑對照\n\n原檔逐一核對 SHA-256 後完整封存於同目錄 ZIP。\n\n"
        + "\n".join(f"- `{p.relative_to(root)}`\n  - " +
                    (f"[新位置]({mapping[p].as_posix()})" if p in mapping else "僅封存（舊主控台紀錄）")
                    for p in original), encoding="utf-8")
    update_index(root)
    assert all(target.exists() for target in mapping.values())
    print(json.dumps({"archived_files": len(original), "main_runs": len(snapshots),
                      "mapped_files": len(mapping), "archive": str(archive)}, ensure_ascii=False))


if __name__ == "__main__":
    run()
