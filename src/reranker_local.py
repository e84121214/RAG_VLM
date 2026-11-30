"""Independent cross-encoder experiment over saved rankings; never rebuilds embeddings."""

import argparse
import hashlib
import html
import json
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from bge_local import fuse
from fusion_experiment import first_hit, metrics
from result_paths import ROOT, result_path, update_index

MODEL_ID = "BAAI/bge-reranker-v2-m3"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models/bge-reranker-v2-m3"
LABELS = {"bm25": "BM25", "semantic": "語義", "rrf_original": "RRF c=60、W=1:1",
          "rrf_selected": "指定參數 RRF", "reranker": "reranker"}


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(model_dir, revision=None):
    from huggingface_hub import HfApi, snapshot_download

    revision = HfApi().model_info(MODEL_ID, revision=revision or "main").sha
    print(f"下載 {MODEL_ID}，revision={revision}", flush=True)
    snapshot_download(MODEL_ID, revision=revision, local_dir=model_dir,
                      allow_patterns=["config.json", "tokenizer*", "special_tokens_map.json",
                                      "sentencepiece.bpe.model", "model.safetensors", "README.md"])
    manifest = {"model_id": MODEL_ID, "revision": revision,
                "files": {p.name: {"size": p.stat().st_size,
                                    "sha256": file_hash(p)}
                          for p in model_dir.iterdir() if p.is_file() and p.name != "download_manifest.json"}}
    (model_dir / "download_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"模型已保存：{model_dir}")


def validate(snapshot):
    if snapshot.get("schema_version") != 1 or snapshot.get("pool_per_method") != 20:
        raise ValueError("需要 rankings 的 schema_version=1、每路20名 JSON。")
    if not snapshot.get("questions"):
        raise ValueError("來源排名檔沒有題目。")
    seen = set()
    for q in snapshot["questions"]:
        if q["id"] in seen:
            raise ValueError(f"重複題號：{q['id']}")
        seen.add(q["id"])
        gold = q["gold_lines"]
        if gold is not None and (len(gold) != 2 or not 1 <= gold[0] <= gold[1]):
            raise ValueError(f"{q['id']} 標準行號無效。")
        shared = {}
        for method in ("bm25", "semantic"):
            rows = q[method]
            if (len(rows) != 20 or len({p["start"] for p in rows}) != 20
                    or [p["rank"] for p in rows] != list(range(1, 21))):
                raise ValueError(f"{q['id']} {method} 需20個不重複、依序排列的候選。")
            for p in rows:
                if not p.get("text") or p["start_line"] > p["end_line"]:
                    raise ValueError(f"{q['id']} 候選全文或行號缺漏。")
                identity = tuple(p[k] for k in ("text", "end", "start_line", "end_line", "chunk_id"))
                if p["start"] in shared and shared[p["start"]] != identity:
                    raise ValueError(f"{q['id']} 兩路的同一片段內容不一致。")
                shared[p["start"]] = identity


def load_scorer(model_dir, device, batch_size, max_length):
    # Direct Transformers inference keeps tokenization explicit: no query/passage truncation.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not (model_dir / "download_manifest.json").exists():
        raise ValueError("找不到模型下載紀錄；請先執行 download。")
    manifest = json.loads((model_dir / "download_manifest.json").read_bytes())
    for name, info in manifest["files"].items():
        path = model_dir / name
        if not path.is_file() or path.stat().st_size != info["size"] or file_hash(path) != info["sha256"]:
            raise ValueError(f"模型檔案與下載紀錄不符：{name}；請重新download。")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    capacity = model.config.max_position_embeddings - model.config.pad_token_id - 1
    if max_length > capacity:
        raise ValueError(f"max-length 不可大於模型容量 {capacity}。")
    device = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    model.to(device)
    if device.startswith("cuda"):
        model.half()
    model.eval()
    print(f"reranker：{model_dir}；裝置：{device}；batch_size={batch_size}", flush=True)

    def score(question, passages):
        scores, lengths = [], []
        for offset in range(0, len(passages), batch_size):
            texts = passages[offset:offset + batch_size]
            encoded = tokenizer([question] * len(texts), texts, truncation=False, padding=True,
                                return_tensors="pt")
            counts = encoded["attention_mask"].sum(dim=1).tolist()
            if max(counts) > max_length:
                raise ValueError(f"問句＋全文共 {max(counts)} tokens，超過 {max_length}；未截斷，實驗停止。")
            with torch.inference_mode():
                values = model(**encoded.to(device)).logits.flatten().float().cpu().tolist()
            scores.extend(values)
            lengths.extend(counts)
        return scores, lengths

    return score, {**manifest, "device": device, "dtype": str(next(model.parameters()).dtype),
                   "batch_size": batch_size, "max_length": max_length, "truncation": False,
                   "score_type": "raw_logit", "torch": torch.__version__,
                   "transformers": transformers.__version__}


def compare(snapshot, score, constant=10, weights=(2, 1), question_filter=None):
    validate(snapshot)
    if (not math.isfinite(constant) or constant < 0 or len(weights) != 2
            or any(not math.isfinite(w) or w <= 0 for w in weights)):
        raise ValueError("RRF常數需有限且非負，兩路權重需有限且大於0，以保留完整候選聯集。")
    requested = set(question_filter or [])
    if requested - {q["id"] for q in snapshot["questions"]}:
        raise ValueError("指定題號不存在於來源排名檔。")
    runs = {key: {} for key in LABELS}
    questions = []
    for q in snapshot["questions"]:
        if requested and q["id"] not in requested:
            continue
        original = fuse([q["bm25"], q["semantic"]], pool=20, constant=60, weights=[1, 1])
        selected = fuse([q["bm25"], q["semantic"]], pool=20, constant=constant, weights=weights)
        candidates = []
        for p in original:
            row = {k: p[k] for k in ("chunk_id", "start", "end", "start_line", "end_line", "text")}
            for method in ("bm25", "semantic"):
                row[f"{method}_rank"] = next((x["rank"] for x in q[method] if x["start"] == p["start"]), None)
            row["rrf_original_rank"] = len(candidates) + 1
            row["rrf_selected_rank"] = next(i for i, x in enumerate(selected, 1) if x["start"] == p["start"])
            row["rrf_original_score"] = p["score"]
            row["rrf_selected_score"] = selected[row["rrf_selected_rank"] - 1]["score"]
            row["source_overlap"] = (p["start_line"] <= q["gold_lines"][1]
                                     and p["end_line"] >= q["gold_lines"][0]) if q["gold_lines"] else None
            candidates.append(row)
        values, lengths = score(q["question"], [p["text"] for p in candidates])
        if len(values) != len(candidates) or len(lengths) != len(candidates) or not all(math.isfinite(v) for v in values):
            raise ValueError("模型回傳的分數數量或數值無效。")
        for p, value, length in zip(candidates, values, lengths):
            p.update(reranker_score=float(value), pair_tokens=int(length))
        candidates.sort(key=lambda p: (-p["reranker_score"], p["start"]))
        for rank, p in enumerate(candidates, 1):
            p["reranker_rank"] = rank
        full_ranks = {}
        for key in LABELS:
            ordered = sorted((p for p in candidates if p[f"{key}_rank"] is not None),
                             key=lambda p: p[f"{key}_rank"])
            full_ranks[key] = next((p[f"{key}_rank"] for p in ordered if p["source_overlap"]), None)
            if q["gold_lines"]:
                runs[key][q["id"]] = first_hit(ordered, q["gold_lines"])
        questions.append({**{k: q[k] for k in ("id", "question", "gold_lines", "reference", "source")},
                          "first_source_overlap_rank": full_ranks, "candidates": candidates})
        detail = "；".join(f"{LABELS[key]} rank={full_ranks[key] or '候選內無來源'} "
                           f"Hit@1/3/5/10={'/'.join(str(int(bool(runs[key][q['id']] and runs[key][q['id']] <= k))) for k in (1, 3, 5, 10))} "
                           f"RR@10={1 / runs[key][q['id']] if runs[key][q['id']] else 0:.3f}"
                           for key in LABELS) if q["gold_lines"] else "無標準來源，不計分"
        print(f"{q['id']}（聯集{len(candidates)}段）：{detail}", flush=True)
    if not questions:
        raise ValueError("沒有可重排的題目。")
    return {"questions": questions, "scored_questions": len(runs["reranker"]),
            "unscored_questions": [q["id"] for q in questions if q["gold_lines"] is None],
            "runs": {k: {"ranks": r, "metrics": metrics(r) if r else None}
                                               for k, r in runs.items()}}


def save(result, output_root):
    path = result_path("rerank", result, output_root)
    write_reports(result, path)
    update_index(output_root)
    print(f"已保存：{path.with_suffix('.html')}", flush=True)
    return path


def write_reports(result, path):
    title = result["organization"]["title"]
    columns = ["Hit@1", "Hit@3", "Hit@5", "Hit@10", "MRR@10"]
    labels = {**LABELS, "rrf_selected": f"RRF c={result['rrf_constant']}、W={':'.join(map(str, result['rrf_weights']))}"}
    count_note = f"本輪{len(result['questions'])}題，{result['scored_questions']}題計分；無標準來源題號：{', '.join(result['unscored_questions']) or '無'}。"
    lines = [f"# {title}", "", "同一候選聯集重排，標準來源以行號重疊評分；未入前10名的 RR@10 為0。" + count_note,
             "", "| 方法 | " + " | ".join(columns) + " |", "|---|" + "---|" * 5]
    for key, run in result["runs"].items():
        m = run["metrics"]
        cells = [f"{m[x.lower()]:.3f}" for x in columns] if m else ["未評分"] * 5
        lines.append("| " + " | ".join([labels[key], *cells]) + " |")
    print("\n" + "\n".join(lines[4:]), flush=True)
    esc = lambda value: html.escape(str(value), quote=True)
    sections = []
    for q in result["questions"]:
        ranks = "；".join(f"{labels[k]}：{r if r else '聯集／候選內無標準來源'}" for k, r in q["first_source_overlap_rank"].items())
        passages = []
        for p in q["candidates"]:
            passages.append(f'<details><summary>reranker #{p["reranker_rank"]} · {esc(p["chunk_id"])} · '
                            f'{p["start_line"]}–{p["end_line"]}行 · 分數 {p["reranker_score"]:.6f} · '
                            f'{"標準行號重疊" if p["source_overlap"] else "未重疊"}</summary>'
                            f'<p>BM25 #{p["bm25_rank"]}｜語義 #{p["semantic_rank"]}｜'
                            f'原RRF #{p["rrf_original_rank"]}｜指定RRF #{p["rrf_selected_rank"]}｜'
                            f'{p["pair_tokens"]} tokens</p><pre>{esc(p["text"])}</pre></details>')
        per_question = '<table><tr><th>方法</th><th>完整候選內首次命中名次</th>' + ''.join(f'<th>{c}</th>' for c in columns[:-1]) + '<th>RR@10</th></tr>'
        for key, rank in q["first_source_overlap_rank"].items():
            counted = rank if rank and rank <= 10 else None
            cells = [str(int(bool(counted and counted <= k))) for k in (1, 3, 5, 10)] + [f'{1 / counted if counted else 0:.3f}']
            if q["gold_lines"] is None:
                cells = ["不計分"] * 5
            per_question += f'<tr><td>{esc(labels[key])}</td><td>{rank or "候選內無來源"}</td>' + ''.join(f'<td>{x}</td>' for x in cells) + '</tr>'
        sections.append(f'<section id="{esc(q["id"])}"><h2>{esc(q["id"])} · {esc(q["question"])}</h2>'
                        f'<p>標準行號：{esc(q["gold_lines"])}；首次重疊名次（完整候選）：{esc(ranks)}</p>'
                        + per_question + '</table>' + "".join(passages) + '</section>')
        lines.extend(["", f"## {q['id']}：{q['question']}", "", ranks])
    summary = '<table><tr><th>方法</th>' + ''.join(f'<th>{c}</th>' for c in columns) + '</tr>'
    for key, run in result["runs"].items():
        m = run["metrics"]
        summary += f'<tr><td>{esc(labels[key])}</td>' + ''.join(f'<td>{m[c.lower()]:.3f}</td>' if m else '<td>未評分</td>' for c in columns) + '</tr>'
    page = ('<!doctype html><html lang="zh-Hant"><meta charset="utf-8">'
            f'<title>{esc(title)}</title><style>body{{font:17px/1.7 "Microsoft JhengHei",sans-serif;max-width:1200px;margin:30px auto;padding:16px;color:#233d50}}'
            'td,th{border:1px solid #bdcbd4;padding:10px}table{border-collapse:collapse}summary{cursor:pointer}details{margin:14px 0}pre{white-space:pre-wrap;font:inherit;background:#f0f5f7;padding:16px}</style>'
            f'<h1>{esc(title)}</h1><p>{esc(count_note)}</p><p>每路前20名取聯集，不先截取RRF前20名。分數為raw logit，非答案正確機率。'
            '指標採原標準行號重疊；無標準來源題目不計分。完整名次與Hit@10不同，名次超過10仍計未命中。</p>'
            + summary + '</table><nav>' + '　'.join(f'<a href="#{esc(q["id"])}">{esc(q["id"])}</a>' for q in result['questions']) + '</nav>'
            + ''.join(sections) + '</html>')
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    path.with_suffix(".html").write_text(page, encoding="utf-8")
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="獨立 reranker：下載模型，或讀取既有排名 JSON 重排。")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    dl = commands.add_parser("download", help="下載一次並記錄模型revision與檔案雜湊")
    dl.add_argument("--revision", help="指定 Hugging Face commit；省略時解析目前main後固定commit下載")
    run = commands.add_parser("run", help="讀取一份或多份rankings JSON，離線重排並輸出對照")
    run.add_argument("rankings", type=Path, nargs="+")
    run.add_argument("--output-root", type=Path, default=ROOT)
    run.add_argument("--device", default="auto", help="auto、cpu或cuda:0")
    run.add_argument("--batch-size", type=int, default=1)
    run.add_argument("--max-length", type=int, default=8192, help="問句＋全文token上限；超過即停止，絕不截斷")
    run.add_argument("--rrf-constant", type=float, default=10)
    run.add_argument("--rrf-weights", type=float, nargs=2, default=[2, 1], metavar=("BM25", "SEMANTIC"))
    run.add_argument("--questions", nargs="+", help="只跑指定題號，例如 Q17 Q23；輸出標示為子集")
    args = parser.parse_args()
    if args.command == "download":
        download(args.model_dir, args.revision)
        return
    if args.batch_size < 1 or args.max_length < 1:
        parser.error("batch-size與max-length必須大於0")
    if (not math.isfinite(args.rrf_constant) or args.rrf_constant < 0
            or any(not math.isfinite(w) or w <= 0 for w in args.rrf_weights)):
        parser.error("RRF常數需有限且非負；兩路權重需有限且大於0")
    # Validate every source before loading a large model.
    sources = []
    for path in args.rankings:
        raw = path.read_bytes()
        snapshot = json.loads(raw)
        validate(snapshot)
        if args.questions and set(args.questions) - {q["id"] for q in snapshot["questions"]}:
            parser.error("指定題號不存在於來源排名檔")
        fuse([snapshot["questions"][0]["bm25"], snapshot["questions"][0]["semantic"]],
             constant=args.rrf_constant, weights=args.rrf_weights)
        sources.append((path, raw, snapshot))
    scorer, model_info = load_scorer(args.model_dir, args.device, args.batch_size, args.max_length)
    for path, raw, snapshot in sources:
        result = compare(snapshot, scorer, args.rrf_constant, args.rrf_weights, args.questions)
        result.update(schema_version=1, created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                      testset=snapshot["testset"], chunking=snapshot["chunking"],
                      source_file=str(path.resolve()), source_sha256=hashlib.sha256(raw).hexdigest(),
                      source_metadata={k: v for k, v in snapshot.items() if k not in ("questions", "evaluation", "organization")},
                      model=model_info, question_filter=args.questions,
                      candidate_policy="deduplicated union of BM25 top20 and semantic top20; no RRF prefilter",
                      rrf_constant=args.rrf_constant, rrf_weights=args.rrf_weights)
        save(result, args.output_root)


if __name__ == "__main__":
    main()
