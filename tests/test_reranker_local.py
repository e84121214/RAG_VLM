"""Frozen candidates, score order, cutoff, provenance, and reports; no network/model."""

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import reranker_local as rerank


def snapshot():
    def passage(i, rank):
        return dict(start=i * 100, end=i * 100 + 80, start_line=i * 10 + 1,
                    end_line=i * 10 + 9, text=f"完整候選全文 <{i}>", chunk_id=f"C{i:03}", rank=rank)
    q = dict(id="Q23", question="要怎麼通知居民？", gold_lines=[251, 259],
             reference="參考答案", source="來源")
    q["bm25"] = [passage(i, rank) for rank, i in enumerate(range(20), 1)]
    q["semantic"] = [passage(i, rank) for rank, i in enumerate(range(10, 30), 1)]
    return dict(schema_version=1, pool_per_method=20, testset="rag_testset_colloquial_v2.md",
                chunking=dict(size_chars=1500, overlap_chars=250), questions=[q])


class RerankerChecks(unittest.TestCase):
    def test_union_scores_cutoff_and_reports(self):
        data = snapshot()
        before = copy.deepcopy(data)

        def score(question, texts):
            self.assertEqual(question, "要怎麼通知居民？")
            self.assertEqual(len(texts), 30)  # NOT RRF top20.
            self.assertEqual(len(set(texts)), 30)
            return [10.0 if text == "完整候選全文 <25>" else 0.0 for text in texts], [25] * 30

        with contextlib.redirect_stdout(io.StringIO()):
            result = rerank.compare(data, score)
        self.assertEqual(data, before)
        self.assertEqual(result["questions"][0]["candidates"][0]["chunk_id"], "C025")
        self.assertEqual(result["runs"]["reranker"]["metrics"]["mrr@10"], 1)
        self.assertIsNone(result["runs"]["semantic"]["ranks"]["Q23"])  # rank16 counts zero.
        self.assertEqual(result["questions"][0]["first_source_overlap_rank"]["semantic"], 16)
        self.assertEqual([p["start"] for p in result["questions"][0]["candidates"]][1:],
                         sorted(p["start"] for p in result["questions"][0]["candidates"][1:]))
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            result.update(testset=data["testset"], chunking=data["chunking"], rrf_constant=10,
                          rrf_weights=[2, 1], question_filter=["Q23"])
            with contextlib.redirect_stdout(io.StringIO()):
                a = rerank.save(result, Path(folder))
                b = rerank.save(result, Path(folder))
            self.assertNotEqual(a, b)
            self.assertIn("06_重排序實驗", str(a))
            self.assertIn("僅Q23", a.name)
            page = a.with_suffix(".html").read_text(encoding="utf-8")
            self.assertIn("&lt;25&gt;", page)
            self.assertIn('id="Q23"', page)
            self.assertEqual(len(json.loads(a.read_bytes())["questions"][0]["candidates"]), 30)
            self.assertIn(a.with_suffix(".html").relative_to(folder).as_posix(),
                          (Path(folder) / "00_結果導覽.html").read_text(encoding="utf-8"))

    def test_reject_inconsistent_input_and_invalid_scores(self):
        data = snapshot()
        data["questions"][0]["semantic"][0]["text"] = "被改動的片段"
        with self.assertRaisesRegex(ValueError, "不一致"):
            rerank.compare(data, lambda *_: self.fail("invalid input reached model"))
        with self.assertRaisesRegex(ValueError, "數值無效"):
            rerank.compare(snapshot(), lambda _, texts: ([float("nan")] * len(texts), [1] * len(texts)))
        with self.assertRaisesRegex(ValueError, "不存在"):
            rerank.compare(snapshot(), lambda *_: None, question_filter=["Q17"])


if __name__ == "__main__":
    unittest.main()
