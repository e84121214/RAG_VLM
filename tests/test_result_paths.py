"""Output routing and archived-result migration checks; all offline."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import bge_local
import fusion_experiment
import result_paths


class OutputChecks(unittest.TestCase):
    def test_axes_and_reruns_and_unknown_metadata(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            root = Path(folder)
            data = {"testset": r"C:\old\rag_testset_colloquial_v2.md",
                    "chunking": {"size_chars": 1500, "overlap_chars": 250}}
            a = result_paths.result_path("main", data, root)
            b = result_paths.result_path("main", data, root)
            self.assertNotEqual(a.parent, b.parent)
            self.assertIn("01_主實驗/題庫_口語v2/片段1500字_重疊250", a.as_posix())
            self.assertIn("比較檢索方法", a.name)
            a.write_text(json.dumps(data), encoding="utf-8")
            a.with_suffix(".html").write_text("report", encoding="utf-8")
            result_paths.update_index(root)
            self.assertIn(a.with_suffix(".html").relative_to(root).as_posix(),
                          (root / "00_結果導覽.html").read_text(encoding="utf-8"))
            old = result_paths.result_path("eval", {"mode": "semantic"}, root)
            self.assertIn("未記錄", old.name)
            self.assertIn("方法語義", old.name)

    def test_eval_default_records_actual_mode_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            root = Path(folder)
            testset = root / "rag_testset_colloquial_v1.md"
            testset.write_text("| Q01 | 問題 | 答案 | 快取第 1–2 行 |", encoding="utf-8")
            with patch.object(result_paths, "ROOT", root), \
                    patch.object(bge_local, "retrieve", return_value=[{"start_line": 1, "end_line": 2}]), \
                    contextlib.redirect_stdout(io.StringIO()):
                bge_local.evaluate(testset, "semantic")
                bge_local.evaluate(testset, "semantic")
            paths = list((root / "03_單方法評估").rglob("*.json"))
            self.assertEqual(len(paths), 2)
            for p in paths:
                d = json.loads(p.read_bytes())
                self.assertEqual(d["mode"], "semantic")
                self.assertEqual(d["chunking"]["size_chars"], 3000)

    def test_rrf_replay_is_separate_and_keeps_source_identity(self):
        passages = [{"start": i, "chunk_id": f"C{i:03d}", "start_line": i+1,
                     "end_line": i+1, "rank": i+1, "text": str(i)} for i in range(20)]
        snapshot = {"schema_version": 1, "pool_per_method": 20,
                    "testset": "rag_testset_colloquial_v2.md",
                    "chunking": {"size_chars": 1500, "overlap_chars": 250},
                    "questions": [{"id": "Q01", "question": "問題", "gold_lines": [1, 1],
                                   "bm25": passages, "semantic": passages}]}
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            root = Path(folder)
            source = root / "snapshot.json"
            source.write_text(json.dumps(snapshot), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                path = fusion_experiment.run_experiment(source, root)
            self.assertIn("02_RRF調參/題庫_口語v2/片段1500字_重疊250", path.as_posix())
            d = json.loads(path.read_bytes())
            self.assertEqual(d["snapshot_file"], str(source.resolve()))
            self.assertEqual(len(d["trials"]), 4)

