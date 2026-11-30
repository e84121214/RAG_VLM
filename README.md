# RAG_VLM

本地文件檢索實驗：比較 BM25、BGE-M3 語義檢索及 RRF 混合檢索。
目前功能為找回原文與評估來源排名，尚未接入生成式回答模型。

自行操作實驗：請看 [實驗操作手冊](docs/實驗操作手冊.md)，包含完整指令、參數預設值、程式位置、IDE偵錯與重跑範圍。

## 資料夾導覽

| 資料夾 | 用途 |
|---|---|
| `data/raw/` | 原始報告 PDF、DWG 台帳圖與測試照片 |
| `data/processed/` | 報告 Markdown、分章 PDF；不改寫原始資料 |
| `data/testsets/` | 測試題、標準答案與來源行號 |
| `src/` | 本地檢索、向量建立及排名報告匯出程式 |
| `tests/` | 程式的離線檢查 |
| `outputs/01_主實驗/` | 題庫／chunking 分類，每輪比較三種檢索方法 |
| `outputs/02_RRF調參/` | 固定兩路候選，比較 RRF 常數與權重 |
| `outputs/03_單方法評估/` | 單一方法、單一條件的成績紀錄 |
| `outputs/04_跨條件比較/` | 題庫或 chunking 的跨輪比較 |
| `outputs/05_案例分析/` | 原文頁面、個案分析與詞項加分 |
| `outputs/90_歷史封存/` | 重分類前原檔 ZIP 與新舊路徑對照 |
| `outputs/vlm/` | 保存的 VLM 測試輸出 |
| `docs/technical/` | Code 節點等技術文件 |
| `docs/diagrams/` | 工作流與架構圖 |
| `docs/progress/` | 工作進度、接續筆記 |
| `meetings/` | 按日期分類的簡報、報告及會前準備 |
| `archive/` | 舊建置工具、驗證中間檔、預覽及初始化範例 |
| `models/` | 已下載的本地模型權重 |
| `.document-cache/` | 向量索引與工具快取 |
| `.venv/` | uv 管理的 Python 環境 |

`pyproject.toml`、`uv.lock`、`.python-version`、`.gitignore` 和本說明保留於根目錄，供 uv 與 Git 使用。

## 實驗結果入口

先開 `outputs/00_結果導覽.html`。各輪依題庫、片段大小與重疊分類；中文檔名標示固定條件與比較項目。
新舊路徑對照在 `outputs/90_歷史封存/20261122_新舊路徑對照.md`，重分類前原檔完整保留在同目錄 ZIP。
既有程式與題庫位置不變，無需重新下載模型或重建現有索引。

## 平常怎麼執行

在專案根目錄執行。`--testset` 選的是問句清單，三份題庫都搜尋同一份報告。

| 題庫 | 路徑 |
|---|---|
| 原始 v1 | `data/testsets/rag_testset_v1.md` |
| 口語 v1 | `data/testsets/rag_testset_colloquial_v1.md` |
| 口語 v2 | `data/testsets/rag_testset_colloquial_v2.md` |

### 主實驗：固定題庫與 chunking，比較三種檢索方法

```powershell
# 3000 字元、重疊 500，使用既有預設索引
uv run python src/bge_local.py rankings --testset data/testsets/rag_testset_colloquial_v2.md

# 1500 字元、重疊 250；索引存在且驗證相符時重用
uv run python src/bge_local.py chunk-experiment --size 1500 --overlap 250 --testset data/testsets/rag_testset_colloquial_v2.md
```

兩個指令使用相同分類與報告格式，均輸出到：

```text
outputs/01_主實驗/題庫_口語v2/片段1500字_重疊250/執行時間/
  固定_口語v2_1500字_重疊250_RRF60與1比1_比較檢索方法.html
  固定_口語v2_1500字_重疊250_RRF60與1比1_比較檢索方法.md
  固定_口語v2_1500字_重疊250_RRF60與1比1_比較檢索方法.json
```

3000／500 的結果同理存於 `片段3000字_重疊500`。每次執行會建立不同時間資料夾，不覆寫前次。

- `.html`：主要閱讀入口，包含整體指標、逐題排名、Hit／RR、各路候選全文與 RRF 加分。
- `.md`：純文字總表，方便整理報告。
- `.json`：完整資料及設定，供後續程式重算與個案分析。

不需另跑三次 `eval`。無 `--baseline` 的 chunking 實驗不再產生重複的 `summary`。
若提供 `--baseline` 與某份完整排名 JSON，跨 chunking 比較會另存 `04_跨條件比較`，並驗證文件與題庫 SHA 相同。
歷史檔可能因換行格式不同而被嚴格 SHA 檢查拒絕，此時先分別產出主實驗，核對問句與來源後再整理跨輪比較。

固定設定：BGE-M3、每路候選 20、RRF c=60、BM25：語義權重 1:1，指標截至前 10 名。
`chunk-experiment` 的大小與重疊只作用於當次程序，不改下一次 `rankings` 的 3000／500 預設。

### RRF 調參：固定候選，比較常數與權重

```powershell
uv run python src/bge_local.py fusion-experiment --rankings "剛產生的完整排名JSON路徑"
```

請將引號內換成 `01_主實驗` 內實際的 `.json` 完整路徑。
結果存於 `outputs/02_RRF調參/題庫_版本/片段大小字_重疊長度/執行時間/`。
中文檔名標示「固定…每路20名_比較RRF常數與權重」。只重算同一批候選，沒有重新 embedding。
目前比較 c=60／10 與權重 1:1／2:1，共四組，不會自動套用較佳參數至日常檢索。

### 單方法評估

```powershell
uv run python src/bge_local.py eval --mode semantic --testset data/testsets/rag_testset_colloquial_v2.md
```

結果存於 `outputs/03_單方法評估/題庫_版本/片段大小字_重疊長度/方法_語義/執行時間/`。
單題 RR@10 是首次命中名次的倒數，前十名外為 0；MRR@10 是所有可評分題目的平均。
預設也有時間資料夾，不覆寫前次。`src/local_rag.py eval` 的 BM25 結果使用同一分類。

`eval --output 某檔案.json` 仍明確覆寫到指定檔案，不使用預設分類；只有需要自訂輸出時才使用。
三個報告指令的 `--output-dir` 現在代表「結果根目錄」，其下仍自動建立相同中文分類。

### 單題檢索與離線檢查

```powershell
uv run python src/bge_local.py retrieve "鄭子寮雨季積水的原因？" --mode hybrid -k 5
uv run python src/local_rag.py retrieve "鄭子寮雨季積水的原因？" -k 5
uv run python -m unittest discover -s tests
```

單題 `retrieve` 只顯示結果，沒有另存實驗報告。
使用 `uv run python src/bge_local.py` 以沿用專案環境，避免直接執行腳本時使用另一組套件依賴。

## 模型與文件向量

這台電腦已下載模型並建立索引，整理資料夾後不需重新下載或重建。
只有模型或實際切塊內容改變時，才需要重新建立索引：

```powershell
uv run python src/bge_local.py index
```

GitHub 保存程式、環境設定、模型版本紀錄、測試集、目前使用的報告 Markdown，以及 `outputs/` 的實驗輸出。
模型權重、來源 PDF、研究文件、簡報及本機快取不納入此 repository。

新電腦下載專案後，先以 `uv sync` 建立套件環境，再執行：

```powershell
uv run python src/bge_local.py download
uv run python src/bge_local.py index
```

模型為 `BAAI/bge-m3`，固定 revision 為 `5617a9f61b028005a4858fdac845db406aefb181`。
這個版本取自本機下載的 Hugging Face metadata，並記錄在 `src/bge_local.py`，下載時會使用同一版本。
報告語料路徑設定在 `src/local_rag.py` 的 `DOCUMENT`。

## 閱讀結果與歷史紀錄

- `outputs/00_結果導覽.html` 會在新結果產生後更新，連到每輪實驗與個案分析。
- 片段編號只在同一組 chunking 內有效，跨組使用原文行號比對。
- 命中依標準來源行號交集判定，不代表完整回答；原始題庫 Q25–Q30 不納入24題指標。
- 舊檔缺少的 chunking 或方法標成「未記錄」，不靠不可靠的檔名猜測。
- 調整題庫、來源標註或程式後，舊報告不會自動重算；每次重跑都保留新的獨立紀錄。
- 重分類只改存放方式與報告呈現，沒有重新執行模型或修改既有分數、排名與片段全文。

上方導覽也包含本機使用的資料夾；不在 GitHub 保存範圍內的資料夾，下載專案後不會出現。

## 獨立 reranker 實驗

`src/reranker_local.py` 與 RAG 主程式分開執行，讀取既有 `rankings` JSON，
不重建 embedding 或改動原排名檔。模型為 `BAAI/bge-reranker-v2-m3`。
使用現有 Transformers／PyTorch 套件，不需新增依賴。

在專案目錄執行一次下載（需要網路）：

```powershell
uv run python src/reranker_local.py download
```

模型存到 `models/bge-reranker-v2-m3/`，`download_manifest.json` 記錄下載的 commit 與檔案 SHA256。
之後的 `run` 僅讀本地模型，並核對雜湊。另一台電腦如需同版本，使用 `download --revision 該commit`。

讀取三份題庫各自最新的 1500／250 排名檔，一次比較：

```powershell
$snapshots = @("原始v1", "口語v1", "口語v2") | ForEach-Object {
    $folder = "outputs/01_主實驗/題庫_$_/片段1500字_重疊250"
    $file = Get-ChildItem -LiteralPath $folder -Recurse -Filter *.json |
        Sort-Object FullName -Descending | Select-Object -First 1
    if (-not $file) { throw "找不到 $_ 的1500/250排名檔" }
    $file.FullName
}
uv run python src/reranker_local.py run @snapshots
```

先看 `$snapshots` 可確認本次讀取哪些檔案；也能直接把指定 JSON 路徑放在 `run` 後。
上面依既有時間資料夾名稱選最新檔；重現某次實驗時，請改用該次報告記錄的完整來源路徑。
只跑個案可加 `--questions Q17 Q23`，檔名會標示子集，不當作完整24題結果。

固定條件為「所選題庫、chunking、BM25前20＋語義前20的去重聯集」，最多40段。
同一聯集比較原 RRF（c=60、W=1:1）、指定參數 RRF（預設 c=10、W=2:1）與 reranker；另列 BM25、語義對照。
reranker 對問句與每段全文重新打分，不先截取 RRF 前20名，也不把 RRF 分數加進 reranker 分數。
因此調整 RRF 參數只影響 RRF 對照，不影響 reranker 的候選與分數。

```powershell
uv run python src/reranker_local.py run --help
# 自訂 RRF 對照（兩路權重均需大於0）
uv run python src/reranker_local.py run "來源排名檔.json" --rrf-constant 10 --rrf-weights 2 1
```

預設 batch_size=1、CUDA可用就使用GPU（FP16），否則CPU（FP32）。可用 `--device cpu` 或 `--batch-size 2` 調整。
問句與全文合計的 token 上限預設8192，超過立即停止，不會默默截斷；這與1500字元是不同單位。
分數採 raw logit，僅作排序，不能解讀成答案正確機率。推論過程不讀取參考答案或標準行號；行號只用在評分。

結果保存到 `outputs/06_重排序實驗/題庫_版本/片段大小字_重疊長度/執行時間/`：

- HTML：整體指標、各題 Hit／RR、完整候選名次及可展開全文。
- JSON：模型版本、來源路徑與雜湊、完整分數與名次、輸入token數。
- Markdown：整體指標及逐題首次命中名次。

終端也逐題顯示 Hit@1/3/5/10、RR@10，最後列整體平均。
「完整候選中的首次命中名次」會保留第11名以後的值，但這些在 Hit@10／MRR@10 均算0。
無標準來源題目仍可重排，不納入指標；沿用原行號評分，因此Q17的替代證據問題仍需人工判讀。
每次執行均建立新資料夾，並更新 `outputs/00_結果導覽.html`。
