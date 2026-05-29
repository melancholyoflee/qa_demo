---
title: QA DEMO
sdk: gradio
sdk_version: 6.14.0
app_file: app.py
pinned: false
---

# AI 線上客服系統

這是一個可部署到 Hugging Face Spaces 的 Gradio 線上客服 APP。使用者輸入問題後，系統會將問題轉成詞向量，透過 Supabase `pgvector` 搜尋最相近的 QA 資料，並以聊天對話形式回覆。

## 功能

- 使用 Gradio Blocks 建立自訂頁面
- 仿聊天對話氣泡介面
- 使用 `sentence-transformers` 產生問題詞向量
- 使用 Supabase RPC `match_qa` 查詢相似問題
- 適合 Hugging Face Spaces 部署

## 專案檔案

```text
app.py
requirements.txt
README.md
```

若需要重新匯入 QA 資料，可另外保留並執行 `ingest.py`。

## Hugging Face Spaces 部署

1. 建立新的 Hugging Face Space。
2. SDK 選擇 `Gradio`。
3. 上傳以下檔案：
   - `app.py`
   - `requirements.txt`
   - `README.md`
4. 到 Space 的 `Settings` > `Variables and secrets` 新增：
   - `SUPABASE_URL`
   - `SUPABASE_ANON_KEY`
   - `EMBEDDING_MODEL`，可不填，預設使用 `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
   - `MATCH_COUNT`，可不填，預設 `3`
   - `MATCH_THRESHOLD`，可不填，預設 `0.35`
5. 確認 Supabase 已建立 `qa_items` 資料表與 `match_qa` RPC function。

## 本機執行

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

啟動後開啟：

```text
http://127.0.0.1:7860
```

## 使用提醒

此模型僅供教學展示。若要用於正式客服情境，建議定期更新知識庫、加入人工審核流程，並針對回答品質與資料安全進行測試。
