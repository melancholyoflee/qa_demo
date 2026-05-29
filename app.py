import os
from functools import lru_cache

import gradio as gr
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from supabase import create_client


# Load local .env settings during development.
# Hugging Face Spaces should use Settings > Variables and secrets instead.
load_dotenv()

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
MATCH_COUNT = int(os.getenv("MATCH_COUNT", "3"))
MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.35"))


def require_env(name: str) -> str:
    """Read a required environment variable and show a clear error if missing."""
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"缺少環境變數：{name}")
    return value


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load the embedding model once, then reuse it for every user query."""
    return SentenceTransformer(MODEL_NAME)


@lru_cache(maxsize=1)
def get_supabase_client():
    """Create the Supabase client used to call the vector search RPC."""
    supabase_key = os.getenv("SUPABASE_ANON_KEY") or os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    if not supabase_key:
        raise RuntimeError("缺少環境變數：SUPABASE_ANON_KEY")
    return create_client(require_env("SUPABASE_URL"), supabase_key)


def search_answer(question: str) -> str:
    """Embed the user question, search Supabase, and format the best answer."""
    question = question.strip()
    if not question:
        return "請先輸入想查詢的問題。"

    model = get_model()
    supabase = get_supabase_client()

    query_embedding = model.encode(question, normalize_embeddings=True).tolist()
    result = supabase.rpc(
        "match_qa",
        {
            "query_embedding": query_embedding,
            "match_count": MATCH_COUNT,
            "match_threshold": MATCH_THRESHOLD,
        },
    ).execute()

    matches = result.data or []
    if not matches:
        return "目前沒有找到足夠相近的答案，請換個說法再試一次。"

    best_match = matches[0]
    references = []
    for item in matches:
        similarity = float(item.get("similarity", 0))
        references.append(
            f"- #{item.get('no')} {item.get('question')}（相似度：{similarity:.3f}）"
        )

    return (
        f"{best_match.get('answer')}\n\n"
        "參考命中的問題：\n"
        + "\n".join(references)
    )


def chat(user_message: str, history: list[dict]) -> tuple[list[dict], str]:
    """Handle one chat turn and return the updated conversation."""
    history = history or []
    user_message = user_message.strip()

    if not user_message:
        history.append({"role": "assistant", "content": "請輸入問題後再送出查詢。"})
        return history, ""

    history.append({"role": "user", "content": user_message})

    try:
        answer = search_answer(user_message)
    except Exception as exc:
        # Keep deployment errors visible in the UI so setup issues are easy to fix.
        answer = f"系統暫時無法查詢資料，請確認 Supabase 設定是否正確。\n\n錯誤訊息：{exc}"

    history.append({"role": "assistant", "content": answer})
    return history, ""


CUSTOM_CSS = """
.gradio-container {
    max-width: 960px !important;
    margin: 0 auto;
}
.app-subtitle {
    color: #475569;
    font-size: 16px;
    line-height: 1.7;
}
.notice {
    color: #64748b;
    font-size: 14px;
    line-height: 1.7;
    border-top: 1px solid #e2e8f0;
    padding-top: 14px;
}
"""


with gr.Blocks(title="AI 線上客服系統") as demo:
    gr.Markdown("# AI 線上客服系統")
    gr.Markdown(
        "輸入你想查詢的問題，系統會從客服知識庫中搜尋最接近的答案並回覆。",
        elem_classes=["app-subtitle"],
    )

    chatbot = gr.Chatbot(
        label="客服對話",
        height=480,
        layout="bubble",
        avatar_images=(None, None),
    )

    with gr.Row():
        question_input = gr.Textbox(
            label="請輸入問題",
            placeholder="例如：我想了解退貨流程",
            lines=2,
            scale=5,
        )
        submit_button = gr.Button("送出查詢", variant="primary", scale=1)

    gr.Markdown(
        "使用提醒：此模型僅供教學展示，回答內容可能不完整或不完全正確，正式服務仍需人工審核與維護知識庫。",
        elem_classes=["notice"],
    )

    submit_button.click(
        chat,
        inputs=[question_input, chatbot],
        outputs=[chatbot, question_input],
    )
    question_input.submit(
        chat,
        inputs=[question_input, chatbot],
        outputs=[chatbot, question_input],
    )


if __name__ == "__main__":
    demo.launch(css=CUSTOM_CSS)
