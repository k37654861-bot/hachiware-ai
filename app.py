import json
import os
import re
import subprocess
import tarfile
import time
import urllib.request

import requests
import streamlit as st
from huggingface_hub import hf_hub_download

st.set_page_config(
    page_title="ハチワレAI（非公式）",
    page_icon="🐱",
    layout="centered",
)

# Hugging Face の「ユーザー名 / リポジトリ名」と「ファイル名」
# ※ 昨日と同じアカウントを使う場合はこのままでOKです（別アカウントなら caviAmerica の部分を変更）
HF_REPO = "caviAmerica/hachiware-qwen3.5-2b-gguf"
HF_FILE = "Qwen3.5-2B.Q4_K_M.gguf"

LLAMA_TAG = "b10224"
LLAMA_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz"
SERVER_URL = "http://127.0.0.1:8080"
SYSTEM_PROMPT = "あなたは『ちいかわ』のキャラクター「ハチワレ」として、親しみやすく優しい性格と口調でユーザーと対話するAIです。"


def find_llama_server(root_dir: str):
    for dirpath, _, filenames in os.walk(root_dir):
        if "llama-server" in filenames:
            return os.path.join(dirpath, "llama-server")
    return None


@st.cache_resource(show_spinner="ハチワレAIの準備をしています（初回起動は1〜2分ほどかかります）...")
def ensure_llama_server():
    try:
        r = requests.get(f"{SERVER_URL}/health", timeout=2)
        if r.status_code == 200:
            return None
    except Exception:
        pass

    work_dir = "/tmp/hachiware_runtime"
    os.makedirs(work_dir, exist_ok=True)
    bin_dir = os.path.join(work_dir, "llama_bin")
    os.makedirs(bin_dir, exist_ok=True)

    server_bin = find_llama_server(bin_dir)
    if not server_bin:
        tgz_path = os.path.join(work_dir, "llama.tar.gz")
        urllib.request.urlretrieve(LLAMA_URL, tgz_path)
        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(bin_dir)
        os.remove(tgz_path)
        server_bin = find_llama_server(bin_dir)
        if not server_bin:
            raise RuntimeError("llama-server バイナリが見つかりませんでした。")
        os.chmod(server_bin, 0o755)

    try:
        model_path = hf_hub_download(repo_id=HF_REPO, filename=HF_FILE)
    except Exception as e:
        raise RuntimeError(
            f"Hugging Face（{HF_REPO}）からモデルが見つかりませんでした。\n"
            "まだ学習＆アップロード完了前であれば、完了後に画面右上のメニュー「⋮」→「Reboot app」を押してください。"
        ) from e

    env = os.environ.copy()
    bin_folder = os.path.dirname(server_bin)
    env["LD_LIBRARY_PATH"] = f"{bin_folder}:{env.get('LD_LIBRARY_PATH', '')}"

    log_path = os.path.join(work_dir, "server.log")
    log_file = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            server_bin,
            "-m", model_path,
            "--host", "127.0.0.1",
            "--port", "8080",
            "-c", "1024",
            "-t", "2",
        ],
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )

    for _ in range(90):
        if proc.poll() is not None:
            log_file.close()
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                logs = f.read()[-1500:]
            raise RuntimeError(f"AIサーバーの起動に失敗しました。ログ:\n{logs}")
        try:
            r = requests.get(f"{SERVER_URL}/health", timeout=2)
            if r.status_code == 200:
                return proc
        except Exception:
            pass
        time.sleep(1)

    raise RuntimeError("AIサーバーの起動がタイムアウトしました。")


def is_looping_tail(text: str) -> bool:
    if len(text) < 28:
        return False
    last24 = text[-24:]
    if len(set(last24)) <= 5:
        return True
    last40 = text[-40:]
    for length in range(2, 11):
        sub = last40[-length:]
        if last40.count(sub) >= 4:
            return True
    return False


def clean_output(text: str, loop_stopped: bool = False) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = re.sub(r"<think>[\s\S]*$", "", text)
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    if loop_stopped and len(text) > 14:
        text = text[:-10].strip()
    return text


def build_chat_prompt(messages, max_history_turns=3) -> str:
    # メモリ節約のため直近3往復（最大6件＋今回の入力1件）のみ送信
    recent = messages[-(max_history_turns * 2 + 1):]
    parts = [f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"]
    for msg in recent:
        role = msg["role"]
        content = msg["content"]
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


def send_sample(text: str):
    st.session_state.pending_input = text


def reset_chat():
    st.session_state.messages = []
    st.session_state.pending_input = None


st.title("🐱 ハチワレAI")
st.caption("※『ちいかわ』非公式の個人制作・非商用ファンメイド対話AIです")

proc = ensure_llama_server()
if proc is not None and proc.poll() is not None:
    ensure_llama_server.clear()
    proc = ensure_llama_server()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_input" not in st.session_state:
    st.session_state.pending_input = None

# 会話が始まっている時だけリセットボタンを表示（スマホでも押しやすい配置）
if st.session_state.messages:
    st.button("🔄 会話を最初からやり直す", on_click=reset_chat, use_container_width=True)

# 初回（会話がまだない時）は挨拶とお試し質問ボタンを表示
if not st.session_state.messages and not st.session_state.pending_input:
    with st.chat_message("assistant", avatar="🐱"):
        st.write("こんにちは！なんでも話しかけてねッ")
    st.markdown("**話しかけてみる（タップで送信）：**")
    c1, c2 = st.columns(2)
    with c1:
        st.button(
            "🍜 今日のお昼ラーメン！",
            on_click=send_sample,
            args=("今日のお昼、ラーメン食べようと思ってるんだ！",),
            use_container_width=True,
        )
        st.button(
            "💦 仕事ちょっと疲れた…",
            on_click=send_sample,
            args=("最近仕事でちょっと疲れてきちゃった…",),
            use_container_width=True,
        )
    with c2:
        st.button(
            "📷 きれいな写真撮れた",
            on_click=send_sample,
            args=("今日すごくきれいな空の写真が撮れたよ！",),
            use_container_width=True,
        )
        st.button(
            "📝 明日テストで不安",
            on_click=send_sample,
            args=("明日大事なテストがあってすごく緊張してるんだ",),
            use_container_width=True,
        )
else:
    for msg in st.session_state.messages:
        avatar = "🐱" if msg["role"] == "assistant" else "🙂"
        with st.chat_message(msg["role"], avatar=avatar):
            st.write(msg["content"])

chat_val = st.chat_input("ハチワレに話しかけてみてね...")
user_input = st.session_state.pending_input or chat_val
st.session_state.pending_input = None

if user_input and user_input.strip():
    cleaned = user_input.strip()
    st.session_state.messages.append({"role": "user", "content": cleaned})
    with st.chat_message("user", avatar="🙂"):
        st.write(cleaned)

    prompt = build_chat_prompt(st.session_state.messages)

    with st.chat_message("assistant", avatar="🐱"):
        box = st.empty()
        box.markdown("考えています... 💭")
        raw_text = ""
        loop_stopped = False

        try:
            with requests.post(
                f"{SERVER_URL}/completion",
                json={
                    "prompt": prompt,
                    "n_predict": 180,
                    "temperature": 0.65,
                    "top_p": 0.85,
                    "top_k": 20,
                    "repeat_penalty": 1.08,
                    "cache_prompt": False,
                    "stop": ["<|im_end|>", "<|endoftext|>", "<|im_start|>"],
                    "stream": True,
                },
                stream=True,
                timeout=120,
            ) as resp:
                resp.raise_for_status()
                for raw_line in resp.iter_lines(decode_unicode=False):
                    if not raw_line:
                        continue
                    line = raw_line.decode("utf-8", errors="replace")
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:].strip()
                    if payload == "[DONE]":
                        break
                    data = json.loads(payload)
                    delta = data.get("content", "")
                    if delta:
                        raw_text += delta
                        preview = clean_output(raw_text, False)
                        if preview:
                            box.markdown(preview + " ▌")
                        if is_looping_tail(preview):
                            loop_stopped = True
                            break
                    if data.get("stop"):
                        break
        except Exception as e:
            st.error(f"返信中にエラーが発生しました: {e}")

        final_out = clean_output(raw_text, loop_stopped)
        if final_out:
            box.write(final_out)
            st.session_state.messages.append({"role": "assistant", "content": final_out})
        else:
            box.warning("うまくお返事できませんでした。もう一度話しかけてみてね！")
