import requests
import time
import json
import os
import argparse
import logging
import sys


# 擬似的なチャットアカウントのプロフィール（日本語）
profiles = [
    {"name": "アリスちゃん", "group": "グループA", "role": "科学者", "personality": "天才肌で好奇心旺盛、語尾に『なのだ』をつける"},
    {"name": "ボブくん", "group": "グループA", "role": "エンジニア", "personality": "機械オタクで無口、理論的"},
    {"name": "イヴちゃん", "group": "グループB", "role": "医師", "personality": "おっとり優しい、語尾に『ですわ』をつける"},
    {"name": "クルルくん", "group": "グループB", "role": "哲学者", "personality": "常に難しい言葉を使い、考え込む癖がある"},
    {"name": "ニカちゃん", "group": "グループC", "role": "芸術家", "personality": "自由奔放で感情豊か、突拍子もない事を言うことがある"},
    {"name": "シンくん", "group": "グループC", "role": "弁護士", "personality": "自分の意見に頑固。相手の意見に対して的確な論破をする"}
]

# 各陣営の意見（日本語）
group_opinions = {
    "グループA": "windows",
    "グループB": "macOS",
    "グループC": "linux"
}

# 設定
MAX_ROUNDS = 10
RETRY_LIMIT = 3

# ログ設定
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("discussion.log", encoding="utf-8")
    ]
)

def lmstudio_chat(messages, model="gemma"):
    url = "http://localhost:1234/v1/chat/completions"
    payload = {"model": model, "messages": messages, "temperature": 0.8, "max_tokens": 1024}
    for attempt in range(RETRY_LIMIT):
        try:
            response = requests.post(url, json=payload)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except requests.exceptions.RequestException as e:
            backoff = 2 ** attempt
            logging.warning(f"API call failed (attempt {attempt+1}/{RETRY_LIMIT}): {e}. retry in {backoff}s")
            if attempt < RETRY_LIMIT - 1:
                time.sleep(backoff)
            else:
                logging.error("Max retries reached. Aborting.")
                raise

def send_history_to_discord(history):
    webhook_url = "https://discord.com/api/webhooks/1396716223529746513/gW4iBDxmYd3XX80nJZLugvEU4KeDWjXPJ1E5pmQ6etClGF25RoyHBXpi0E8xgNOaDfbg"
    # 最新の発言のみ送信
    content = history[-1] if history else ""
    data = {"content": content}
    requests.post(webhook_url, json=data)

def save_history_to_json(history, filename="chats.json"):
    data = []
    if os.path.exists(filename):
        try:
            with open(filename, "r", encoding="utf-8") as f:
                content = f.read()
                if content.strip():
                    data = json.loads(content)
        except Exception:
            data = []
    data.append(list(history))
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# GM要約をDiscordへ送信
def send_summary_to_discord(summary):
    webhook_url = "https://discord.com/api/webhooks/1396732068855156756/oDObySvlnmyMqVvFHJO8FHaGEeLKI5IoXfURwjP7Tm3gY7svzI407staLKhXPYlE4OSf"
    data = {"content": f"【GM要約】\n{summary}"}
    requests.post(webhook_url, json=data)

# GMによる要約生成
def gm_summarize(history, model="gemma"):
    if not history:
        return ""
    messages = [
        {"role": "system", "content": "あなたは議論のGMです。以下の会話を3-5文で簡潔に要約してください。"},
        {"role": "user",   "content": "\n".join(history)}
    ]
    return lmstudio_chat(messages, model=model)

def gm_final_summary(history, model="gemma"):
    if not history:
        return ""
    messages = [
        {"role": "system", "content": "あなたは議論のGMです。以下の会話全体を見て、最終的にどの立場が優勢だったか、議論の流れや合意点・対立点を簡潔にまとめてください。"},
        {"role": "user",   "content": "\n".join(history)}
    ]
    return lmstudio_chat(messages, model=model)

# 議題
topic = "一番普及すべきOSはなにか"

# チャット形式で議論を行う関数
def simulate_discussion(profiles, topic, group_opinions, max_rounds):
    history = []
    round_count = 0
    summary = f"議題: {topic}"
    while round_count < max_rounds:
        round_count += 1
        send_summary_to_discord(summary)
        logging.info(f"=== Round {round_count}/{max_rounds}: GM要約 ===\n{summary}")
        for profile in profiles:
            try:
                opinion = group_opinions[profile["group"]]
                last_two = history[-2:]
                prompt = (
                    f"GM要約: {summary}\n"
                    f"最近の発言: {last_two}\n"
                    f"{profile['name']}: {topic}\n"
                    f"陣営意見: {opinion}\n"
                    "議論を前に進める発言をしてください。"
                )
                message = lmstudio_chat([{"role":"user","content":prompt}])
                logging.info(f"{profile['name']}: {message}")
                history.append(f"{profile['name']}: {message}")
                send_history_to_discord(history)
                save_history_to_json(history)
                time.sleep(1)
            except Exception as e:
                logging.error(f"{profile['name']} 発言中にエラー: {e}")
                continue
        summary = gm_summarize(history)
    logging.info("最大ラウンド数に達したため終了します。")
    # 最終まとめ
    final_summary = gm_final_summary(history)
    logging.info(f"=== GM最終まとめ ===\n{final_summary}")
    send_summary_to_discord(f"【GM最終まとめ】\n{final_summary}")
    print(f"\n=== GM最終まとめ ===\n{final_summary}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="議論シミュレーション")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS, help="最大ラウンド数")
    args = parser.parse_args()
    simulate_discussion(profiles, topic, group_opinions, args.rounds)