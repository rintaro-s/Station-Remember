import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOllama
# ReAct Agentに必要なコンポーネントをインポート
from langchain.agents import AgentExecutor, create_react_agent
# LangChain Hubからプロンプトを読み込むために`hub`をインポート
from langchain import hub
from langchain.tools.retriever import create_retriever_tool

# --- 設定項目 ---
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-large"
FAISS_INDEX_PATH = "faiss_index"
# 使用するOllamaのモデル名を指定 (例: "llama3", "gemma:7b", "mistral"など)
OLLAMA_MODEL = "qwen3-local" 

# --- アプリの基本設定 ---
st.set_page_config(page_title="Station Remember - 駅メモWikiチャットボット", layout="wide")

# --- サイドバー ---
with st.sidebar:
    st.header("Station Remember - 駅メモWikiチャットボット")
    st.write("このチャットボットは、駅メモ！wikiの情報を元に、あなたの質問にAIが回答します。")
    st.write("---")
    st.header("使い方")
    st.info("下のチャット入力欄に質問を入力してください。AIがWikiの情報を検索・分析し、その思考プロセスと共に回答を生成します。")
    if st.button("チャット履歴をクリア", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- RAG Agentのセットアップ ---
@st.cache_resource
def load_agent():
    """FAISSのみで検索するReAct Agentをロードします。"""
    try:
        # FAISS (ベクトル検索) Retrieverの準備
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
        vectorstore = FAISS.load_local(FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
        faiss_retriever = vectorstore.as_retriever(search_kwargs={"k": 20})
    except Exception as e:
        st.error(f"データベースの読み込みに失敗しました。`prepare.py`を正常に実行しましたか？\nエラー: {e}")
        return None

    llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.2)

    retriever_tool = create_retriever_tool(
        faiss_retriever,
        name="faiss_ekimemo_wiki_search",
        description="駅メモ！のでんこ、スキル、イベント、編成などに関する情報をベクトル検索で探します。"
    )
    tools = [retriever_tool]
    
    # 【変更点】 ReAct Agent用のプロンプトをLangChain Hubから取得します。
    # これにより、Ollamaのモデルでもツール利用のための思考と行動を促すことができます。
    prompt = hub.pull("hwchase17/react-chat")
    
    # プロンプトに独自の指示を埋め込む
    instructions = """
あなたは「駅メモ！」の専門家AIアシスタントです。
ユーザーの質問に答えるために、提供されたデータを駆使して情報を収集・分析し、統合して最終的な回答を生成してください。

### 行動原則:
1. **段階的調査:** 複雑な質問は、複数のステップに分解して、段階的にツールを使って調査してください。
2. **情報集約と結論:** ツールを複数回使用して情報を十分に収集した後は、**必ず全ての情報を統合し、最終的な回答を生成して思考を終了してください。**
3. **自己修正:** もし同じような検索を繰り返していることに気づいた場合は、検索キーワードを変えるか、すでにある情報だけで回答を作成してください。**無限に検索を続けないでください。**
4. **日本語での回答:** 回答は必ず日本語で行ってください。
5. **不明な場合:** Wikiの情報にないことは「分かりません」と正直に回答してください。
6. **簡潔な回答:** ユーザーに最終的な回答を返す時、思考プロセスやツール使用について言及する必要はありません。結論だけを述べてください。
"""
    prompt = prompt.partial(instructions=instructions)

    # 【変更点】 `create_tool_calling_agent` から `create_react_agent` に変更します。
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True, max_iterations=10)
    return agent_executor

# --- メイン画面 ---
st.title("チャット")

agent_executor = load_agent()
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if user_question := st.chat_input("「でんこ」や編成、仕様について質問してください"):
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        final_answer = ""
        workflow_steps = []

        # 思考プロセスと最終回答の表示場所を明確に分離
        workflow_placeholder = st.expander("AIの思考プロセスを見る", expanded=True)
        answer_placeholder = st.empty()

        try:
            with st.spinner("AIが思考中です..."):
                # 【変更点】 ReAct Agentのストリーム出力形式に合わせて、UI表示ロジックを修正
                response_generator = agent_executor.stream(
                    {"input": user_question, "chat_history": st.session_state.messages}
                )

                for chunk in response_generator:
                    # Agent Action: エージェントが次に何をすべきか考え、ツールを選択したとき
                    if "actions" in chunk:
                        for action in chunk["actions"]:
                            # action.log にはエージェントの「思考」が含まれる
                            workflow_steps.append(f"**思考:**\n\n{action.log.strip()}")
                            workflow_steps.append(f"**検索実行:** `{action.tool}` を `{action.tool_input}` で検索します。")
                    
                    # Observation: ツールを実行した結果を受け取ったとき
                    elif "steps" in chunk:
                        for step in chunk["steps"]:
                            # step.observation にはツールの実行結果が含まれる
                            observation = str(step.observation)
                            # 結果が長すぎる場合はUI上で省略
                            if len(observation) > 1000:
                                observation = observation[:1000] + "..."
                            workflow_steps.append(f"**結果の要約:**\n\n```\n{observation}\n```")

                    # Final Answer: エージェントが最終的な回答を生成したとき
                    elif "output" in chunk:
                        final_answer = chunk.get("output", "")

                    # 思考プロセスをリアルタイムで更新
                    workflow_placeholder.markdown("\n\n---\n\n".join(f"- {s}" for s in workflow_steps))

        except Exception as e:
            final_answer = f"申し訳ありません、処理中にエラーが発生しました。\n`{e}`"

        if not final_answer:
            final_answer = "申し訳ありません、思考がループしたか、時間内に結論に達しませんでした。質問を変えるか、より具体的にしてみてください。"

        answer_placeholder.markdown(final_answer)
        st.session_state.messages.append({"role": "assistant", "content": final_answer})