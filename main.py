"""
Slackの指定チャンネルからメッセージを取得し、Geminiで要約してLINEに送信するスクリプト。

今回のプロトタイプでは、
    Slackメッセージ取得 → 整形 → Gemini APIで要約 → ターミナル表示 → LINEに送信
までを実装している。定期実行（cronなど）は、この後の段階で追加する予定。

実行方法:
    python main.py
"""

import os
import sys
from datetime import datetime

from dotenv import load_dotenv
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError
from google import genai
from google.genai import types, errors as genai_errors
from linebot.v3.messaging import (
    ApiClient,
    ApiException,
    Configuration,
    MessagingApi,
    PushMessageRequest,
    TextMessage,
)

# 取得するメッセージの件数（動作確認しやすいように少なめにしている）
FETCH_LIMIT = 10

# 要約に使用するGeminiのモデル名
# gemini-3.7-flash は無料Tierでの提供が確認できず混雑時に503（高負荷）エラーが発生したため変更。
# gemini-2.5-flash-lite はこのAPIキーでは新規利用終了（404）だったため、
# APIのエラーメッセージが案内する後継モデル gemini-3.5-flash-lite（無料Tier対象）を使用している
GEMINI_MODEL = "gemini-3.5-flash-lite"

# LINEのテキストメッセージは1通あたり5000文字までという上限があるため、
# それを超える場合に備えて安全に切り詰める際の上限を定義しておく
LINE_TEXT_MAX_LENGTH = 5000


def load_slack_credentials() -> tuple[str, str]:
    """
    .env ファイルから Slack の認証情報を読み込む。

    トークンなどの秘密情報はコードに直接書かず、必ず環境変数（.env）から読み込む。
    """
    # .env ファイルの中身を環境変数として読み込む
    load_dotenv()

    token = os.getenv("SLACK_BOT_TOKEN")
    channel_id = os.getenv("SLACK_CHANNEL_ID")

    # .env の設定漏れがあった場合は、ここで気づけるように早めにエラーにする
    if not token:
        print("エラー: 環境変数 SLACK_BOT_TOKEN が設定されていません。.env を確認してください。")
        sys.exit(1)
    if not channel_id:
        print("エラー: 環境変数 SLACK_CHANNEL_ID が設定されていません。.env を確認してください。")
        sys.exit(1)

    return token, channel_id


def load_gemini_api_key() -> str:
    """
    .env ファイルから Gemini APIキーを読み込む。

    Slackの認証情報と同様に、キーをコードに直接書かず環境変数から読み込む。
    """
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        print("エラー: 環境変数 GEMINI_API_KEY が設定されていません。.env を確認してください。")
        sys.exit(1)

    return api_key


def load_line_credentials() -> tuple[str, str]:
    """
    .env ファイルから LINE Messaging API の認証情報を読み込む。

    Slack/Geminiの認証情報と同様に、トークンをコードに直接書かず環境変数から読み込む。
    """
    channel_access_token = os.getenv("LINE_CHANNEL_ACCESS_TOKEN")
    user_id = os.getenv("LINE_USER_ID")

    if not channel_access_token:
        print("エラー: 環境変数 LINE_CHANNEL_ACCESS_TOKEN が設定されていません。.env を確認してください。")
        sys.exit(1)
    if not user_id:
        print("エラー: 環境変数 LINE_USER_ID が設定されていません。.env を確認してください。")
        sys.exit(1)

    return channel_access_token, user_id


def fetch_messages(client: WebClient, channel_id: str, limit: int) -> list[dict]:
    """
    指定したチャンネルの直近のメッセージを取得する。

    Slack の conversations.history API は「新しいメッセージから順」に返ってくるので、
    ここではそのまま返し、表示側で並び替える。
    """
    response = client.conversations_history(channel=channel_id, limit=limit)
    return response["messages"]


def get_display_name(client: WebClient, user_id: str, name_cache: dict) -> str:
    """
    ユーザーID（例: U0123456）から、表示用の名前を取得する。

    同じユーザーが複数回投稿している場合に毎回APIを呼ばないよう、
    一度取得した名前は name_cache に保存して使い回す。
    """
    if user_id in name_cache:
        return name_cache[user_id]

    try:
        response = client.users_info(user=user_id)
        profile = response["user"]["profile"]
        # 表示名（display_name）が設定されていなければ本名（real_name）を使う
        display_name = profile.get("display_name") or profile.get("real_name") or user_id
    except SlackApiError:
        # ユーザー情報が取得できない場合は、ユーザーIDをそのまま表示名として使う
        display_name = user_id

    name_cache[user_id] = display_name
    return display_name


def format_timestamp(ts: str) -> str:
    """Slackのタイムスタンプ（例: '1700000000.000100'）を読みやすい日時文字列に変換する。"""
    return datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M:%S")


def build_formatted_lines(client: WebClient, messages: list[dict]) -> list[str]:
    """
    取得したメッセージを、投稿者・投稿日時・本文がわかる1行ずつの文字列に整形する。

    表示にもGeminiへの要約依頼にも、この同じ整形結果を使い回す。
    """
    name_cache: dict = {}
    lines = []

    # 新しい→古いの順で取得されるので、時系列順（古い→新しい）に並び替える
    for message in reversed(messages):
        # Botの投稿など、"user" キーが無いメッセージはスキップせず、
        # それとわかるように表示する
        user_id = message.get("user")
        if user_id:
            author = get_display_name(client, user_id, name_cache)
        else:
            author = message.get("username", "(不明な投稿者/Bot)")

        text = message.get("text", "")
        timestamp = format_timestamp(message["ts"])

        lines.append(f"[{timestamp}] {author}: {text}")

    return lines


def print_messages(lines: list[str]) -> None:
    """整形済みメッセージ一覧をそのままターミナルに表示する。"""
    for line in lines:
        print(line)


def summarize_with_gemini(gemini_client: genai.Client, lines: list[str]) -> str:
    """
    整形済みのSlackメッセージ一覧をGemini APIに渡し、日本語の要約を取得する。

    投稿者名とメッセージ本文がわかる形（build_formatted_linesの出力）をそのまま
    プロンプトの本文として渡す。
    """
    # Slackの会話ログを1つのテキストにまとめる
    transcript = "\n".join(lines)

    # モデルへの役割指示（system_instruction）と、要約対象の本文（contents）を分けて渡す
    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=(
            "以下はSlackチャンネルの会話ログです。\n"
            "重要な内容・決定事項・issueやアクションが必要な事項を中心に、"
            "日本語で簡潔に要約してください。\n\n"
            f"{transcript}"
        ),
        config=types.GenerateContentConfig(
            system_instruction=(
                "あなたは社内Slackチャンネルの会話を要約するアシスタントです。"
                "誰が何を発言したかが分かるように、簡潔な日本語の箇条書きで要約してください。"
            ),
        ),
    )

    if not response.text:
        # 安全フィルターなどにより本文が返らないケースへの備え
        return "(Geminiから要約テキストが返されませんでした)"

    return response.text


def send_line_message(channel_access_token: str, user_id: str, text: str) -> None:
    """
    LINE Messaging APIの Push Message を使って、指定したユーザーにテキストを送信する。

    Push Messageは「こちらから能動的にメッセージを送る」方式のAPIで、
    送信先ユーザー（今回は自分自身）のuserIdを指定する必要がある。
    """
    # LINEのテキストメッセージには文字数上限があるため、超える場合は安全に切り詰める
    if len(text) > LINE_TEXT_MAX_LENGTH:
        text = text[:LINE_TEXT_MAX_LENGTH]

    # 認証情報（チャンネルアクセストークン）を設定
    configuration = Configuration(access_token=channel_access_token)

    # ApiClientはwith構文で使うことで、通信後に自動でクローズされる
    with ApiClient(configuration) as api_client:
        line_bot_api = MessagingApi(api_client)
        line_bot_api.push_message(
            PushMessageRequest(
                to=user_id,
                messages=[TextMessage(text=text)],
            )
        )


def main() -> None:
    token, channel_id = load_slack_credentials()
    gemini_api_key = load_gemini_api_key()
    line_channel_access_token, line_user_id = load_line_credentials()

    client = WebClient(token=token)

    try:
        messages = fetch_messages(client, channel_id, FETCH_LIMIT)
    except SlackApiError as e:
        # Slack APIがエラーを返した場合、原因（例: channel_not_found, not_in_channel など）を表示する
        error_reason = e.response.get("error", "unknown_error")
        print(f"Slack APIエラーが発生しました: {error_reason}")
        print("チャンネルIDが正しいか、Botがチャンネルに参加しているかを確認してください。")
        sys.exit(1)
    except Exception as e:
        # ネットワークエラーなど、Slack API以外の予期しないエラー
        print(f"予期しないエラーが発生しました: {e}")
        sys.exit(1)

    if not messages:
        print("メッセージが取得できませんでした（チャンネルに投稿がない可能性があります）。")
        return

    lines = build_formatted_lines(client, messages)

    print(f"=== 直近 {len(messages)} 件のメッセージ ===")
    print_messages(lines)

    print("\n=== Geminiによる要約 ===")
    try:
        gemini_client = genai.Client(api_key=gemini_api_key)
        summary = summarize_with_gemini(gemini_client, lines)
        # LINEに送信する前に、まずターミナルで内容を確認できるようにする
        print(summary)
    except genai_errors.APIError as e:
        # Gemini APIがエラーを返した場合、HTTPステータスコードとメッセージを表示する
        print(f"Gemini APIエラーが発生しました: code={e.code}, message={e.message}")
        print("APIキーが正しいか、利用制限に達していないかを確認してください。")
        sys.exit(1)
    except Exception as e:
        # ネットワークエラーなど、Gemini API以外の予期しないエラー
        print(f"要約処理で予期しないエラーが発生しました: {e}")
        sys.exit(1)

    print("\n=== LINEへ送信中 ===")
    try:
        send_line_message(line_channel_access_token, line_user_id, summary)
        print("LINEへの送信が完了しました。")
    except ApiException as e:
        # LINE APIがエラーを返した場合、HTTPステータスコードとエラー内容を表示する
        print(f"LINE APIエラーが発生しました: status={e.status}")
        print(f"詳細: {e.body}")
        print("チャンネルアクセストークンやユーザーIDが正しいかを確認してください。")
        sys.exit(1)
    except Exception as e:
        # ネットワークエラーなど、LINE API以外の予期しないエラー
        print(f"LINE送信処理で予期しないエラーが発生しました: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
