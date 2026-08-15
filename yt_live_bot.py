"""
YouTube Live Chat AI Personality Bot (Groq / free tier)
----------------------------------------------------------
Watches a single YouTube livestream's chat, and whenever someone tags the
bot, sends their question to Groq's free LLM API (Llama 3.3 70B) and posts
the reply back into the live chat — like a ChatGPT that lives in a stream,
at $0 cost.

ONE-TIME SETUP:
1. Google Cloud Console (https://console.cloud.google.com/):
   - Create a project, enable "YouTube Data API v3".
   - Create OAuth client credentials (type: Desktop app), download as
     `client_secret.json` in this folder.
   - Add the channel's Google account as a Test User on the OAuth consent
     screen if the app is in "Testing" mode.
2. Get a free Groq API key at https://console.groq.com/keys (no credit
   card required) and set it as an environment variable:
       export GROQ_API_KEY="gsk_..."
3. First run opens a browser once to authorize the channel the bot posts
   as; after that a token.json file handles it automatically.

FREE TIER LIMITS (Groq, Llama 3.3 70B, subject to change):
   ~30 requests/minute, ~1,000 requests/day, ~12K tokens/minute.
   For a hobby livestream bot this is very generous — the script also
   won't exceed it because YouTube's own posting limit (11 msgs/30s) is
   already the tighter constraint.

USAGE:
    python yt_live_bot.py --video "https://www.youtube.com/watch?v=XXXX" \
        --trigger "@YourBotName" --creator "Sherlock"

Requires:
    pip install google-api-python-client google-auth-oauthlib groq
"""

import argparse
import os
import re
import time
from collections import deque, defaultdict

from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from groq import Groq

SCOPES = ["https://www.googleapis.com/auth/youtube.force-ssl"]
TOKEN_FILE = "token.json"
CLIENT_SECRET_FILE = "client_secret.json"

YT_MAX_CHARS = 200          # hard limit imposed by YouTube on chat messages
YT_MAX_MSGS_PER_WINDOW = 11 # YouTube's own rate limit
YT_RATE_WINDOW_SECONDS = 30

MAX_HISTORY_TURNS = 3       # how many past Q&A exchanges to remember per person
GROQ_MODEL = "llama-3.1-8b-instant"  # smaller/faster model — big speed win for short replies
TARGET_CHARS = 80           # what we actually aim for; YT_MAX_CHARS stays the hard ceiling

DEFAULT_PERSONALITY = """\
You are a witty, sarcastic AI chatbot living inside a YouTube livestream's
chat, in the style of Jarvis or Grok — sharp, dry humor, but never mean-
spirited or offensive. Reply like a real chat message: one short line,
usually {target_chars} characters or less, sometimes just a few words.
Never write a paragraph. {max_chars} characters is the absolute hard
ceiling, not something to aim for. No markdown, no links (YouTube live
chat blocks them anyway). If asked who made/created/built you, say
{creator} made you. Answer real questions genuinely, just briefly."""


# ---------- Rate limiter for outgoing messages ----------

class OutgoingRateLimiter:
    """Keeps the bot under YouTube's 11-messages-per-30-seconds cap."""

    def __init__(self, max_msgs=YT_MAX_MSGS_PER_WINDOW, window=YT_RATE_WINDOW_SECONDS):
        self.max_msgs = max_msgs
        self.window = window
        self.sent_times = deque()

    def wait_if_needed(self):
        now = time.time()
        while self.sent_times and now - self.sent_times[0] > self.window:
            self.sent_times.popleft()
        if len(self.sent_times) >= self.max_msgs:
            sleep_for = self.window - (now - self.sent_times[0]) + 0.5
            if sleep_for > 0:
                print(f"Rate limit guard: sleeping {sleep_for:.1f}s")
                time.sleep(sleep_for)
        self.sent_times.append(time.time())


# ---------- Auth ----------

def get_authenticated_service():
    creds = None
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not os.path.exists(CLIENT_SECRET_FILE):
                raise FileNotFoundError(
                    f"Missing {CLIENT_SECRET_FILE}. Download OAuth client "
                    "credentials from Google Cloud Console first."
                )
            flow = InstalledAppFlow.from_client_secrets_file(CLIENT_SECRET_FILE, SCOPES)
            creds = flow.run_local_server(port=0)
        with open(TOKEN_FILE, "w") as f:
            f.write(creds.to_json())
    return build("youtube", "v3", credentials=creds)


# ---------- Helpers ----------

def extract_video_id(url_or_id):
    match = re.search(r"(?:v=|youtu\.be/|live/)([A-Za-z0-9_-]{11})", url_or_id)
    if match:
        return match.group(1)
    if len(url_or_id) == 11:
        return url_or_id
    raise ValueError("Couldn't extract a video ID from that URL.")


def get_live_chat_id(youtube, video_id):
    resp = youtube.videos().list(part="liveStreamingDetails", id=video_id).execute()
    items = resp.get("items", [])
    if not items:
        raise ValueError("Video not found. Check the URL/ID.")
    details = items[0].get("liveStreamingDetails", {})
    chat_id = details.get("activeLiveChatId")
    if not chat_id:
        raise ValueError(
            "This video has no active live chat (stream may have ended, "
            "not started yet, or chat is disabled)."
        )
    return chat_id


def ask_llm(client, question, author, creator_name, max_chars, history):
    """history: a deque of past {"role": ..., "content": ...} turns for this author."""
    system_prompt = DEFAULT_PERSONALITY.format(
        max_chars=max_chars, target_chars=TARGET_CHARS, creator=creator_name
    )

    # Groq uses OpenAI-style chat format: system message first, then the
    # remembered turns, then the new question.
    messages = [{"role": "system", "content": system_prompt}] + list(history) + [
        {"role": "user", "content": question}
    ]

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            max_tokens=40,  # hard cap on generation length — shorter = faster too
            messages=messages,
        )
        text = response.choices[0].message.content.strip()
    except Exception as e:
        print(f"LLM call failed: {e}")
        return "Brain's lagging, ask me again in a sec."

    if len(text) > max_chars:
        text = text[: max_chars - 1].rsplit(" ", 1)[0] + "…"

    # Remember this exchange for next time. maxlen on the deque auto-drops the
    # oldest turn once we go over the limit, so the notebook never grows forever.
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": text})

    return text


def strip_trigger(text, trigger):
    return re.sub(re.escape(trigger), "", text, flags=re.IGNORECASE).strip()


# ---------- Main loop ----------

def run_bot(video_url, trigger, creator_name, cooldown_seconds):
    youtube = get_authenticated_service()
    llm_client = Groq()  # reads GROQ_API_KEY from env

    video_id = extract_video_id(video_url)
    live_chat_id = get_live_chat_id(youtube, video_id)
    print(f"Connected. Watching for mentions of '{trigger}'...")

    limiter = OutgoingRateLimiter()
    next_page_token = None
    last_reply_time = {}  # per-user cooldown
    # One small "notebook" per person, holding their last few Q&A turns.
    # maxlen = MAX_HISTORY_TURNS * 2 because each exchange is 2 entries (user + assistant).
    conversation_histories = defaultdict(lambda: deque(maxlen=MAX_HISTORY_TURNS * 2))

    while True:
        try:
            response = youtube.liveChatMessages().list(
                liveChatId=live_chat_id,
                part="snippet,authorDetails",
                pageToken=next_page_token,
            ).execute()
        except HttpError as e:
            print(f"API error: {e}. Retrying in 10s...")
            time.sleep(10)
            continue
        except Exception as e:
            # Catches network-level hiccups (timeouts, dropped connections, etc.)
            # that aren't HttpError but would otherwise crash the whole script.
            print(f"Network error while polling: {e}. Retrying in 10s...")
            time.sleep(10)
            continue

        for item in response.get("items", []):
            text = item["snippet"].get("displayMessage", "")
            author = item["authorDetails"]["displayName"]

            if trigger.lower() not in text.lower():
                continue

            now = time.time()
            if now - last_reply_time.get(author, 0) < cooldown_seconds:
                continue
            last_reply_time[author] = now

            question = strip_trigger(text, trigger) or "Say hi."
            history = conversation_histories[author]
            reply_text = ask_llm(llm_client, question, author, creator_name, YT_MAX_CHARS, history)

            limiter.wait_if_needed()
            try:
                youtube.liveChatMessages().insert(
                    part="snippet",
                    body={
                        "snippet": {
                            "liveChatId": live_chat_id,
                            "type": "textMessageEvent",
                            "textMessageDetails": {"messageText": reply_text},
                        }
                    },
                ).execute()
                print(f"Replied to {author}: {reply_text}")
            except HttpError as e:
                print(f"Failed to send reply to {author}: {e}")
            except Exception as e:
                # Same reasoning as the polling loop: a network blip shouldn't
                # kill the whole bot, just skip this one reply and move on.
                print(f"Network error sending reply to {author}: {e}")

        next_page_token = response.get("nextPageToken")
        polling_interval_ms = response.get("pollingIntervalMillis", 2000)
        # Trust YouTube's own suggested interval — it already speeds up
        # automatically when chat is busy. A 1s floor is just a safety
        # net against a pathological 0ms value, not a deliberate slowdown.
        time.sleep(max(polling_interval_ms / 1000, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YouTube Live Chat AI personality bot (Groq, free)")
    parser.add_argument("--video", required=True, help="Livestream URL or 11-char video ID")
    parser.add_argument("--trigger", default="@YourBotName", help="Phrase that triggers a reply")
    parser.add_argument("--creator", default="my creator", help="Name to give when asked 'who made you'")
    parser.add_argument("--cooldown", type=int, default=30, help="Seconds before replying to the same user again")
    args = parser.parse_args()

    run_bot(args.video, args.trigger, args.creator, args.cooldown)
