import json
import os
import time
import urllib.request

from dotenv import load_dotenv

load_dotenv()

URL = "http://77.50.203.6/v1/chat/completions"
MODEL = "qwen3.6-27b"

_usage_stats = {
    "calls": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0
}

def reset_usage_stats():
    for key in _usage_stats:
        _usage_stats[key] = 0

def get_usage_stats():
    return _usage_stats.copy()

def chat_completion(messages, tools=None):

    token = os.getenv("API_TOKEN")

    if not token:
        raise ValueError(
            "API_TOKEN is not set in the environment variables. "
            "Please set it in the .env file."
        )

    body = {
        "model": MODEL,
        "messages": messages,
        "stream": False
    }

    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"

    max_attempts = 3

    for attempt in range(1, max_attempts + 1):

        request = urllib.request.Request(
            URL,
            json.dumps(body).encode("utf-8"),
            {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json"
            }
        )

        try: 
            with urllib.request.urlopen(request, timeout=90) as response:
                result = json.loads(response.read().decode("utf-8"))

            usage = result.get("usage") or {}

            _usage_stats["calls"] += 1
            _usage_stats["prompt_tokens"] += usage.get('prompt_tokens', 0) or 0
            _usage_stats["completion_tokens"] += usage.get("completion_tokens", 0) or 0
            _usage_stats["total_tokens"] += usage.get("total_tokens", 0) or 0
    
            return result["choices"][0]["message"]
        
        except urllib.error.HTTPError as error:
            retry_statuses = {429, 500, 502, 503, 504}

            if error.code not in retry_statuses:
                raise RuntimeError(
                    f"API request failed: HTTP {error.code} - {error.reason}"
                ) from error 

            if attempt == max_attempts:
                raise RuntimeError(
                    f"API unavailable after {max_attempts} attempts. Last error: HTTP {error.code}"
                ) from error

            delay = 2 ** attempt

            print(f"API error HTTP {error.code}. Retry {attempt}/{max_attempts - 1} in {delay} seconds...")

            time.sleep(delay)

        except (urllib.error.URLError, TimeoutError) as error:

            if attempt == max_attempts:
                raise RuntimeError(
                    f"API connection failed after {max_attempts} attempts: {error}."
                ) from error 

            delay = 2 ** attempt

            print(f"API connection error: {error}. Retry {attempt}/{max_attempts - 1} in {delay} seconds...")

            time.sleep(delay)