"""DeepSeek Chat Completions with an explicit destination and no SDK fallback."""
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from http.client import HTTPException
import json
from math import isfinite
import os
from random import uniform
import re
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from src.rag.answers import NoRedirect
from src.observability import error_type, llm_attempt

URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"
GEN_INPUT_BYTES = 12_000
GEN_OUTPUT = 768
JUDGE_INPUT_BYTES = 64_000
JUDGE_OUTPUT = 3072
FRAMING_ESTIMATE = 1024
REPAIR = "\nВерни один непустой JSON-объект строго по заданным полям."
STOP_MESSAGES = {
    400: "DeepSeek отклонил параметры запроса", 401: "DeepSeek отклонил ключ",
    402: "DeepSeek сообщил о недостатке средств", 403: "DeepSeek запретил доступ",
    404: "DeepSeek не нашёл модель или метод", 422: "DeepSeek отклонил формат запроса",
    429: "DeepSeek ограничил частоту запросов",
}


class DeepSeekError(RuntimeError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def json_object(raw):
    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("Повторяющийся ключ JSON")
        return data

    def invalid_constant(_):
        raise ValueError("Недопустимая константа JSON")

    value = json.loads(raw, object_pairs_hook=unique, parse_constant=invalid_constant)
    if type(value) is not dict:
        raise ValueError("Ожидался JSON-объект")
    return value


def retry_after(value):
    if not value:
        return 0
    try:
        if value.isascii() and value.isdigit():
            return float(value)
        when = parsedate_to_datetime(value)
        return max(0, (when - datetime.now(timezone.utc)).total_seconds())
    except (ValueError, OverflowError, TypeError):
        return 0


def ask_messages(system, user):
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


class DeepSeek:
    def __init__(self, ledger, model=MODEL, *, timeout=60, max_input=GEN_INPUT_BYTES,
                 max_output=GEN_OUTPUT, role="generator", connect_timeout=None, deadline=None, key_provider=None):
        if model != MODEL:
            raise DeepSeekError("model", "В этой конфигурации разрешена только deepseek-flash")
        if not isfinite(timeout) or timeout <= 0 or not 1 <= max_input <= JUDGE_INPUT_BYTES or not 1 <= max_output <= JUDGE_OUTPUT:
            raise ValueError("Некорректные лимиты DeepSeek")
        if any(value is not None and (not isfinite(value) or value <= 0)
               for value in (connect_timeout,deadline)):
            raise ValueError("Invalid provider deadline")
        self.connect_timeout = connect_timeout
        self.deadline = deadline
        self.key_provider = key_provider
        self.model = model
        self.timeout = timeout
        self.max_input = max_input
        self.max_output = max_output
        if role not in ("generator", "judge"):
            raise ValueError("Неизвестная роль DeepSeek")
        self.role = role
        self.ledger = ledger
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    @staticmethod
    def require_key(value=None):
        key = (os.environ.get("DEEPSEEK_API_KEY", "") if value is None else value).strip()
        if not key:
            raise DeepSeekError("missing_key", "Задайте DEEPSEEK_API_KEY в терминале запуска")
        if not key.isascii() or any(not 33 <= ord(char) <= 126 for char in key):
            raise DeepSeekError("bad_key", "Некорректный формат DEEPSEEK_API_KEY")
        return key

    def payload(self, prompt, max_tokens, *, repair=False):
        system, user = prompt
        return json.dumps(dict(model=self.model, messages=ask_messages(system + (REPAIR if repair else ""), user),
                               thinking={"type": "disabled"}, response_format={"type": "json_object"},
                               max_tokens=max_tokens, stream=False), ensure_ascii=False,
                          separators=(",", ":")).encode("utf-8")

    def count(self, prompt):
        return len(self.payload(prompt, self.max_output, repair=True))

    def _body(self,response,deadline):
        if deadline is None:
            return response.read(256_001)
        data = bytearray()
        # urllib's HTTPResponse has a socket-backed buffered stream. Fake transports
        # and already buffered bodies can still be checked at chunk boundaries.
        sock = getattr(getattr(getattr(response,"fp",None),"raw",None),"_sock",None)
        while len(data)<256_001:
            remaining = deadline-monotonic()
            if remaining<=0:
                raise TimeoutError("Provider deadline")
            if sock is not None:
                sock.settimeout(min(self.timeout,remaining))
            read = getattr(response,"read1",response.read)
            chunk = read(min(16384,256_001-len(data)))
            if not chunk:
                break
            data.extend(chunk)
        if monotonic()>deadline:
            raise TimeoutError("Provider deadline")
        return bytes(data)

    def _current_key(self):
        if self.key_provider is None:
            return self.require_key()
        try:
            value = self.key_provider()
        except (OSError, ValueError):
            raise DeepSeekError("missing_key", "Ключ недоступен") from None
        if not isinstance(value, str):
            raise DeepSeekError("missing_key", "Ключ недоступен")
        return self.require_key(value)

    def complete(self, prompt, max_tokens, validator, scope, *, authorize=None):
        if not 1 <= max_tokens <= self.max_output or self.count(prompt) > self.max_input:
            raise DeepSeekError("size", "Запрос превышает лимит DeepSeek")
        original = self.payload(prompt, max_tokens)
        job = sha256(scope.encode() + b"\0" + original).hexdigest()
        prefix = scope.partition(":")[0]
        group = prefix if re.fullmatch(r"[a-f0-9]{64}|streamlit-grounded-v1", prefix) else ""
        key = self._current_key()

        def verify_access():
            if authorize is not None:
                authorize()
            if self._current_key() != key:
                raise DeepSeekError("key_changed", "Ключ изменился. Подтвердите новый запрос.")

        repair = False
        deadline = monotonic()+self.deadline if self.deadline is not None else None
        # A single temporary retry or one schema repair per invocation.
        for index in range(2):
            if deadline is not None and monotonic()>=deadline:
                raise DeepSeekError("timeout","Исчерпан срок запроса DeepSeek")
            body = self.payload(prompt, max_tokens, repair=repair)
            if key in body.decode("utf-8") or key in prompt[0] or key in prompt[1]:
                raise DeepSeekError("secret_in_input", "Запрос содержит секрет и заблокирован")
            verify_access()
            attempt, cached = self.ledger.reserve(job, len(body) + FRAMING_ESTIMATE, max_tokens,
                                                  group=group, role=self.role)
            if cached is not None:
                return validator(cached["content"]), dict(cached, cache_hit=True)
            try:
                verify_access()
            except Exception:
                # No HTTP attempt was made. Close the reservation before propagating denial.
                self.ledger.finish(attempt, "error", "access_denied")
                raise
            if deadline is not None and monotonic() >= deadline:
                self.ledger.finish(attempt, "error", "deadline_before_send")
                raise DeepSeekError("timeout", "Provider deadline")
            request = Request(URL, data=body, headers={"Content-Type": "application/json; charset=utf-8",
                              "Accept": "application/json", "Authorization": "Bearer " + key})
            usage = None
            failure = "internal"
            try:
                timeout = self.connect_timeout or self.timeout
                if deadline is not None:
                    timeout = min(timeout,max(.001,deadline-monotonic()))
                with self.opener.open(request, timeout=timeout) as response:
                    raw = self._body(response,deadline)
                    if len(raw) > 256_000:
                        raise ValueError("HTTP-ответ превышает лимит")
                    envelope = json_object(raw.decode("utf-8", errors="strict"))
                report = envelope.get("usage")
                if isinstance(report, dict):
                    pair = report.get("prompt_tokens"), report.get("completion_tokens")
                    if all(type(n) is int and 0 <= n <= 10_000_000 for n in pair) and pair[0] > 0:
                        usage = pair
                if usage is None:
                    raise DeepSeekError("usage", "DeepSeek не вернул пригодный usage")
                choice, = envelope["choices"]
                finish = choice["finish_reason"]
                if finish != "stop":
                    raise DeepSeekError("finish", "DeepSeek остановил генерацию до полного ответа")
                content = choice["message"]["content"]
                if type(content) is not str or not content.strip():
                    raise ValueError("Пустой content")
                decoded = json.dumps(json_object(content), ensure_ascii=False)
                # JSON escapes can decode into lone surrogates that SQLite cannot store.
                decoded.encode("utf-8")
                if key in content or key in decoded:
                    raise DeepSeekError("secret_in_output", "DeepSeek вернул секрет. Ответ заблокирован")
                if usage[1] > max_tokens:
                    raise DeepSeekError("usage_limit", "Usage выхода превысил лимит")
                checked = validator(content)
                failure = None
            except HTTPError as error:
                with error:
                    status = error.code
                    delay = retry_after(error.headers.get("Retry-After") if error.headers else None)
                rejected = status in STOP_MESSAGES or 300 <= status <= 399
                failure = "rate_limit" if status == 429 else "rejected" if rejected else "provider"
                self.ledger.finish(attempt, "error" if rejected else "unknown", f"http_{status}")
                if status == 429 and index == 0 and delay <= 20:
                    pause = max(delay,1)+uniform(0,.25)
                    if deadline is None or monotonic()+pause<deadline:
                        sleep(pause)
                        continue
                raise DeepSeekError(f"http_{status}", STOP_MESSAGES.get(
                    status, f"DeepSeek вернул HTTP {status}. Проверьте журнал попыток.")) from None
            except (OSError, URLError, HTTPException) as error:
                code = "timeout" if isinstance(getattr(error, "reason", error), TimeoutError) else "connection"
                failure = code if code == "timeout" else "network"
                self.ledger.finish(attempt, "unknown", code)
                raise DeepSeekError(code, "Ответ DeepSeek потерян или недоступен. Списание неизвестно.") from None
            except DeepSeekError as error:
                failure = error_type(error)
                self.ledger.finish(attempt, "error" if usage else "unknown", error.code, usage=usage)
                raise error from None
            except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
                failure = "invalid_response"
                self.ledger.finish(attempt, "error" if usage else "unknown", "invalid_json", usage=usage)
                if usage and index == 0:
                    repair = True
                    continue
                raise DeepSeekError("invalid_json", "DeepSeek вернул повреждённый или несогласованный JSON") from None
            finally:
                llm_attempt("deepseek", failure, usage)
            result = dict(content=content, input_tokens=usage[0], output_tokens=usage[1], finish_reason="stop")
            self.ledger.finish(attempt, "succeeded", "stop", usage=usage, result=result)
            return checked, result


class DeepSeekBackend:
    def __init__(self, client, scope, *, authorize=None):
        self.authorize = authorize
        self.client = client
        self.scope = scope
        # AnswerGenerator reserves output tokens separately. Our input unit is serialized bytes.
        self.context_limit = client.max_input + client.max_output

    @staticmethod
    def render(system, user):
        return system, user

    def count(self, prompt):
        return self.client.count(prompt)

    def generate_validated(self, prompt, max_tokens, validator):
        return self.client.complete(prompt, max_tokens, validator, self.scope, authorize=self.authorize)
