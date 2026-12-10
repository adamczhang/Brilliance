"""Context and compaction for a scoped Goose ACP conversation."""

import math
import re
import secrets

from attachments import GooseError
from goose_acp import AcpDisconnected, AcpRemoteError, AcpTimeout, PREFIX


REPORT = PREFIX + "context/report"
PROMPT = "session/prompt"
MANAGED_PROVIDERS = {"claude-code", "gemini-cli"}
COMPACTED = "Context compacted. Earlier messages are still in the transcript."
COST_SOURCES = {"estimated", "provider_reported"}


def tokens(value):
    return value if type(value) is int and 0 <= value <= 2**53 - 1 else None


def cost_amount(value):
    return value if type(value) in (int, float) and 0 <= value <= 1e12 else None


def costs(usage):
    amount = cost_amount(usage.get("cost"))
    if amount is None:
        return None
    source = usage.get("costSource")
    return {"amount": amount, "currency": "USD", "source": source if source in COST_SOURCES else None}


class ContextUsage:
    """Goose's two usage notifications are snapshots of the same counters."""

    def __init__(self):
        self.used = self.limit = None
        self.totals = {}
        self.cost = None
        self.estimated = False
        self.has_unpriced = False
        self.message_inference = {}

    def clear_window(self):
        self.used = self.limit = None

    def update(self, usage):
        used = tokens(usage.get("used"))
        limit = tokens(usage.get("size", usage.get("contextLimit"))) or None
        if used is not None:
            self.used = used
        if limit is not None:
            self.limit = limit
        for field in ("accumulatedInputTokens", "accumulatedOutputTokens"):
            total = tokens(usage.get(field))
            if total is not None:
                self.totals[field] = total
        standard = usage.get("cost", {})
        amount = cost_amount(standard.get("amount"))
        currency = standard.get("currency", "")
        if amount is not None and re.fullmatch(r"[A-Z]{3}", currency):
            self.cost = {"amount": amount, "currency": currency}
        elif (amount := cost_amount(usage.get("accumulatedCost"))) is not None:
            self.cost = {"amount": amount, "currency": "USD"}

    def message(self, key, usage):
        cost = costs(usage)
        if not key:
            self.estimated |= bool(cost and cost["source"] == "estimated")
            return
        # A repeated notification describes the same inference. Prefer the
        # provider's value when both a canonical estimate and actual cost exist.
        previous = self.message_inference.get(key, {})
        if costs(previous) and (not cost or previous.get("costSource") == "provider_reported"
                                and cost["source"] != "provider_reported"):
            usage = {**usage, "cost": previous["cost"], "costSource": previous.get("costSource")}
        self.message_inference[key] = {**previous, **usage}
        if len(self.message_inference) > 512:
            expired = self.message_inference.pop(next(iter(self.message_inference)))
            self.has_unpriced |= costs(expired) is None
            self.estimated |= expired.get("costSource") == "estimated"

    def snapshot(self, local):
        entries = list(self.message_inference.values())
        prices = [price for entry in entries if (price := costs(entry))]
        total = self.cost
        if total:
            partial = (self.has_unpriced or len(prices) != len(entries)) and not local
            # A cumulative amount may span multiple models, and ACP does not say
            # how much of it is estimated. Replay supplies per-message provenance.
            source = "estimated" if self.estimated or any(price["source"] == "estimated" for price in prices) else None
            if not source and prices and all(price["source"] == "provider_reported" for price in prices):
                if total["currency"] == "USD" and math.isclose(sum(price["amount"] for price in prices), total["amount"]):
                    source = "provider_reported"
            total = {**total, "source": source, "partial": partial}
        return {"used": self.used, "limit": self.limit, "totals": self.totals, "cost": total}


def context_report(result, clean):
    def part(entry):
        if not isinstance(entry, dict) or tokens(entry.get("tokenCount")) is None:
            return None
        return {**{field: clean(entry[field], 400) for field in ("label", "source", "category")
                   if isinstance(entry.get(field), str)}, "tokenCount": entry["tokenCount"]}

    def array(entry, field):
        value = entry.get(field)
        return value if isinstance(value, list) else []

    model = result.get("model")
    if not isinstance(model, dict) or tokens(result.get("totalTokens")) is None:
        raise GooseError("Goose returned an invalid context report.")
    segments = []
    for section in array(result, "segments")[:256]:
        if entry := part(section):
            entry["parts"] = [value for item in array(section, "parts")[:128] if (value := part(item))]
            segments.append(entry)
    return {"model": {**{field: clean(model[field], 400) for field in ("provider", "modelName")
                         if isinstance(model.get(field), str)}, "contextLimit": tokens(model.get("contextLimit")) or None},
            "totalTokens": result["totalTokens"], "segments": segments,
            "providerManagesContext": result.get("providerManagesContext") is True,
            "autoCompactionPending": result.get("autoCompactionPending") is True}


class ChatContext:
    def __init__(self):
        self.scope = None
        self.report_state = "unknown"
        self.manual = None
        self.auto_completed = False

    def sync(self, session):
        scope = (session.acp.generation if session.acp else None, session.provider, session.model, session.local)
        if self.scope != scope:
            if self.scope and scope[0] == self.scope[0]:
                session.projection.context_usage.clear_window()
            self.scope = scope
            self.report_state = "managed" if not session.local and session.provider in MANAGED_PROVIDERS else "unknown"
        return self.scope

    def ready_to_compact(self, session):
        return (self.report_state != "managed" and any(row["name"] == "compact" for row in session.projection.commands)
                and any(row["role"] == "goose" and row["text"] and not row.get("context_retired")
                        for row in session.messages))

    def identity(self, session):
        return {"session": session.id, "generation": session.generation, "connection": self.scope[0],
                "provider": session.provider, "model": session.model, "local": session.local}

    def snapshot(self, session):
        self.sync(session)
        return {"identity": self.identity(session), "report": self.report_state,
                "usage": session.projection.context_usage.snapshot(session.local),
                "can_compact": self.ready_to_compact(session), "compacting": self.manual is not None,
                "notices": notices(session.events)}

    def validate(self, session, body):
        self.sync(session)
        if type(body.get("generation")) is not int or type(body.get("connection")) is not int:
            raise GooseError("Reopen Context X-Ray to get the current conversation.")
        if any(body.get(key) != value for key, value in self.identity(session).items()):
            raise GooseError("The conversation or model changed. Reopen Context X-Ray.")

    def status(self, session, status):
        text = status.get("message", "")
        if text == "Compacting the conversation..." or text.endswith("Performing auto-compaction..."):
            self.auto_completed = False
        elif text == "Compaction complete" or text.startswith("Context compacted \u2014"):
            if self.manual is not None:
                self.manual["confirmed"] = True
            elif not self.auto_completed:
                self.notice(session, COMPACTED)
                self.auto_completed = True

    def notice(self, session, text, failed=False, native_messages=()):
        row = session.messages[-1] if session.messages else {}
        session.event("context_notice", {"id": secrets.token_hex(8), "after": row.get("id"),
                                         "text": text, "failed": failed, "native_messages": list(native_messages)})

    def run_compact(self, session, acp, session_id, pending):
        reason = error = ""
        disconnected = False
        try:
            reason = acp.reply(PROMPT, *pending, 300).get("stopReason", "")
        except GooseError as exc:
            error = session.cleaned(str(exc), 500)
            disconnected = isinstance(exc, (AcpDisconnected, AcpTimeout))
        finally:
            with session.chat.lock:
                manual, self.manual = self.manual, None
                session.disconnect_engine()
                session.operating = False
                if session.chat.current is session:
                    if disconnected:
                        session.state = "failed"
                        session.failure = "disconnected"
                        session.chat.worker(acp.close, session_id)
                    confirmed = manual["confirmed"] or manual["text"].strip() == "Compaction complete"
                    if not error and (reason != "end_turn" or not confirmed):
                        error = "Goose did not confirm compaction. Your transcript is still available."
                    self.notice(session, error or COMPACTED, failed=bool(error), native_messages=manual["rows"])
                    session.archive(commit=not error or confirmed)
                    session.chat.touch()


def notices(events):
    return [{**event["data"], "time": event.get("time")} for event in events[-512:]
            if isinstance(event, dict) and event.get("kind") == "context_notice"
            and isinstance(event.get("data"), dict)][-60:]


def compacted_control_rows(events):
    return {message for notice in notices(events) if isinstance(notice.get("native_messages"), list)
            for message in notice["native_messages"][:32] if isinstance(message, str)}


def report(chat, body):
    if not isinstance(body.get("session"), str) or type(body.get("generation")) is not int:
        raise GooseError("Open a conversation before requesting Context X-Ray.")

    def fetch(session):
        with chat.lock:
            feature = session.context_view
            feature.validate(session, body)
            acp, session_id = session.acp, session.session_id
            if feature.report_state == "unavailable":
                return {"identity": feature.identity(session), "unavailable": True}
        try:
            result = context_report(acp.request(REPORT, {"sessionId": session_id}, 9), session.cleaned)
        except AcpRemoteError as error:
            if error.code != -32601:
                raise GooseError(session.cleaned(str(error), 500)) from error
            result = {"unavailable": True}
        with chat.lock:
            feature.validate(session, body)
            if "unavailable" in result:
                if feature.report_state != "managed":
                    feature.report_state = "unavailable"
            else:
                feature.report_state = "managed" if result["providerManagesContext"] else "available"
            return {"identity": feature.identity(session), **result}

    return chat.idle(fetch, chat_id=body["session"], expected_generation=body["generation"])


def compact(chat, body):
    with chat.lock:
        session = chat.current
        if not session or session.state != "ready" or session.busy or session.operating:
            raise GooseError("Wait for Goose to be ready before compacting the conversation.")
        feature = session.context_view
        feature.validate(session, body)
        if feature.report_state == "managed":
            raise GooseError("This provider manages its own context.")
        if not feature.ready_to_compact(session):
            raise GooseError("Compact is unavailable for this conversation.")
        acp, session_id = session.acp, session.session_id
        pending = acp.begin(PROMPT, {"sessionId": session_id, "prompt": [{"type": "text", "text": "/compact"}]})
        feature.manual = {"text": "", "confirmed": False, "rows": []}
        session.operating = True
        chat.touch()
        chat.worker(feature.run_compact, session, acp, session_id, pending)
        return {"ok": True}


def register(dashboard):
    for asset in ("goose_context.js", "goose_context.css"):
        dashboard.register_feature_asset(asset)
    dashboard.register_feature_route("POST", "/api/goose/context/report",
                                     lambda _query, body: report(dashboard.chat, body))
    dashboard.register_feature_route("POST", "/api/goose/context/compact",
                                     lambda _query, body: compact(dashboard.chat, body))
