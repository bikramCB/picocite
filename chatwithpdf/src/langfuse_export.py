"""Send one finished chat to Langfuse with the official SDK.

The SDK does not write each nested observation to Langfuse as it is created.
It buffers observations in this process and a background thread flushes them.
This module builds the nested trace after the answer is ready, then flushes
on a daemon thread so the chat response does not wait. No keys means nothing
is sent. A Langfuse outage does not change the answer.
"""
import os
import threading

_STEP_TYPES = {
    "embed": "embedding",
    "hybrid_search": "retriever",
    "rerank": "retriever",
    "retrieved": "retriever",
    "guardrail": "guardrail",
    "generate": "generation",
    "route": "span",
    "rewrite": "span",
    "refuse": "guardrail",
}

_CLIENT = None
_CLIENT_LOCK = threading.Lock()


def enabled() -> bool:
    return bool(_secret_key() and _public_key())


def mark(session) -> None:
    """Record whether this process will copy the trace. Never raises."""
    try:
        session.langfuse = "on" if enabled() else "off"
    except Exception:
        return


def export_chat(session, payload: dict) -> None:
    """Queue the finished question. A Langfuse outage does not change the answer."""
    if not enabled() or not isinstance(payload, dict) or not payload.get("trace_id"):
        return
    threading.Thread(
        target=_export_payload,
        args=(payload, True),
        daemon=True,
        name="langfuse-chat",
    ).start()


def export_saved(payload: dict, wait: bool = True) -> str:
    """Send one trace that is already on disk. Used to copy a day into Langfuse."""
    if not enabled():
        return "Langfuse keys are not set"
    if not isinstance(payload, dict) or not payload.get("trace_id"):
        return "trace has no id"
    if wait:
        return _export_payload(payload, True)
    export_chat(None, payload)
    return ""


def export_score(trace_id: str, name: str, value, comment: str = "") -> None:
    if not enabled() or not trace_id or not name or value is None:
        return
    try:
        number = float(value)
    except (TypeError, ValueError):
        return
    threading.Thread(
        target=_send_score,
        args=(trace_id, name, number, comment),
        daemon=True,
        name="langfuse-score",
    ).start()


def export_scores(trace_id: str, scores: dict) -> None:
    if not isinstance(scores, dict):
        return
    for name, value in scores.items():
        export_score(trace_id, name, value)


def _export_payload(payload: dict, flush: bool) -> str:
    try:
        client = _client()
        if client is None:
            return "Langfuse SDK is not installed"
        _write_trace(client, payload)
        _write_payload_scores(client, payload)
        if flush:
            client.flush()
        return ""
    except Exception as exc:
        message = str(exc)[:240]
        print(f"WARNING: Langfuse did not accept the trace ({message}).")
        return message


def _propagate_attributes(**kwargs):
    try:
        from langfuse import propagate_attributes
        return propagate_attributes(**kwargs)
    except Exception:
        from contextlib import nullcontext
        return nullcontext()


def _write_trace(client, payload: dict) -> None:
    trace_id = payload["trace_id"]
    query = payload.get("query") or ""
    answer = payload.get("answer") or ""
    chunks = _chunk_output(payload.get("retrieved") or payload.get("context") or [])
    metadata = _metadata(payload)
    user_id = payload.get("user_id") or None
    session_id = payload.get("session_id") or None
    tags = ["medical-rag"]
    day = payload.get("session_day") or ""
    if day:
        tags.append(f"day:{day}")
    steps = _steps(payload)

    with client.start_as_current_observation(
        as_type="span",
        name="medical-rag-chat",
        trace_context={"trace_id": trace_id},
        input=query,
        metadata=metadata,
    ) as root:
        with _propagate_attributes(
            user_id=user_id,
            session_id=session_id,
            metadata=metadata,
            tags=tags,
        ):
            for step in steps:
                name = step["name"]
                observation_type = _STEP_TYPES.get(name, "span")
                kwargs = {
                    "as_type": observation_type,
                    "name": name,
                    "metadata": {"latency_ms": step.get("latency_ms")},
                }
                if name in {"hybrid_search", "rerank", "retrieved"}:
                    kwargs["input"] = payload.get("rewritten") or query
                    kwargs["output"] = chunks
                elif name == "generate":
                    kwargs["input"] = payload.get("rewritten") or query
                    kwargs["output"] = answer
                    kwargs["model"] = os.getenv("VERTEX_CHAT_MODEL") or "gemini-3.5-flash"
                with client.start_as_current_observation(**kwargs) as observation:
                    if name == "generate":
                        update = {
                            "usage_details": {
                                "input": int(payload.get("prompt_tokens") or 0),
                                "output": int(payload.get("completion_tokens") or 0),
                            }
                        }
                        if payload.get("cost_usd") is not None:
                            update["cost_details"] = {"total": payload.get("cost_usd")}
                        observation.update(**update)
            if chunks and not any(step["name"] in {"rerank", "retrieved", "hybrid_search"} for step in steps):
                with client.start_as_current_observation(
                    as_type="retriever",
                    name="retrieved",
                    input=payload.get("rewritten") or query,
                    output=chunks,
                ):
                    pass
        root.update(output=answer)


def _write_payload_scores(client, payload: dict) -> None:
    trace_id = payload.get("trace_id") or ""
    for score in _scores(payload):
        client.create_score(
            name=score["name"],
            value=score["value"],
            trace_id=trace_id,
            data_type="NUMERIC",
            comment=score.get("comment"),
        )


def _send_score(trace_id: str, name: str, value: float, comment: str) -> None:
    try:
        client = _client()
        if client is None:
            return
        client.create_score(
            name=name,
            value=value,
            trace_id=trace_id,
            data_type="NUMERIC",
            comment=(comment or None),
        )
        client.flush()
    except Exception as exc:
        print(f"WARNING: Langfuse score was not sent ({exc}).")


def _steps(payload: dict) -> list:
    logged = payload.get("span_log") if isinstance(payload.get("span_log"), list) else []
    if logged:
        steps = []
        for item in logged:
            name = (item or {}).get("name") or ""
            if name:
                steps.append({
                    "name": name,
                    "latency_ms": item.get("latency_ms"),
                })
        if steps:
            return steps
    stages = payload.get("stages_ms") if isinstance(payload.get("stages_ms"), dict) else {}
    order = ["route", "rewrite", "embed", "hybrid_search", "rerank", "generate", "guardrail"]
    names = [name for name in order if name in stages]
    names.extend(name for name in stages if name not in names)
    return [{"name": name, "latency_ms": stages.get(name)} for name in names]


def _metadata(payload: dict) -> dict:
    metadata = {
        "pdf": payload.get("pdf_url") or "",
        "doc_id": payload.get("doc_id") or "",
        "route": payload.get("route") or "",
        "rewritten": payload.get("rewritten") or "",
        "session_day": payload.get("session_day") or "",
        "cost_usd": payload.get("cost_usd"),
        "prompt_tokens": payload.get("prompt_tokens") or 0,
        "completion_tokens": payload.get("completion_tokens") or 0,
        "top_rerank_score": payload.get("top_rerank_score"),
        "graph_runtime": payload.get("graph_runtime") or "",
        "wall_ms": payload.get("wall_ms"),
    }
    ranked = payload.get("retrieval_at_k") if isinstance(payload.get("retrieval_at_k"), dict) else {}
    if ranked.get("precision_at_k") is not None:
        metadata["precision_at_k"] = ranked.get("precision_at_k")
        metadata["recall_at_k"] = ranked.get("recall_at_k")
    return {key: value for key, value in metadata.items() if value not in (None, "")}


def _scores(payload: dict) -> list:
    ranked = payload.get("retrieval_at_k") if isinstance(payload.get("retrieval_at_k"), dict) else {}
    judge = payload.get("judge") if isinstance(payload.get("judge"), dict) else {}
    scores = dict(judge.get("scores") or {})
    for name in ("precision_at_k", "recall_at_k"):
        if ranked.get(name) is not None and scores.get(name) is None:
            scores[name] = ranked[name]
    feedback = payload.get("feedback") if isinstance(payload.get("feedback"), dict) else {}
    vote = (feedback.get("vote") or "").strip().lower()
    if vote in {"up", "down"}:
        scores["user_vote"] = 1 if vote == "up" else 0
    events = []
    for name, value in scores.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        item = {"name": name, "value": number}
        if name == "user_vote" and feedback.get("comment"):
            item["comment"] = str(feedback.get("comment"))[:500]
        events.append(item)
    return events


def _chunk_output(rows) -> list:
    compact = []
    for row in list(rows or []):
        if not isinstance(row, dict):
            continue
        compact.append({
            "rank": row.get("rank"),
            "page": row.get("page"),
            "section": row.get("section") or "",
            "doc_role": row.get("doc_role") or "main",
            "chunk_index": row.get("chunk_index"),
            "rerank_score": row.get("rerank_score"),
            "text": row.get("text") or "",
        })
    return compact


def _client():
    global _CLIENT
    if not enabled():
        return None
    with _CLIENT_LOCK:
        if _CLIENT is not None:
            return _CLIENT
        try:
            from langfuse import Langfuse
        except ImportError:
            print("WARNING: langfuse is not installed, so this chat stayed off Langfuse.")
            return None
        kwargs = {
            "public_key": _public_key(),
            "secret_key": _secret_key(),
        }
        host = _host()
        if host:
            kwargs["base_url"] = host
        _CLIENT = Langfuse(**kwargs)
        return _CLIENT


def _clean_env(value: str) -> str:
    """Docker --env-file keeps surrounding quotes. Langfuse then builds a bad URL."""
    text = (value or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text


def _secret_key() -> str:
    return _clean_env(os.getenv("LANGFUSE_SECRET_KEY") or "")


def _public_key() -> str:
    return _clean_env(os.getenv("LANGFUSE_PUBLIC_KEY") or os.getenv("LANGFUSE_PROJECT_ID") or "")


def _host() -> str:
    host = _clean_env(os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or "")
    if host and not host.startswith(("http://", "https://")):
        print(f"WARNING: Langfuse host is not an http URL ({host[:40]}).")
        return ""
    return host.rstrip("/")
