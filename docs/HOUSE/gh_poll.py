#!/usr/bin/env python3
"""Zero-token GitHub Issue & PR delta poller for tela's autonomous GitHub loop.

Persistent state defaults to ~/.cache/tela/gh_loop_state.json (never writes into
the git working tree). Uses GitHub HTTP ETags (If-None-Match) so NOOP polls cost
zero LLM tokens and zero rate-limit quota, while still polling active CI/CLA waits,
detecting externally closed/merged/reopened PRs & issues, and watching /gh-check feedback.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

DEFAULT_REPO = "sfumato-ai/tela"
GH_TIMEOUT_S = 30
PULLS_ENDPOINT = "repos/{repo}/pulls?state=open&per_page=100"
ISSUES_ENDPOINT = "repos/{repo}/issues?state=open&sort=updated&direction=desc&per_page=100"
SELF_AUTHORS = {"francescosaveriozuppichini", "lurenss"}
BOT_AUTHORS = {"claassistant"}
PR_STATUSES = [
    "new",
    "ongoing",
    "reviewed",
    "waiting_ci",
    "waiting_cla",
    "waiting_author",
    "waiting_visual_pick",
    "ready_to_merge",
    "merged",
    "closed",
    "ignored",
]
ISSUE_STATUSES = ["new", "ongoing", "needs_human", "waiting_user", "resolved", "ignored"]
TERMINAL_ISSUE_STATUSES = {"ignored", "resolved"}
OPEN_ISSUE_STATUSES = set(ISSUE_STATUSES) - TERMINAL_ISSUE_STATUSES
IGNORED_PR_STATUSES = {"ignored", "merged"}
CLOSED_OR_TERMINAL_PR_STATUSES = IGNORED_PR_STATUSES | {"closed"}
ACTIVE_NON_DRAFT_PR_STATUSES = set(PR_STATUSES) - CLOSED_OR_TERMINAL_PR_STATUSES
CI_WATCH_STATUSES = {"waiting_ci", "waiting_cla", "waiting_visual_pick", "reviewed", "ongoing", "ready_to_merge"}
REVIEWED_PR_STATUSES = {"reviewed", "waiting_author", "waiting_visual_pick", "ready_to_merge"}
FAIL_CONCLUSIONS = {"failure", "timed_out", "cancelled", "action_required", "startup_failure"}
SKIP_CONCLUSIONS = {"skipped", "neutral", "stale"}
CI_RE = re.compile(r"^(\d+)ok/(\d+)fail/(\d+)pend(?:/(\d+)skip)?$")
HTTP_304_RE = re.compile(r"(?:HTTP/\S+\s+304\b|HTTP\s+304\b)")


def default_state_path() -> Path:
    override = os.environ.get("TELA_GH_POLL_STATE")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "tela" / "gh_loop_state.json"


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextlib.contextmanager
def _state_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(".lock")
    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"repo": DEFAULT_REPO, "etags": {}, "prs": {}, "issues": {}, "feedback": {}, "last_poll": None}
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("etags", "prs", "issues", "feedback"):
        data.setdefault(key, {})
    return data


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def is_self_author(author: str | None) -> bool:
    return bool(author) and author.lower() in SELF_AUTHORS


def is_bot_author(author: str | None) -> bool:
    if not author:
        return True
    low = author.lower()
    return low in BOT_AUTHORS or low.endswith("[bot]")


def parse_ci_counts(ci: str | None) -> tuple[int, int, int, int] | None:
    if not ci:
        return None
    m = CI_RE.match(ci.strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4) or 0)


def parse_ci_state(ci: str | None) -> str:
    counts = parse_ci_counts(ci)
    if counts is None:
        return "unknown"
    ok, fail, pend, skip = counts
    if fail > 0:
        return "failed"
    if pend > 0 or (ok == 0 and skip == 0):
        return "pending"
    if ok == 0 and skip > 0:
        return "skipped"
    return "passed"


def _run_gh(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=GH_TIMEOUT_S)


def gh_api_etag(endpoint: str, etag: str | None) -> tuple[int, str | None, Any]:
    cmd = ["gh", "api", "-i", endpoint]
    if etag:
        cmd.extend(["-H", f"If-None-Match: {etag}"])
    proc = _run_gh(cmd)
    raw = proc.stdout
    sep = "\r\n\r\n" if "\r\n\r\n" in raw else "\n\n"
    if sep not in raw:
        if HTTP_304_RE.search(raw) or HTTP_304_RE.search(proc.stderr):
            return 304, etag, None
        raise RuntimeError(f"gh api failed ({proc.returncode}): {proc.stderr.strip() or raw[:300]}")
    head, body = raw.split(sep, 1)
    lines = head.splitlines()
    parts = lines[0].split() if lines else []
    status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else (0 if proc.returncode else 200)
    new_etag = etag
    for line in lines[1:]:
        if line.lower().startswith("etag:"):
            new_etag = line.split(":", 1)[1].strip()
            break
    if status == 304:
        return 304, new_etag, None
    if status >= 400 or proc.returncode != 0:
        raise RuntimeError(f"gh api {endpoint} -> HTTP {status}: {body[:300]} {proc.stderr[:200]}")
    return status, new_etag, json.loads(body) if body.strip() else []


def _fetch_paginated_jq(endpoint: str, jq_expr: str) -> list[dict[str, Any]] | None:
    proc = _run_gh(["gh", "api", "--paginate", endpoint, "--jq", jq_expr])
    if proc.returncode != 0:
        return None
    if not proc.stdout.strip():
        return []
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


def fetch_latest_comment(repo: str, number: int, *, is_pr: bool = False) -> dict[str, Any] | None:
    jq_comment = ".[] | {id, author: .user.login, created_at, body}"
    queries = [(f"repos/{repo}/issues/{number}/comments?per_page=100", jq_comment)]
    if is_pr:
        queries.append((f"repos/{repo}/pulls/{number}/comments?per_page=100", jq_comment))
        queries.append((
            f"repos/{repo}/pulls/{number}/reviews?per_page=100",
            '.[] | select((.body // "") != "") | {id, author: .user.login, created_at: .submitted_at, body}',
        ))
    comments: list[dict[str, Any]] = []
    for endpoint, jq_expr in queries:
        part = _fetch_paginated_jq(endpoint, jq_expr)
        if part is None:
            raise RuntimeError(f"gh api comment fetch failed: {endpoint}")
        comments.extend(part)
    human = [c for c in comments if not is_bot_author(c.get("author"))]
    if not human:
        return None
    human.sort(key=lambda c: (c.get("created_at") or "", int(c.get("id") or 0)))
    return human[-1]


def fetch_pr_checks(repo: str, sha: str) -> str:
    runs = _fetch_paginated_jq(
        f"repos/{repo}/commits/{sha}/check-runs?per_page=100",
        ".check_runs[] | {status, conclusion}",
    )
    proc = _run_gh([
        "gh", "api", f"repos/{repo}/commits/{sha}/status",
        "--jq", "[.statuses[] | {state}]",
    ])
    statuses = json.loads(proc.stdout) if proc.returncode == 0 and proc.stdout.strip() else None
    if runs is None or statuses is None:
        return "unknown"
    ok = sum(1 for r in runs if r.get("conclusion") == "success")
    fail = sum(1 for r in runs if r.get("conclusion") in FAIL_CONCLUSIONS)
    pend = sum(1 for r in runs if r.get("status") != "completed")
    skip = sum(1 for r in runs if r.get("status") == "completed" and r.get("conclusion") in SKIP_CONCLUSIONS)
    for st in statuses:
        s = st.get("state")
        if s == "success":
            ok += 1
        elif s in ("failure", "error"):
            fail += 1
        elif s == "pending":
            pend += 1
    return f"{ok}ok/{fail}fail/{pend}pend/{skip}skip"


def clip(text: str | None, limit: int) -> str:
    if not text:
        return ""
    s = " ".join(text.strip().split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _format_comment(last_c: dict[str, Any] | None, max_chars: int) -> dict[str, Any] | None:
    if not last_c:
        return None
    return {
        "id": last_c["id"],
        "author": last_c["author"],
        "created_at": last_c["created_at"],
        "excerpt": clip(last_c["body"], max_chars),
    }


def _pr_delta_base(
    number: int,
    events: list[str],
    title: str,
    author: str,
    sha: str,
    prev: dict[str, Any] | None,
    ci: str,
) -> dict[str, Any]:
    reviewed_sha = prev.get("reviewed_sha", "") if prev else ""
    self_author = is_self_author(author)
    entry: dict[str, Any] = {
        "number": number,
        "events": events,
        "title": title,
        "author": author,
        "is_self_author": self_author,
        "draft": False,
        "head_sha": sha,
        "prev_status": prev.get("status") if prev else "new",
        "prev_note": prev.get("note", "") if prev else "",
        "reviewed_sha": reviewed_sha,
        "needs_general_review": not self_author and sha != reviewed_sha,
        "ci": ci,
    }
    counts = parse_ci_counts(ci)
    if counts and counts[3] > 0:
        entry["ci_skipped"] = counts[3]
    return entry


def is_new_external_comment(last_c: dict[str, Any] | None, prev: dict[str, Any]) -> bool:
    if not last_c:
        return False
    author = last_c.get("author")
    if is_self_author(author) or is_bot_author(author):
        return False
    cid = int(last_c.get("id") or 0)
    prev_id = int(prev.get("last_comment_id") or 0)
    if prev_id and cid == prev_id:
        return False
    if prev.get("comment_id_explicit"):
        return cid != prev_id
    triaged_at = prev.get("triaged_at", "")
    return not (triaged_at and (last_c.get("created_at") or "") <= triaged_at)


def _resolve_path(path: Path) -> Path:
    return path.expanduser().resolve()


def _sha256_text(text: str | None) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def fingerprint_feedback(
    path: Path, prev: dict[str, Any] | None = None
) -> tuple[dict[str, Any], bytes | None] | None:
    resolved = _resolve_path(path)
    try:
        with resolved.open("rb") as fh:
            st = os.fstat(fh.fileno())
            if prev and prev.get("mtime_ns") == st.st_mtime_ns and prev.get("size") == st.st_size:
                return prev, None
            raw = fh.read()
    except FileNotFoundError:
        return None
    meta = {"mtime_ns": st.st_mtime_ns, "size": st.st_size, "sha256": hashlib.sha256(raw).hexdigest()}
    return meta, raw


def check_feedback_file(
    state: dict[str, Any], path: Path | None, max_chars: int
) -> tuple[dict[str, Any] | None, tuple[str, dict[str, Any]] | None]:
    if path is None:
        return None, None
    key = str(_resolve_path(path))
    prev = state.get("feedback", {}).get(key)
    fp = fingerprint_feedback(path, prev)
    if fp is None or fp[1] is None:
        return None, None
    meta, raw = fp
    if prev and prev.get("sha256") == meta["sha256"]:
        return None, (key, meta)
    if prev is None and raw.strip() in (b"", b"{}", b"[]"):
        return None, (key, meta)
    event = {
        "event": "feedback_changed",
        "path": key,
        "mtime_ns": meta["mtime_ns"],
        "sha256": meta["sha256"],
        "excerpt": clip(raw.decode("utf-8", errors="replace"), max_chars),
    }
    return event, None


def _poll_prs(
    repo: str,
    state: dict[str, Any],
    prs: list[dict[str, Any]],
    item_by_num: dict[str, dict[str, Any]],
    max_chars: int,
) -> tuple[list[dict[str, Any]], list[tuple[str, dict[str, Any]]], set[str]]:
    delta: list[dict[str, Any]] = []
    noop: list[tuple[str, dict[str, Any]]] = []
    emitted: set[str] = set()
    open_nums = {str(pr["number"]) for pr in prs}

    if len(prs) < 100:
        for num, prev in state["prs"].items():
            if prev.get("status") not in CLOSED_OR_TERMINAL_PR_STATUSES and num not in open_nums:
                emitted.add(num)
                delta.append({
                    "number": int(num),
                    "events": ["pr_closed_or_merged"],
                    "title": prev.get("title", ""),
                    "author": prev.get("author", ""),
                    "is_self_author": is_self_author(prev.get("author")),
                    "draft": bool(prev.get("draft")),
                    "head_sha": prev.get("head_sha", ""),
                    "prev_status": prev.get("status", "ongoing"),
                })

    for pr in prs:
        num = str(pr["number"])
        prev = state["prs"].get(num)
        is_draft = bool(pr.get("draft"))
        if (prev and prev.get("status") in IGNORED_PR_STATUSES) or (prev is None and is_draft):
            continue
        sha, author = pr["head"]["sha"], pr["user"]["login"]
        c_count = int(item_by_num.get(num, {}).get("comments", prev.get("comment_count", 0) if prev else 0))
        if prev is not None and is_draft:
            emitted.add(num)
            patch: dict[str, Any] = {
                "draft": True, "head_sha": sha, "updated_at": pr["updated_at"],
                "comment_count": c_count, "title": pr["title"], "author": author,
            }
            if sha != prev.get("head_sha"):
                patch["ci"] = ""
            noop.append((num, patch))
            continue

        events: list[str] = []
        last_c: dict[str, Any] | None = None
        if prev is None:
            events.append("new_pr")
        else:
            if prev.get("status") == "closed":
                events.append("pr_reopened")
            if sha != prev.get("head_sha"):
                events.append("new_commits")
            if bool(prev.get("draft")):
                events.append("draft_changed")
            if not events and (
                c_count != int(prev.get("comment_count", 0))
                or pr["updated_at"] != prev.get("updated_at")
            ):
                last_c = fetch_latest_comment(repo, pr["number"], is_pr=True)
                if is_new_external_comment(last_c, prev):
                    events.append("new_comment")
                else:
                    noop.append((num, {
                        "updated_at": pr["updated_at"], "comment_count": c_count,
                        "last_comment_id": last_c["id"] if last_c else prev.get("last_comment_id", 0),
                        "title": pr["title"], "author": author,
                    }))
        if events:
            emitted.add(num)
            if last_c is None:
                last_c = fetch_latest_comment(repo, pr["number"], is_pr=True)
            entry = _pr_delta_base(pr["number"], events, pr["title"], author, sha, prev, fetch_pr_checks(repo, sha))
            entry.update({
                "base": pr["base"]["ref"],
                "head": pr["head"]["ref"],
                "comment_count": c_count,
                "updated_at": pr["updated_at"],
                "body_excerpt": clip(pr.get("body"), max_chars),
                "last_comment": _format_comment(last_c, max_chars),
            })
            delta.append(entry)
    return delta, noop, emitted


def _poll_ci(
    repo: str, state: dict[str, Any], emitted: set[str]
) -> tuple[list[dict[str, Any]], list[tuple[str, dict[str, Any]]]]:
    delta: list[dict[str, Any]] = []
    noop: list[tuple[str, dict[str, Any]]] = []
    for num, prev in state["prs"].items():
        if num in emitted or prev.get("status") not in CI_WATCH_STATUSES or prev.get("draft"):
            continue
        sha = prev.get("head_sha", "")
        if not sha:
            continue
        ci = fetch_pr_checks(repo, sha)
        prev_ci_state = parse_ci_state(prev.get("ci"))
        new_ci_state = parse_ci_state(ci)
        prev_counts = parse_ci_counts(prev.get("ci"))
        new_counts = parse_ci_counts(ci)
        ci_event: str | None = None
        if new_ci_state == "passed" and prev_ci_state != "passed":
            ci_event = "ci_passed"
        elif new_ci_state == "failed":
            if prev_ci_state != "failed":
                ci_event = "ci_failed"
            elif prev_counts is not None and new_counts is not None:
                prev_ok, prev_fail = prev_counts[0], prev_counts[1]
                new_ok, new_fail = new_counts[0], new_counts[1]
                if new_fail > prev_fail or (
                    prev.get("status") == "waiting_cla" and new_ok > prev_ok and new_fail < prev_fail
                ):
                    ci_event = "ci_failed"
        if ci_event:
            emitted.add(num)
            entry = _pr_delta_base(int(num), [ci_event], prev.get("title", ""), prev.get("author", ""), sha, prev, ci)
            entry["prev_ci"] = prev.get("ci", "")
            delta.append(entry)
        elif ci != "unknown" and ci != prev.get("ci", ""):
            noop.append((num, {"ci": ci}))
    return delta, noop


def _poll_issues(
    repo: str, state: dict[str, Any], items: list[dict[str, Any]], max_chars: int
) -> tuple[list[dict[str, Any]], list[tuple[str, dict[str, Any]]]]:
    delta: list[dict[str, Any]] = []
    noop: list[tuple[str, dict[str, Any]]] = []
    open_issue_nums = {str(it["number"]) for it in items if "pull_request" not in it}

    if len(items) < 100:
        for num, prev in state["issues"].items():
            if prev.get("status") not in TERMINAL_ISSUE_STATUSES and prev.get("state") != "closed" and num not in open_issue_nums:
                delta.append({
                    "number": int(num),
                    "events": ["issue_closed"],
                    "title": prev.get("title", ""),
                    "author": prev.get("author", ""),
                    "prev_status": prev.get("status", "ongoing"),
                })

    for it in items:
        if "pull_request" in it:
            continue
        num = str(it["number"])
        prev = state["issues"].get(num)
        if prev and prev.get("status") == "ignored":
            continue
        c_count = int(it.get("comments", 0))
        labels = [lb["name"] for lb in it.get("labels", [])]
        author = it["user"]["login"]
        cur_body_sha = _sha256_text(it.get("body"))
        events: list[str] = []
        last_c: dict[str, Any] | None = None
        if prev is None:
            events.append("new_issue")
            if c_count > 0:
                last_c = fetch_latest_comment(repo, it["number"])
        elif prev.get("state") == "closed" or prev.get("status") == "resolved":
            events.append("issue_reopened")
            if c_count > 0:
                last_c = fetch_latest_comment(repo, it["number"])
        elif c_count != int(prev.get("comment_count", 0)) or it["updated_at"] != prev.get("updated_at"):
            last_c = fetch_latest_comment(repo, it["number"]) if c_count > 0 else None
            prev_body_sha = prev.get("body_sha256")
            if is_new_external_comment(last_c, prev):
                events.append("new_comment")
            if (
                prev_body_sha is not None
                and cur_body_sha != prev_body_sha
                and not is_self_author(author)
                and not is_bot_author(author)
            ):
                events.append("issue_edited")
            if not events:
                noop.append((num, {
                    "updated_at": it["updated_at"], "comment_count": c_count,
                    "last_comment_id": last_c["id"] if last_c else prev.get("last_comment_id", 0),
                    "body_sha256": cur_body_sha,
                    "state": it.get("state", "open"), "labels": labels,
                    "title": it["title"], "author": author,
                }))
        if events:
            delta.append({
                "number": it["number"],
                "events": events,
                "title": it["title"],
                "author": author,
                "state": it.get("state", "open"),
                "labels": labels,
                "prev_status": prev.get("status") if prev else "new",
                "prev_summary": prev.get("summary", "") if prev else "",
                "comment_count": c_count,
                "updated_at": it["updated_at"],
                "body_sha256": cur_body_sha,
                "body_excerpt": clip(it.get("body"), max_chars),
                "last_comment": _format_comment(last_c, max_chars),
            })
    return delta, noop


def _apply_fields(rec: dict[str, Any], args: argparse.Namespace, fields: tuple[tuple[str, str], ...]) -> None:
    for arg_name, key in fields:
        val = getattr(args, arg_name, None)
        if val is not None:
            rec[key] = val


def cmd_init(args: argparse.Namespace) -> int:
    repo = args.repo
    _, pr_etag, prs = gh_api_etag(PULLS_ENDPOINT.format(repo=repo), None)
    _, iss_etag, items = gh_api_etag(ISSUES_ENDPOINT.format(repo=repo), None)
    now = now_iso()
    item_by_num = {str(it["number"]): it for it in items}
    prs_map: dict[str, Any] = {}
    for pr in prs:
        if pr.get("draft"):
            continue
        num, sha, author = str(pr["number"]), pr["head"]["sha"], pr["user"]["login"]
        prs_map[num] = {
            "title": pr["title"], "author": author, "draft": False, "head_sha": sha,
            "updated_at": pr["updated_at"], "comment_count": int(item_by_num.get(num, {}).get("comments", 0)),
            "last_comment_id": 0, "reviewed_sha": sha if is_self_author(author) else "",
            "status": "ongoing", "ci": fetch_pr_checks(repo, sha), "note": "seeded at init", "triaged_at": now,
        }
    issues_map: dict[str, Any] = {}
    for it in items:
        if "pull_request" in it:
            continue
        issues_map[str(it["number"])] = {
            "title": it["title"], "author": it["user"]["login"], "state": it.get("state", "open"),
            "labels": [lb["name"] for lb in it.get("labels", [])], "updated_at": it["updated_at"],
            "comment_count": int(it.get("comments", 0)), "last_comment_id": 0,
            "body_sha256": _sha256_text(it.get("body")),
            "status": "ongoing", "summary": "seeded at init", "triaged_at": now,
        }
    feedback_map: dict[str, Any] = {}
    if args.feedback_file:
        fp = fingerprint_feedback(args.feedback_file)
        if fp is not None:
            feedback_map[str(_resolve_path(args.feedback_file))] = fp[0]

    with _state_lock(args.state):
        state = {
            "repo": repo, "etags": {"prs": pr_etag, "issues": iss_etag},
            "prs": prs_map, "issues": issues_map, "feedback": feedback_map, "last_poll": now,
        }
        save_state(args.state, state)
    print(f"INITIALIZED {args.state} for {repo}: {len(prs_map)} open PRs, {len(issues_map)} open issues")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    with _state_lock(args.state):
        state = load_state(args.state)
    repo = args.repo or state.get("repo", DEFAULT_REPO)
    etags = state["etags"]

    pr_status, new_pr_etag, prs = gh_api_etag(PULLS_ENDPOINT.format(repo=repo), etags.get("prs"))
    iss_status, new_iss_etag, items = gh_api_etag(ISSUES_ENDPOINT.format(repo=repo), etags.get("issues"))
    item_by_num = {str(it["number"]): it for it in (items or [])}

    delta_prs: list[dict[str, Any]] = []
    noop_pr_sync: list[tuple[str, dict[str, Any]]] = []
    emitted: set[str] = set()
    if pr_status != 304 and prs is not None:
        delta_prs, noop_pr_sync, emitted = _poll_prs(repo, state, prs, item_by_num, args.max_chars)

    ci_delta, ci_noop = _poll_ci(repo, state, emitted)
    delta_prs.extend(ci_delta)
    noop_pr_sync.extend(ci_noop)

    delta_issues: list[dict[str, Any]] = []
    noop_iss_sync: list[tuple[str, dict[str, Any]]] = []
    if iss_status != 304 and items is not None:
        delta_issues, noop_iss_sync = _poll_issues(repo, state, items, args.max_chars)

    feedback_event, feedback_noop = check_feedback_file(state, args.feedback_file, args.max_chars)
    polled_at = now_iso()

    if not delta_prs and not delta_issues and feedback_event is None:
        with _state_lock(args.state):
            fresh = load_state(args.state)
            for num, patch in noop_pr_sync:
                old_rec = state["prs"].get(num, {})
                cur_rec = fresh["prs"].get(num, {})
                if (
                    cur_rec.get("triaged_at") == old_rec.get("triaged_at")
                    and cur_rec.get("head_sha") == old_rec.get("head_sha")
                ):
                    fresh["prs"].setdefault(num, {}).update(patch)
            for num, patch in noop_iss_sync:
                old_rec = state["issues"].get(num, {})
                cur_rec = fresh["issues"].get(num, {})
                if cur_rec.get("triaged_at") == old_rec.get("triaged_at"):
                    fresh["issues"].setdefault(num, {}).update(patch)
            if feedback_noop is not None:
                key, meta = feedback_noop
                if fresh["feedback"].get(key) == state["feedback"].get(key):
                    fresh["feedback"][key] = meta
            fresh["etags"]["prs"], fresh["etags"]["issues"] = new_pr_etag, new_iss_etag
            fresh["last_poll"] = polled_at
            save_state(args.state, fresh)
        print("NOOP")
        return 0

    out: dict[str, Any] = {"repo": repo, "polled_at": polled_at, "prs": delta_prs, "issues": delta_issues}
    if feedback_event is not None:
        out["feedback"] = feedback_event
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 10 if args.exit_code else 0


def cmd_mark_pr(args: argparse.Namespace) -> int:
    with _state_lock(args.state):
        state = load_state(args.state)
        num = str(args.number)
        rec = state["prs"].setdefault(num, {})
        prev_sha = rec.get("head_sha")
        if args.sha:
            rec["head_sha"] = args.sha
            if prev_sha and args.sha != prev_sha and args.ci is None:
                rec["ci"] = ""
        if args.reviewed_sha is not None:
            rec["reviewed_sha"] = args.reviewed_sha
        elif rec.get("head_sha") and args.status in REVIEWED_PR_STATUSES:
            rec["reviewed_sha"] = rec["head_sha"]
        _apply_fields(rec, args, (
            ("status", "status"), ("draft", "draft"), ("comment_count", "comment_count"),
            ("last_comment_id", "last_comment_id"), ("updated_at", "updated_at"),
            ("ci", "ci"), ("note", "note"), ("title", "title"), ("author", "author"),
        ))
        if args.draft is None and args.status in ACTIVE_NON_DRAFT_PR_STATUSES:
            rec["draft"] = False
        if rec.get("status") in ACTIVE_NON_DRAFT_PR_STATUSES and not rec.get("head_sha"):
            print(f"error: mark-pr #{num} with active status={rec.get('status')} requires --sha", file=sys.stderr)
            return 2
        if args.last_comment_id is not None:
            rec["comment_id_explicit"] = True
        rec["triaged_at"] = now_iso()
        save_state(args.state, state)
    print(f"MARKED PR #{num}: status={rec.get('status')} sha={rec.get('head_sha', '')[:7]}")
    return 0


def cmd_ignore_pr(args: argparse.Namespace) -> int:
    with _state_lock(args.state):
        state = load_state(args.state)
        num = str(args.number)
        rec = state["prs"].setdefault(num, {})
        rec["status"] = "ignored"
        if args.note:
            rec["note"] = args.note
        rec["triaged_at"] = now_iso()
        save_state(args.state, state)
    print(f"IGNORED PR #{num}: {rec.get('note', 'parked')}")
    return 0


def cmd_mark_issue(args: argparse.Namespace) -> int:
    with _state_lock(args.state):
        state = load_state(args.state)
        num = str(args.number)
        rec = state["issues"].setdefault(num, {})
        _apply_fields(rec, args, (
            ("status", "status"), ("summary", "summary"), ("comment_count", "comment_count"),
            ("last_comment_id", "last_comment_id"), ("updated_at", "updated_at"),
            ("body_sha256", "body_sha256"), ("state_label", "state"),
            ("title", "title"), ("author", "author"),
        ))
        if args.labels is not None:
            rec["labels"] = [s.strip() for s in args.labels.split(",") if s.strip()]
        if args.state_label is None and args.status in OPEN_ISSUE_STATUSES:
            rec["state"] = "open"
        if args.last_comment_id is not None:
            rec["comment_id_explicit"] = True
        rec["triaged_at"] = now_iso()
        save_state(args.state, state)
    print(f"MARKED ISSUE #{num}: status={rec.get('status')}")
    return 0


def cmd_mark_feedback(args: argparse.Namespace) -> int:
    key = str(_resolve_path(args.path))
    fp = fingerprint_feedback(args.path)
    with _state_lock(args.state):
        state = load_state(args.state)
        if args.sha256:
            meta = dict(fp[0]) if fp is not None and fp[0]["sha256"] == args.sha256 else {"mtime_ns": 0, "size": 0}
            meta["sha256"] = args.sha256
            state["feedback"][key] = meta
            msg = f"MARKED FEEDBACK {key}: sha256={args.sha256[:12]}"
        elif fp is None:
            state["feedback"].pop(key, None)
            msg = f"CLEARED FEEDBACK {key} (missing)"
        else:
            state["feedback"][key] = fp[0]
            msg = f"MARKED FEEDBACK {key}: sha256={fp[0]['sha256'][:12]}"
        save_state(args.state, state)
    print(msg)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    state = load_state(args.state)
    print(f"State: {args.state} | Repo: {state.get('repo')} | Last poll: {state.get('last_poll')}")
    print(f"Tracked PRs ({len(state['prs'])}):")
    for num, r in sorted(state["prs"].items(), key=lambda kv: int(kv[0]), reverse=True):
        draft_tag = "D" if r.get("draft") else " "
        print(
            f"  PR #{int(num):3d} {draft_tag} [{r.get('status', '?'):19s}] "
            f"sha={r.get('head_sha', '')[:7]:7s} rev={r.get('reviewed_sha', '')[:7]:7s} "
            f"ci={r.get('ci', '-'):19s} cmts={r.get('comment_count', 0):2d} | "
            f"{r.get('author', '?'):16s} | {r.get('title', '')[:44]}"
        )
    print(f"Tracked Issues ({len(state['issues'])}):")
    for num, r in sorted(state["issues"].items(), key=lambda kv: int(kv[0]), reverse=True)[:25]:
        lbs = ",".join(r.get("labels", []))[:24]
        print(
            f"  #{int(num):3d}    [{r.get('status', '?'):14s}] "
            f"cmts={r.get('comment_count', 0):2d} [{lbs:24s}] | {r.get('author', '?'):16s} | {r.get('title', '')[:48]}"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-token GitHub Issue & PR delta poller.")
    ap.add_argument("--state", type=Path, default=default_state_path(), help="Path to state JSON")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Seed state from current open PRs and issues")
    p_init.add_argument("--repo", default=DEFAULT_REPO)
    p_init.add_argument("--feedback-file", type=Path, default=None, help="Optional feedback.json to seed")
    p_init.set_defaults(fn=cmd_init)

    p_chk = sub.add_parser("check", help="ETag-cached delta poll (prints NOOP or compact JSON)")
    p_chk.add_argument("--repo", default=None)
    p_chk.add_argument("--exit-code", action="store_true", help="Exit 0 on NOOP, 10 when changes exist")
    p_chk.add_argument("--max-chars", type=int, default=600)
    p_chk.add_argument("--feedback-file", type=Path, default=None, help="Watch feedback.json for mtime/hash changes")
    p_chk.set_defaults(fn=cmd_check)

    p_mp = sub.add_parser("mark-pr", help="Update persistent tracking for a PR")
    p_mp.add_argument("number", type=int)
    p_mp.add_argument("--sha", default=None, help="Head SHA (invalidates stale ci on change)")
    p_mp.add_argument("--reviewed-sha", default=None)
    p_mp.add_argument("--status", choices=PR_STATUSES)
    p_mp.add_argument("--draft", action=argparse.BooleanOptionalAction, default=None, help="Persist PR draft state")
    p_mp.add_argument("--comment-count", type=int, default=None)
    p_mp.add_argument("--last-comment-id", type=int, default=None)
    p_mp.add_argument("--updated-at", default=None)
    p_mp.add_argument("--ci", default=None)
    p_mp.add_argument("--note", default=None)
    p_mp.add_argument("--title", default=None)
    p_mp.add_argument("--author", default=None)
    p_mp.set_defaults(fn=cmd_mark_pr)

    p_ip = sub.add_parser("ignore-pr", help="Ignore/park a PR so future polls burn 0 tokens")
    p_ip.add_argument("number", type=int)
    p_ip.add_argument("--note", default=None)
    p_ip.set_defaults(fn=cmd_ignore_pr)

    p_mi = sub.add_parser("mark-issue", help="Update persistent tracking for an issue")
    p_mi.add_argument("number", type=int)
    p_mi.add_argument("--status", choices=ISSUE_STATUSES)
    p_mi.add_argument("--summary", default=None)
    p_mi.add_argument("--comment-count", type=int, default=None)
    p_mi.add_argument("--last-comment-id", type=int, default=None)
    p_mi.add_argument("--updated-at", default=None)
    p_mi.add_argument("--body-sha256", default=None, help="Issue body sha256 from check delta")
    p_mi.add_argument("--issue-state", dest="state_label", choices=["open", "closed"], default=None)
    p_mi.add_argument("--labels", default=None, help="Comma-separated label names")
    p_mi.add_argument("--title", default=None)
    p_mi.add_argument("--author", default=None)
    p_mi.set_defaults(fn=cmd_mark_issue)

    p_mf = sub.add_parser("mark-feedback", help="Record feedback.json fingerprint after handling clicks")
    p_mf.add_argument("path", type=Path)
    p_mf.add_argument("--sha256", default=None, help="Ack exact sha256 from feedback_changed event")
    p_mf.set_defaults(fn=cmd_mark_feedback)

    p_st = sub.add_parser("status", help="Show tracked PRs and issues")
    p_st.set_defaults(fn=cmd_status)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
