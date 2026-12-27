"""Persistent local state store for tracked async jobs (jobs.json) and spend ledger (ledger.jsonl)."""

from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import redact_data

ACTIVE_STATUSES = {"IN_QUEUE", "IN_PROGRESS"}


def utc_now() -> dt.datetime:
    return dt.datetime.now(tz=dt.timezone.utc)


def utc_now_iso() -> str:
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_today_str() -> str:
    return utc_now().strftime("%Y-%m-%d")


def _extract_date(record: Dict[str, Any]) -> str:
    d = record.get("date")
    if isinstance(d, str) and len(d) >= 10:
        return d[:10]
    ts = record.get("timestamp") or record.get("created_at") or ""
    if isinstance(ts, str) and len(ts) >= 10:
        return ts[:10]
    return utc_today_str()


class GatewayLedger:
    """Thread/process-resilient persistence for fal_studio_gateway jobs and USD spend tracking."""

    def __init__(self, state_dir: Path, fal_key: Optional[str] = None) -> None:
        self.state_dir = Path(state_dir).resolve()
        self._fal_key = fal_key

    @property
    def jobs_path(self) -> Path:
        return self.state_dir / "jobs.json"

    @property
    def ledger_path(self) -> Path:
        return self.state_dir / "ledger.jsonl"

    def _ensure_dir(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Persistent jobs.json
    # ------------------------------------------------------------------
    def load_jobs(self) -> Dict[str, Dict[str, Any]]:
        if not self.jobs_path.is_file():
            return {}
        try:
            raw = json.loads(self.jobs_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if isinstance(raw, dict):
            if "jobs" in raw and isinstance(raw["jobs"], dict):
                return {str(k): dict(v) for k, v in raw["jobs"].items() if isinstance(v, dict)}
            return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}
        return {}

    def _save_jobs(self, jobs: Dict[str, Dict[str, Any]]) -> None:
        self._ensure_dir()
        safe_payload = redact_data({"version": 1, "jobs": jobs}, self._fal_key)
        fd, tmp_name = tempfile.mkstemp(prefix=".jobs_", suffix=".tmp", dir=str(self.state_dir))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(safe_payload, fh, ensure_ascii=False, indent=2)
                fh.flush()
            os.replace(tmp_path, self.jobs_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def get_job(self, request_id: str) -> Optional[Dict[str, Any]]:
        return self.load_jobs().get(request_id)

    def upsert_job(self, request_id: str, fields: Dict[str, Any]) -> Dict[str, Any]:
        jobs = self.load_jobs()
        existing = dict(jobs.get(request_id) or {})
        existing.update(fields)
        existing["request_id"] = request_id
        existing.setdefault("created_at", utc_now_iso())
        existing["updated_at"] = utc_now_iso()
        safe_job = redact_data(existing, self._fal_key)
        jobs[request_id] = safe_job
        self._save_jobs(jobs)
        return safe_job

    def list_jobs(
        self,
        *,
        status: Optional[str] = None,
        endpoint_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        jobs = list(self.load_jobs().values())
        if status and status.strip():
            st = status.strip().upper()
            jobs = [j for j in jobs if str(j.get("status", "")).upper() == st]
        if endpoint_id and endpoint_id.strip():
            ep = endpoint_id.strip().strip("/").lower()
            jobs = [j for j in jobs if ep in str(j.get("endpoint_id", "")).lower()]
        jobs.sort(key=lambda j: str(j.get("created_at") or ""), reverse=True)
        return jobs[: max(1, int(limit))]

    def job_counts(self) -> Dict[str, int]:
        jobs = self.load_jobs().values()
        total = 0
        active = 0
        for job in jobs:
            total += 1
            if str(job.get("status", "")).upper() in ACTIVE_STATUSES:
                active += 1
        return {"tracked_jobs_count": total, "active_jobs_count": active}

    # ------------------------------------------------------------------
    # Persistent ledger.jsonl
    # ------------------------------------------------------------------
    def record_entry(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        self._ensure_dir()
        rec = dict(entry)
        ts = rec.get("timestamp") or utc_now_iso()
        rec["timestamp"] = ts
        rec["date"] = _extract_date(rec)
        safe_rec = redact_data(rec, self._fal_key)
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(safe_rec, ensure_ascii=False) + "\n")
            fh.flush()
        return safe_rec

    def read_raw_entries(self) -> List[Dict[str, Any]]:
        if not self.ledger_path.is_file():
            return []
        entries: List[Dict[str, Any]] = []
        with self.ledger_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                    if isinstance(obj, dict):
                        entries.append(obj)
                except json.JSONDecodeError:
                    continue
        return entries

    def effective_runs(self) -> List[Dict[str, Any]]:
        """Deduplicate ledger entries by request_id so async submit + completion never double-count spend."""
        raw = self.read_raw_entries()
        by_req: Dict[str, Dict[str, Any]] = {}
        standalone: List[Dict[str, Any]] = []

        for entry in raw:
            req_id = entry.get("request_id")
            if not req_id:
                standalone.append(entry)
                continue
            key = str(req_id)
            prev = by_req.get(key)
            if prev is None:
                by_req[key] = dict(entry)
            else:
                merged = dict(prev)
                # Preserve original created date when updating completion/cancellation on the same request
                orig_date = prev.get("date")
                merged.update({k: v for k, v in entry.items() if v is not None})
                if orig_date and entry.get("status") != "COMPLETED":
                    merged["date"] = orig_date
                # If a job was already completed, don't let a stale status wipe actual/estimated cost
                if prev.get("status") == "COMPLETED" and entry.get("status") == "CANCELLED":
                    merged["status"] = "COMPLETED"
                    merged["estimated_usd"] = prev.get("estimated_usd", 0.0)
                    merged["actual_usd"] = prev.get("actual_usd")
                by_req[key] = merged

        combined = list(by_req.values()) + standalone
        combined.sort(key=lambda r: str(r.get("timestamp") or ""))
        return combined

    @staticmethod
    def _effective_cost(run: Dict[str, Any]) -> float:
        status = str(run.get("status") or "").upper()
        if status == "CANCELLED":
            return 0.0
        actual = run.get("actual_usd")
        if actual is not None:
            try:
                return max(0.0, float(actual))
            except (TypeError, ValueError):
                pass
        est = run.get("estimated_usd")
        if est is not None:
            try:
                return max(0.0, float(est))
            except (TypeError, ValueError):
                pass
        return 0.0

    def today_spent_usd(self, today: Optional[str] = None) -> float:
        target_day = today or utc_today_str()
        total = 0.0
        for run in self.effective_runs():
            if _extract_date(run) == target_day:
                total += self._effective_cost(run)
        return round(total, 6)

    def summarize(
        self,
        *,
        days: int = 30,
        endpoint_id: Optional[str] = None,
        today: Optional[str] = None,
    ) -> Dict[str, Any]:
        days_clamped = max(1, min(365, int(days)))
        if today:
            end_date = dt.date.fromisoformat(today[:10])
        else:
            end_date = utc_now().date()
        start_date = end_date - dt.timedelta(days=days_clamped - 1)
        start_str = start_date.isoformat()
        end_str = end_date.isoformat()

        ep_filter = endpoint_id.strip().strip("/").lower() if endpoint_id and endpoint_id.strip() else None

        runs = self.effective_runs()
        filtered: List[Dict[str, Any]] = []
        for r in runs:
            d = _extract_date(r)
            if d < start_str or d > end_str:
                continue
            if ep_filter and ep_filter not in str(r.get("endpoint_id", "")).lower():
                continue
            filtered.append(r)

        total_usd = 0.0
        by_ep_acc: Dict[str, Dict[str, Any]] = {}
        daily_acc: Dict[str, Dict[str, Any]] = {}

        for r in filtered:
            cost = self._effective_cost(r)
            total_usd += cost
            ep = str(r.get("endpoint_id") or "unknown")
            d = _extract_date(r)

            ep_bucket = by_ep_acc.setdefault(
                ep, {"endpoint_id": ep, "runs": 0, "total_usd": 0.0, "_elapsed_sum": 0.0, "_elapsed_n": 0}
            )
            ep_bucket["runs"] += 1
            ep_bucket["total_usd"] += cost
            elapsed = r.get("elapsed_sec")
            if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
                ep_bucket["_elapsed_sum"] += float(elapsed)
                ep_bucket["_elapsed_n"] += 1

            day_bucket = daily_acc.setdefault(d, {"date": d, "runs": 0, "total_usd": 0.0})
            day_bucket["runs"] += 1
            day_bucket["total_usd"] += cost

        by_endpoint: List[Dict[str, Any]] = []
        for bucket in by_ep_acc.values():
            avg_elapsed = (
                round(bucket["_elapsed_sum"] / bucket["_elapsed_n"], 3)
                if bucket["_elapsed_n"] > 0
                else None
            )
            by_endpoint.append(
                {
                    "endpoint_id": bucket["endpoint_id"],
                    "runs": bucket["runs"],
                    "total_usd": round(bucket["total_usd"], 6),
                    "avg_elapsed_sec": avg_elapsed,
                }
            )
        by_endpoint.sort(key=lambda x: (-x["total_usd"], -x["runs"], x["endpoint_id"]))

        daily_series = [
            {"date": b["date"], "runs": b["runs"], "total_usd": round(b["total_usd"], 6)}
            for _, b in sorted(daily_acc.items(), key=lambda kv: kv[0])
        ]

        recent_runs = [
            {
                "timestamp": r.get("timestamp"),
                "date": _extract_date(r),
                "request_id": r.get("request_id"),
                "endpoint_id": r.get("endpoint_id"),
                "status": r.get("status"),
                "mode": r.get("mode"),
                "cost_usd": round(self._effective_cost(r), 6),
                "elapsed_sec": r.get("elapsed_sec"),
                "label": r.get("label"),
            }
            for r in reversed(filtered[-25:])
        ]

        return {
            "window_days": days_clamped,
            "start_date": start_str,
            "end_date": end_str,
            "run_count": len(filtered),
            "total_usd": round(total_usd, 6),
            "today_spent_usd": self.today_spent_usd(today=end_str),
            "by_endpoint": by_endpoint,
            "daily_series": daily_series,
            "recent_runs": recent_runs,
        }
