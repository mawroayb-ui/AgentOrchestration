"""Task Scheduler — Priority-based task queuing and dispatch."""

import heapq
import threading
import time
from typing import Any, Dict, Iterable, List, Optional
from uuid import uuid4


class PriorityQueue:
    def __init__(self):
        self._queue = []
        self._counter = 0

    def push(self, item: Any, priority: int = 0) -> None:
        heapq.heappush(self._queue, (-priority, self._counter, item))
        self._counter += 1

    def pop(self) -> Optional[Any]:
        if self._queue:
            return heapq.heappop(self._queue)[2]
        return None

    def peek(self) -> Optional[Any]:
        if self._queue:
            return self._queue[0][2]
        return None

    def __len__(self) -> int:
        return len(self._queue)


class TaskScheduler:
    def __init__(self):
        self._lock = threading.RLock()
        self._queues: Dict[str, PriorityQueue] = {}
        self._scheduled: Dict[str, Dict[str, Any]] = {}
        self._in_flight: Dict[str, Dict] = {}
        self._ack_history: Dict[str, Dict[str, Any]] = {}
        self._ack_audit: List[Dict[str, Any]] = []
        self._max_retries = 3

    def enqueue(
        self,
        task: Dict,
        queue: str = "default",
        priority: int = 0,
    ) -> str:
        with self._lock:
            return self._enqueue_task(task, queue, priority, new_id=True)

    def schedule(
        self,
        task: Dict,
        delay: float,
        queue: str = "default",
        priority: int = 0,
    ) -> str:
        with self._lock:
            task_id = str(uuid4())
            task["id"] = task_id
            task["root_task_id"] = task.get("root_task_id", task_id)
            task["queue"] = queue
            task["priority"] = priority
            task["retries"] = task.get("retries", 0)
            task["ack_attempt"] = task.get("ack_attempt", 0)
            task["lifecycle"] = "scheduled"
            self._scheduled[task_id] = {
                "ready_at": time.time() + delay,
                "task": task,
                "queue": queue,
                "priority": priority,
            }
            return task_id

    async def dequeue(
        self,
        queue: str = "default",
        timeout: float = 1.0,
        worker_id: Optional[str] = None,
    ) -> Optional[Dict]:
        with self._lock:
            self._promote_ready_tasks()

            if queue in self._queues and len(self._queues[queue]) > 0:
                task = self._queues[queue].pop()
                if task:
                    task["assigned_worker"] = worker_id
                    task["claimed_by"] = worker_id
                    task["dequeued_at"] = time.time()
                    task["lifecycle"] = "in_flight"
                    self._in_flight[task["id"]] = task
                    return task
            return None

    def complete(self, task_id: str, worker_id: Optional[str] = None) -> bool:
        with self._lock:
            result = self._acknowledge_one_locked(
                task_id=task_id,
                action="complete",
                worker_id=worker_id,
                queue="default",
                index=None,
            )
            return result["accepted"]

    def fail(
        self,
        task_id: str,
        queue: str = "default",
        worker_id: Optional[str] = None,
    ) -> bool:
        with self._lock:
            result = self._acknowledge_one_locked(
                task_id=task_id,
                action="fail",
                worker_id=worker_id,
                queue=queue,
                index=None,
            )
            return result["accepted"]

    def acknowledge_batch(
        self,
        worker_id: str,
        acknowledgements: Iterable[Dict[str, Any]],
        queue: str = "default",
    ) -> Dict[str, Any]:
        return self._acknowledge_batch_locked(
            worker_id=worker_id,
            acknowledgements=acknowledgements,
            queue=queue,
        )

    def batch_acknowledge(
        self,
        acknowledgements: Iterable[Dict[str, Any]],
        worker_id: Optional[str] = None,
        queue: str = "default",
    ) -> Dict[str, Any]:
        rows = list(acknowledgements)
        batch_worker = worker_id or self._worker_id_from_rows(rows)
        if batch_worker is None:
            rejected = [
                self._ack_record(
                    task_id=(
                        self._task_id_from_ack(ack)
                        if isinstance(ack, dict)
                        else None
                    ),
                    worker_id=None,
                    action=(
                        ack.get("action")
                        if isinstance(ack, dict)
                        else None
                    ),
                    accepted=False,
                    reason="missing_worker_id",
                    index=index,
                )
                for index, ack in enumerate(rows)
            ]
            with self._lock:
                self._ack_audit.extend(rejected)
            return {
                "ok": False,
                "accepted": [],
                "rejected": rejected,
                "results": rejected,
            }

        return self._acknowledge_batch_locked(
            worker_id=batch_worker,
            acknowledgements=rows,
            queue=queue,
        )

    def ack_audit(self) -> List[Dict[str, Any]]:
        return self.ack_audit_log()

    def ack_audit_log(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(record) for record in self._ack_audit]

    def in_flight_snapshot(self) -> Dict[str, Dict]:
        with self._lock:
            return {
                task_id: dict(task)
                for task_id, task in self._in_flight.items()
            }

    def ack_history_snapshot(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return {
                task_id: dict(record)
                for task_id, record in self._ack_history.items()
            }

    def _enqueue_task(
        self,
        task: Dict,
        queue: str,
        priority: int,
        new_id: bool,
    ) -> str:
        previous_id = task.get("id")
        task_id = str(uuid4()) if new_id or not previous_id else previous_id
        root_task_id = task.get("root_task_id") or previous_id or task_id

        task["id"] = task_id
        task["root_task_id"] = root_task_id
        task["enqueued_at"] = time.time()
        task["queue"] = queue
        task["priority"] = priority
        task["retries"] = task.get("retries", 0)
        task["ack_attempt"] = task.get("ack_attempt", 0)
        task["lifecycle"] = "queued"
        task.pop("assigned_worker", None)
        task.pop("claimed_by", None)
        task.pop("dequeued_at", None)

        if queue not in self._queues:
            self._queues[queue] = PriorityQueue()
        self._queues[queue].push(task, priority)
        return task_id

    def _promote_ready_tasks(self) -> None:
        now = time.time()
        ready_ids = [
            tid
            for tid, entry in self._scheduled.items()
            if entry["ready_at"] <= now
        ]
        for task_id in ready_ids:
            entry = self._scheduled.pop(task_id)
            self._enqueue_task(
                entry["task"],
                entry["queue"],
                entry["priority"],
                new_id=False,
            )

    def _worker_id_from_rows(
        self,
        rows: Iterable[Dict[str, Any]],
    ) -> Optional[str]:
        workers = {
            row.get("worker_id")
            for row in rows
            if isinstance(row, dict) and row.get("worker_id")
        }
        if len(workers) == 1:
            return next(iter(workers))
        return None

    def _acknowledge_batch_locked(
        self,
        worker_id: str,
        acknowledgements: Iterable[Dict[str, Any]],
        queue: str,
    ) -> Dict[str, Any]:
        rows = list(acknowledgements)
        with self._lock:
            prepared: List[Dict[str, Any]] = []
            rejected: List[Dict[str, Any]] = []
            seen: Dict[str, str] = {}

            for index, ack in enumerate(rows):
                item = self._prepare_ack_locked(ack, worker_id, index)
                task_id = item["task_id"]
                action = item["action"]

                if item["mode"] == "reject":
                    rejected.append(item["record"])
                    continue

                if task_id in seen:
                    if seen[task_id] != action:
                        rejected.append(
                            self._ack_record(
                                task_id=task_id,
                                worker_id=worker_id,
                                action=action,
                                accepted=False,
                                reason="conflicting_batch_action",
                                index=index,
                            )
                        )
                    else:
                        item["mode"] = "duplicate_in_batch"
                        prepared.append(item)
                    continue

                seen[task_id] = action
                prepared.append(item)

            if rejected:
                self._ack_audit.extend(rejected)
                return {
                    "ok": False,
                    "accepted": [],
                    "rejected": rejected,
                    "results": rejected,
                }

            accepted = [
                self._apply_prepared_ack_locked(item, queue)
                for item in prepared
            ]
            self._ack_audit.extend(accepted)
            return {
                "ok": True,
                "accepted": accepted,
                "rejected": [],
                "results": accepted,
            }

    def _prepare_ack_locked(
        self,
        ack: Dict[str, Any],
        worker_id: Optional[str],
        index: Optional[int],
    ) -> Dict[str, Any]:
        if not isinstance(ack, dict):
            return self._prepared_reject(
                None,
                worker_id,
                None,
                "malformed_ack",
                index,
            )

        task_id = self._task_id_from_ack(ack)
        action = ack.get("action")
        ack_worker = ack.get("worker_id", worker_id)
        if (
            worker_id is not None
            and ack.get("worker_id") not in (None, worker_id)
        ):
            return self._prepared_reject(
                task_id,
                worker_id,
                action,
                "mixed_worker_batch",
                index,
            )
        if not task_id:
            return self._prepared_reject(
                task_id,
                worker_id,
                action,
                "missing_task_id",
                index,
            )
        if action not in {"complete", "fail"}:
            return self._prepared_reject(
                task_id,
                worker_id,
                action,
                "invalid_action",
                index,
            )

        history = self._ack_history.get(task_id)
        if history is not None:
            if (
                history["worker_id"] == ack_worker
                and history["action"] == action
            ):
                return {
                    "mode": "duplicate_history",
                    "task_id": task_id,
                    "worker_id": ack_worker,
                    "action": action,
                    "index": index,
                    "task": None,
                }
            return self._prepared_reject(
                task_id,
                ack_worker,
                action,
                "conflicting_acknowledgement",
                index,
            )

        task = self._in_flight.get(task_id)
        if task is None:
            return self._prepared_reject(
                task_id,
                ack_worker,
                action,
                "not_in_flight",
                index,
            )
        if task.get("lifecycle") != "in_flight":
            return self._prepared_reject(
                task_id,
                ack_worker,
                action,
                "invalid_state",
                index,
            )
        if task.get("assigned_worker") is not None and not ack_worker:
            return self._prepared_reject(
                task_id,
                ack_worker,
                action,
                "missing_worker_id",
                index,
            )
        if ack_worker != task.get("assigned_worker"):
            return self._prepared_reject(
                task_id,
                ack_worker,
                action,
                "wrong_worker",
                index,
            )

        return {
            "mode": "apply",
            "task_id": task_id,
            "worker_id": ack_worker,
            "action": action,
            "index": index,
            "task": task,
        }

    def _prepared_reject(
        self,
        task_id: Optional[str],
        worker_id: Optional[str],
        action: Optional[str],
        reason: str,
        index: Optional[int],
    ) -> Dict[str, Any]:
        return {
            "mode": "reject",
            "task_id": task_id,
            "worker_id": worker_id,
            "action": action,
            "index": index,
            "task": None,
            "record": self._ack_record(
                task_id=task_id,
                worker_id=worker_id,
                action=action,
                accepted=False,
                reason=reason,
                index=index,
            ),
        }

    def _apply_prepared_ack_locked(
        self,
        item: Dict[str, Any],
        queue: str,
    ) -> Dict[str, Any]:
        if item["mode"] == "duplicate_history":
            return self._ack_record(
                task_id=item["task_id"],
                worker_id=item["worker_id"],
                action=item["action"],
                accepted=True,
                reason="already_acknowledged",
                index=item["index"],
            )
        if item["mode"] == "duplicate_in_batch":
            return self._ack_record(
                task_id=item["task_id"],
                worker_id=item["worker_id"],
                action=item["action"],
                accepted=True,
                reason="duplicate_in_batch",
                index=item["index"],
            )

        return self._apply_ack_locked(
            task=item["task"],
            task_id=item["task_id"],
            action=item["action"],
            worker_id=item["worker_id"],
            queue=queue,
            index=item["index"],
        )

    def _acknowledge_one_locked(
        self,
        task_id: str,
        action: str,
        worker_id: Optional[str],
        queue: str,
        index: Optional[int],
    ) -> Dict[str, Any]:
        ack = {"task_id": task_id, "action": action}
        if worker_id is not None:
            ack["worker_id"] = worker_id
        prepared = self._prepare_ack_locked(ack, worker_id, index)

        if prepared["mode"] == "reject":
            record = prepared["record"]
            self._ack_audit.append(record)
            return record
        record = self._apply_prepared_ack_locked(prepared, queue)
        self._ack_audit.append(record)
        return record

    def _apply_ack_locked(
        self,
        task: Dict[str, Any],
        task_id: str,
        action: str,
        worker_id: Optional[str],
        queue: str,
        index: Optional[int],
    ) -> Dict[str, Any]:
        task = self._in_flight.pop(task_id)
        retry_task_id = None

        if action == "complete":
            task["lifecycle"] = "completed"
        else:
            task["lifecycle"] = "failed"
            task["retries"] = task.get("retries", 0) + 1
            if task["retries"] < self._max_retries:
                retry_task = dict(task)
                retry_task["previous_task_id"] = task_id
                retry_task["ack_attempt"] = task.get("ack_attempt", 0) + 1
                retry_task.pop("assigned_worker", None)
                retry_task.pop("claimed_by", None)
                retry_task.pop("dequeued_at", None)
                retry_task_id = self._enqueue_task(
                    retry_task,
                    queue,
                    priority=task.get("priority", 0),
                    new_id=True,
                )

        self._ack_history[task_id] = {
            "task_id": task_id,
            "worker_id": worker_id,
            "action": action,
            "acknowledged_at": time.time(),
            "retry_task_id": retry_task_id,
        }

        reason = "requeued" if retry_task_id else "acknowledged"
        return self._ack_record(
            task_id=task_id,
            worker_id=worker_id,
            action=action,
            accepted=True,
            reason=reason,
            index=index,
            retry_task_id=retry_task_id,
        )

    def _task_id_from_ack(self, ack: Dict[str, Any]) -> Optional[str]:
        return ack.get("task_id") or ack.get("id")

    def _ack_record(
        self,
        task_id: Optional[str],
        worker_id: Optional[str],
        action: Optional[str],
        accepted: bool,
        reason: str,
        index: Optional[int] = None,
        retry_task_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        record: Dict[str, Any] = {
            "task_id": task_id,
            "worker_id": worker_id,
            "action": action,
            "accepted": accepted,
            "reason": reason,
            "timestamp": time.time(),
        }
        if index is not None:
            record["index"] = index
        if retry_task_id is not None:
            record["retry_task_id"] = retry_task_id
        return record

# 2019-04-25T08:37:12 update

# 2019-06-04T16:40:00 update

# 2019-07-11T12:01:28 update

# 2019-08-02T12:20:21 update

# 2019-08-23T10:38:50 update

# 2019-10-31T13:55:52 update

# 2019-11-04T20:12:32 update

# 2019-12-13T12:22:36 update

# 2020-02-01T10:32:37 update

# 2020-02-26T09:44:38 update

# 2020-03-09T19:00:55 update

# 2020-05-01T18:40:34 update

# 2020-05-12T15:10:31 update

# 2020-06-30T13:24:19 update

# 2020-09-22T16:00:45 update

# 2020-10-20T10:52:48 update

# 2020-10-21T12:18:08 update

# 2020-11-06T12:35:01 update

# 2020-12-09T08:09:33 update

# 2021-01-07T08:20:36 update

# 2021-10-02T15:23:16 update

# 2021-10-06T16:14:57 update

# 2021-10-06T09:27:41 update

# 2021-11-19T08:37:40 update

# 2022-03-01T16:39:54 update

# 2022-05-26T13:43:07 update

# 2022-06-02T10:50:58 update

# 2022-06-14T10:46:48 update

# 2022-07-31T16:44:34 update

# 2022-08-30T18:20:12 update

# 2022-11-04T14:47:03 update

# 2022-12-06T10:36:49 update

# 2022-12-22T13:21:12 update

# 2022-12-26T12:24:50 update

# 2023-03-09T08:09:55 update

# 2023-05-01T10:07:37 update

# 2023-06-08T14:32:15 update

# 2023-07-14T17:24:18 update

# 2023-12-14T08:38:31 update

# 2024-02-20T13:43:58 update

# 2024-03-24T08:52:42 update

# 2024-03-28T15:27:17 update

# 2024-03-29T18:10:33 update

# 2024-04-15T20:18:31 update

# 2024-05-27T13:11:52 update

# 2024-05-27T16:42:56 update

# 2024-06-20T13:03:45 update

# 2024-06-28T12:32:58 update

# 2024-07-10T14:10:16 update

# 2024-07-26T14:18:59 update

# 2024-08-12T08:21:05 update

# 2024-08-21T16:58:40 update

# 2024-09-27T19:54:30 update

# 2024-10-21T13:47:42 update

# 2024-11-11T09:19:27 update

# 2024-12-24T08:23:41 update

# 2025-02-14T10:35:15 update

# 2025-03-31T18:09:40 update

# 2025-06-21T17:32:49 update

# 2025-07-21T16:52:28 update

# 2025-08-20T19:45:16 update

# 2025-11-04T18:54:24 update

# 2025-12-09T20:17:36 update

# 2026-01-12T15:42:32 update

# 2026-01-23T14:41:20 update

# 2026-03-18T14:43:07 update

# 2026-04-13T11:43:19 update
