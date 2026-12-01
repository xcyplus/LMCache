"""An opt-in admission gate for one foreground executor and one refresh worker."""

from collections import defaultdict, deque
from contextlib import contextmanager
from threading import Condition, Thread
from time import monotonic, perf_counter


class Refresh:
    def __init__(self, store, build, *, hot_window=60):
        self.store, self.build, self.hot_window = store, build, hot_window
        self.condition = Condition()
        self.requests = defaultdict(deque)
        self.pending = {}
        self.events = []
        self.waiting = self.running = 0
        self.background = False
        self.stopping = False
        self.worker = Thread(target=self._serve, name='doccache-refresh')

    def start(self):
        self.worker.start()

    def enqueue(self, doc, version, tokens):
        with self.condition:
            if not self.store.register(doc, version, tokens):
                return False
            if doc in self.pending:
                self.events.append(dict(doc_id=doc, version_id=self.pending[doc][0], status='superseded'))
            self.pending[doc] = (version, monotonic())
            self.condition.notify_all()
            return True

    def observe(self, doc):
        now = monotonic()
        with self.condition:
            self._hotness(doc, now)
            self.requests[doc].append(now)

    def _hotness(self, doc, now):
        history = self.requests[doc]
        while history and history[0] <= now - self.hot_window:
            history.popleft()
        return len(history)

    @contextmanager
    def foreground(self):
        start = perf_counter()
        with self.condition:
            self.waiting += 1
            self.condition.notify_all()
            try:
                self.condition.wait_for(lambda: not self.background and not self.running)
                self.running += 1
            finally:
                self.waiting -= 1
        try:
            yield (perf_counter()-start)*1000
        finally:
            with self.condition:
                self.running -= 1
                self.condition.notify_all()

    def wait_idle(self, timeout):
        with self.condition:
            return self.condition.wait_for(lambda: not self.pending and not self.background, timeout)

    def close(self):
        with self.condition:
            self.stopping = True
            self.condition.notify_all()
        if self.worker.ident is not None:
            self.worker.join()

    def _serve(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.stopping or
                                        (self.pending and not self.running and not self.waiting))
                if self.stopping:
                    return
                now = monotonic()
                doc = min(self.pending, key=lambda d: (-self._hotness(d, now), self.pending[d][1]))
                version, queued = self.pending.pop(doc)
                self.background = True
            row = dict(doc_id=doc, version_id=version, queue_ms=(now-queued)*1000)
            try:
                row.update(self.build(doc, version))
            except Exception as exc:
                row.update(status='failed', error=str(exc))
            finally:
                with self.condition:
                    self.events.append(row)
                    self.background = False
                    self.condition.notify_all()
