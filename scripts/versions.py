"""Single-process version index and immutable SSD extent store."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import struct
from threading import RLock
from time import time_ns
from uuid import uuid4


@dataclass(frozen=True)
class Update:
    key: tuple[str, str]
    tokens: tuple[int, ...]
    parent: tuple[str, str] | None
    prefix_tokens: int
    extents: tuple[str, ...]


class VersionStore:
    def __init__(self, directory, identity, capacity, *, chunk=256, allocation_unit=None):
        self.directory = Path(directory).resolve()
        self.files = self.directory / 'extents'
        self.files.mkdir(parents=True, exist_ok=True)
        self.block_size = allocation_unit or (os.statvfs(self.files).f_frsize if hasattr(os, 'statvfs') else 1)
        self.identity, self.capacity, self.chunk = identity, capacity, chunk
        self.lock = RLock()
        self.pins = Counter()
        self.active = {}
        self.reservations = {}
        self.db = sqlite3.connect(self.directory/'metadata.db', check_same_thread=False)
        self.db.executescript('''
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS meta (identity TEXT, chunk INTEGER);
            CREATE TABLE IF NOT EXISTS documents (doc TEXT PRIMARY KEY, latest TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS versions (
                doc TEXT, version TEXT, tokens TEXT, state TEXT, last_access INTEGER,
                parent_version TEXT, PRIMARY KEY(doc, version));
            CREATE TABLE IF NOT EXISTS extents (
                id TEXT PRIMARY KEY, bytes INTEGER, prefix_hash TEXT, payload_hash TEXT);
            CREATE TABLE IF NOT EXISTS path (
                doc TEXT, version TEXT, ordinal INTEGER, extent TEXT, PRIMARY KEY(doc, version, ordinal));
        ''')
        meta = self.db.execute('SELECT identity,chunk FROM meta').fetchone()
        with self.db:
            if meta is None:
                self.db.execute('INSERT INTO meta VALUES (?,?)', (identity,chunk))
            elif meta != (identity,chunk):
                self.db.close()
                raise ValueError('Store identity or chunk size changed')
        self.recover()

    def close(self):
        with self.lock:
            self.db.close()

    def state(self, doc, version):
        with self.lock:
            row = self.db.execute('SELECT state FROM versions WHERE doc=? AND version=?',(doc,version)).fetchone()
            return row[0] if row else None

    def latest(self, doc):
        with self.lock:
            row = self.db.execute('SELECT latest FROM documents WHERE doc=?',(doc,)).fetchone()
            return row[0] if row else None

    def register(self, doc, version, tokens):
        if not doc or not version or not tokens or any(type(t) is not int or not 0 <= t < 2**32 for t in tokens):
            raise ValueError('A version requires an identity and a nonempty sequence of token IDs')
        encoded = json.dumps(list(tokens),separators=(',',':'))
        with self.lock, self.db:
            existing = self.db.execute('SELECT tokens FROM versions WHERE doc=? AND version=?',(doc,version)).fetchone()
            if existing:
                if existing[0] != encoded:
                    raise ValueError('Version ID already identifies different tokens')
                return False
            self.db.execute('INSERT INTO versions VALUES (?,?,?,?,?,?)',(doc,version,encoded,'PENDING',time_ns(),None))
            self.db.execute('INSERT INTO documents VALUES (?,?) ON CONFLICT(doc) DO UPDATE SET latest=excluded.latest',(doc,version))
            return True

    def _path(self, key):
        return tuple(r[0] for r in self.db.execute(
            'SELECT extent FROM path WHERE doc=? AND version=? ORDER BY ordinal',key))

    def _file(self, key):
        return self.files / f'extent_{key}.kv'

    def _valid(self, extents):
        for extent in extents:
            row = self.db.execute('SELECT bytes FROM extents WHERE id=?',(extent,)).fetchone()
            try:
                if row is None or self._file(extent).stat().st_size != row[0]:
                    return False
            except FileNotFoundError:
                return False
        return bool(extents)

    def begin(self, doc, version, *, allow_prefix=True):
        key = (doc,version)
        with self.lock, self.db:
            row = self.db.execute('SELECT rowid,tokens,state FROM versions WHERE doc=? AND version=?',key).fetchone()
            if row is None:
                raise KeyError(key)
            if row[2] in ('READY','BUILDING'):
                return None
            tokens = tuple(json.loads(row[1]))
            parent, count, extents = None,0,()
            ancestors = self.db.execute(
                    "SELECT version,tokens FROM versions WHERE doc=? AND rowid<? AND state='READY' ORDER BY rowid DESC",
                    (doc,row[0])).fetchall() if allow_prefix else ()
            for ancestor, encoded in ancestors:
                previous = tuple(json.loads(encoded))
                chain = self._path((doc,ancestor))
                if not self._valid(chain):
                    continue
                if previous == tokens:
                    count = len(tokens)
                else:
                    common = next((i for i,(a,b) in enumerate(zip(previous,tokens)) if a!=b),min(len(previous),len(tokens)))
                    count = common//self.chunk*self.chunk
                if count:
                    parent = (doc,ancestor)
                    extents = chain[:(count+self.chunk-1)//self.chunk]
                    self.pins[parent] += 1
                    break
            plan = Update(key,tokens,parent,count,extents)
            self.db.execute("UPDATE versions SET state='BUILDING',parent_version=? WHERE doc=? AND version=?",
                            ((parent[1] if parent else None),*key))
            self.active[key] = plan
            return plan

    def prefix_files(self, plan):
        with self.lock:
            if self.active.get(plan.key) is not plan or (plan.extents and not self._valid(plan.extents)):
                raise KeyError(plan.key)
            return tuple(self._file(key) for key in plan.extents)

    def logical_bytes(self):
        with self.lock:
            return self.db.execute(
                'SELECT coalesce(sum(e.bytes),0) FROM path JOIN extents e ON e.id=path.extent'
            ).fetchone()[0]

    def digests(self, paths):
        """Read the digests for paths held by an active lease or build."""
        with self.lock:
            return tuple(self.db.execute(
                'SELECT payload_hash FROM extents WHERE id=?',(path.stem.removeprefix('extent_'),)
            ).fetchone()[0] for path in paths)

    def acquire(self, doc, version, *, tokens=None):
        return self._acquire((doc,version), tuple(tokens) if tokens is not None else None)

    @contextmanager
    def _acquire(self, key, tokens):
        with self.lock, self.db:
            row = self.db.execute('SELECT tokens,state FROM versions WHERE doc=? AND version=?',key).fetchone()
            chain = self._path(key)
            if not row or row[1]!='READY' or (tokens is not None and tokens != tuple(json.loads(row[0]))) or not self._valid(chain):
                raise KeyError(key)
            self.pins[key] += 1
            self.db.execute('UPDATE versions SET last_access=? WHERE doc=? AND version=?',(time_ns(),*key))
        try:
            yield tuple(self._file(extent) for extent in chain)
        finally:
            with self.lock:
                self._unpin(key)

    def _unpin(self, key):
        self.pins[key] -= 1
        if not self.pins[key]:
            del self.pins[key]

    def file_bytes(self):
        return sum(p.stat().st_size for p in self.files.iterdir() if p.is_file())

    def physical_bytes(self):
        used = 0
        for path in self.files.iterdir():
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            used += max(stat.st_size,getattr(stat,'st_blocks',0)*512) if self.block_size > 1 else stat.st_size
        return used

    def _detach(self, key, state):
        chain = self._path(key)
        unreferenced = []
        with self.db:
            self.db.execute('DELETE FROM path WHERE doc=? AND version=?',key)
            self.db.execute('UPDATE versions SET state=? WHERE doc=? AND version=?',(state,*key))
            for extent in chain:
                if not self.db.execute('SELECT 1 FROM path WHERE extent=? LIMIT 1',(extent,)).fetchone():
                    self.db.execute('DELETE FROM extents WHERE id=?',(extent,))
                    unreferenced.append(extent)
        for extent in unreferenced:
            self._file(extent).unlink(missing_ok=True)

    def evict(self, doc, version):
        with self.lock:
            key = (doc,version)
            if self.pins.get(key) or self.state(*key)!='READY':
                return False
            self._detach(key,'EVICTED')
            return True

    def _reserve(self, plan, needed):
        prefix_bytes = 0
        for extent in plan.extents:
            info = self._file(extent).stat()
            prefix_bytes += max(info.st_size, getattr(info,'st_blocks',0)*512) if self.block_size > 1 else info.st_size
        if prefix_bytes + needed > self.capacity:
            raise OSError('Version footprint exceeds SSD quota')
        candidates = iter(self.db.execute('''
            SELECT v.doc,v.version FROM versions v JOIN documents d ON d.doc=v.doc
            WHERE v.state='READY' ORDER BY (v.version=d.latest),v.last_access,v.rowid
        ''').fetchall())
        while self.physical_bytes()+sum(self.reservations.values())+needed > self.capacity:
            candidate = next(candidates,None)
            if candidate is None:
                raise OSError('No safe eviction can satisfy SSD quota')
            self.evict(*candidate)
        self.reservations[plan.key] = needed

    def fail(self, plan):
        with self.lock, self.db:
            if self.active.get(plan.key) is plan:
                self.db.execute("UPDATE versions SET state='FAILED' WHERE doc=? AND version=?",plan.key)
                self._finish(plan)

    def _finish(self, plan):
        self.active.pop(plan.key)
        self.reservations.pop(plan.key,None)
        if plan.parent:
            self._unpin(plan.parent)

    def commit(self, plan, payloads):
        base = self.block_size
        new_files = []
        try:
            with self.lock:
                if self.active.get(plan.key) is not plan:
                    raise ValueError('Expired update plan')
                count = len(plan.tokens)-plan.prefix_tokens
                if len(payloads)!=(count+self.chunk-1)//self.chunk or any(not isinstance(b,bytes) or not b for b in payloads):
                    raise ValueError('Suffix payload does not match the update plan')
                self._reserve(plan,sum((len(b)+base-1)//base*base for b in payloads))
                if plan.extents:
                    rolling = bytes.fromhex(self.db.execute('SELECT prefix_hash FROM extents WHERE id=?',(plan.extents[-1],)).fetchone()[0])
                else:
                    rolling = sha256(self.identity.encode()).digest()
            for index,payload in enumerate(payloads):
                offset = plan.prefix_tokens+index*self.chunk
                tokens = plan.tokens[offset:offset+self.chunk]
                rolling = sha256(rolling+struct.pack(f'>{len(tokens)}I',*tokens)).digest()
                extent = uuid4().hex
                f = self._file(extent)
                tmp = f.with_suffix('.tmp')
                new_files.append((extent,f,tmp,len(payload),rolling.hex(),sha256(payload).hexdigest()))
                with tmp.open('xb') as file:
                    file.write(payload)
                    file.flush()
                    os.fsync(file.fileno())
                os.replace(tmp,f)
            if new_files and os.name != 'nt':
                fd = os.open(self.files,os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            with self.lock:
                with self.db:
                    assert self.active.get(plan.key) is plan
                    self.db.executemany('INSERT INTO extents VALUES (?,?,?,?)',
                                        [(e,size,identity,digest) for e,_,_,size,identity,digest in new_files])
                    chain = (*plan.extents,*(item[0] for item in new_files))
                    self.db.executemany('INSERT INTO path VALUES (?,?,?,?)',[(*plan.key,i,e) for i,e in enumerate(chain)])
                    self.db.execute("UPDATE versions SET state='READY',last_access=? WHERE doc=? AND version=?",(time_ns(),*plan.key))
                self._finish(plan)
        except BaseException:
            for _,f,tmp,_,_,_ in new_files:
                f.unlink(missing_ok=True)
                tmp.unlink(missing_ok=True)
            self.fail(plan)
            raise

    def recover(self):
        with self.lock:
            for doc,version in self.db.execute("SELECT doc,version FROM versions WHERE state='READY'").fetchall():
                key = (doc,version)
                if not self._valid(self._path(key)):
                    self._detach(key,'FAILED')
            with self.db:
                self.db.execute("UPDATE versions SET state='PENDING' WHERE state='BUILDING'")
            known = {self._file(e) for (e,) in self.db.execute('SELECT id FROM extents')}
            for file in self.files.glob('extent_*'):
                if file.is_file() and file.suffix in ('.kv','.tmp') and file not in known:
                    file.unlink()
