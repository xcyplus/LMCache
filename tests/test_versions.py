import tempfile
import unittest
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from versions import VersionStore


class VersionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = VersionStore(self.root, 'fixture-BF16', 20, chunk=2, allocation_unit=1)

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def build(self, doc, version, tokens, payloads):
        self.store.register(doc, version, tokens)
        plan = self.store.begin(doc, version)
        self.store.commit(plan, payloads)
        return plan

    def test_branch_and_pins(self):
        self.build('a','1',[1,2,3,4,5,6],[b'aa',b'bb',b'cc'])
        self.assertEqual(self.build('a','2',[1,2,9,4,5,6],[b'dd',b'ee']).prefix_tokens,2)
        self.assertEqual(self.build('a','3',[1,2,9,4,5,8],[b'ff']).prefix_tokens,4)
        self.assertEqual(self.store.physical_bytes(),12)
        with self.store.acquire('a','1') as files:
            self.assertFalse(self.store.evict('a','1'))
            self.assertEqual([x.read_bytes() for x in files],[b'aa',b'bb',b'cc'])
        self.assertTrue(self.store.evict('a','1'))
        self.assertEqual(self.store.physical_bytes(),8)
        with self.store.acquire('a','3') as files:
            self.assertEqual([x.read_bytes() for x in files],[b'aa',b'dd',b'ff'])

    def test_partial_same_and_truncate(self):
        self.build('a','1',[1,2,3],[b'aa',b'c'])
        self.assertEqual(self.build('a','2',[1,2,3],[]).prefix_tokens,3)
        self.assertEqual(self.build('a','3',[1,2],[]).prefix_tokens,2)
        self.assertEqual(self.store.physical_bytes(),3)
        self.store.register('a','3',[1,2])
        with self.assertRaises(ValueError): self.store.register('a','3',[5,6])

    def test_pending_and_recovery(self):
        self.build('a','1',[1,2],[b'aa'])
        self.store.register('a','2',[1,3])
        self.assertEqual(self.store.state('a','2'), 'PENDING')
        with self.assertRaises(KeyError):
            with self.store.acquire('a','2'): pass
        self.store.begin('a','2')
        self.store.close()
        self.store = VersionStore(self.root,'fixture-BF16',20,chunk=2,allocation_unit=1)
        self.assertEqual(self.store.state('a','2'),'PENDING')
        with self.store.acquire('a','1') as files: files[0].unlink()
        self.store.close()
        self.store = VersionStore(self.root,'fixture-BF16',20,chunk=2,allocation_unit=1)
        self.assertEqual(self.store.state('a','1'),'FAILED')

    def test_process_exit_after_rename(self):
        self.build('a','1',[1,2],[b'aa'])
        self.store.close()
        script = """
import os
import sys
from unittest.mock import patch
from versions import VersionStore
store = VersionStore(sys.argv[1], 'fixture-BF16', 20, chunk=2, allocation_unit=1)
store.register('a','2',[1,2,3,4])
plan = store.begin('a','2')
rename = os.replace
def crash(src, dst):
    rename(src,dst)
    os._exit(87)
with patch('versions.os.replace', crash):
    store.commit(plan,[b'cc'])
"""
        child = subprocess.run([sys.executable,'-B','-c',script,str(self.root)], timeout=10)
        self.store = VersionStore(self.root,'fixture-BF16',20,chunk=2,allocation_unit=1)
        self.assertEqual(child.returncode,87)
        self.assertEqual(self.store.state('a','2'),'PENDING')
        with self.store.acquire('a','1') as paths:
            self.assertEqual([p.read_bytes() for p in paths],[b'aa'])
        self.assertEqual(self.store.physical_bytes(),2)

    def test_failed_write_releases(self):
        self.build('a','1',[1,2],[b'aa'])
        self.store.register('a','2',[1,2,3,4])
        plan = self.store.begin('a','2')
        self.assertIsNone(self.store.begin('a','2'))
        with patch('versions.os.replace', side_effect=OSError('test write failed')):
            with self.assertRaises(OSError): self.store.commit(plan,[b'bb'])
        self.assertEqual(self.store.state('a','2'),'FAILED')
        self.assertEqual(self.store.physical_bytes(),2)
        self.assertTrue(self.store.evict('a','1'))

    def test_lru_respects_quota(self):
        self.store.capacity = 4
        self.build('a','1',[1,2],[b'aa'])
        self.build('b','1',[2,3],[b'bb'])
        with self.store.acquire('a','1'):
            self.build('c','1',[9,8],[b'cc'])
        self.assertEqual(self.store.state('a','1'),'READY')
        self.assertEqual(self.store.state('b','1'),'EVICTED')
        self.assertEqual(self.store.physical_bytes(),4)
        self.store.register('a','2',[1,2,3,4])
        plan = self.store.begin('a','2')
        with self.assertRaises(OSError): self.store.commit(plan,[b'longer'])
        self.assertEqual(self.store.state('a','2'),'FAILED')
        self.assertLessEqual(self.store.physical_bytes(),4)
