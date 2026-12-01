import tempfile
from threading import Event
import unittest

from refresh import Refresh
from versions import VersionStore


class RefreshTests(unittest.TestCase):
    def test_running_older_version_cannot_replace_latest(self):
        with tempfile.TemporaryDirectory() as directory:
            store = VersionStore(directory,'fixture-BF16',32,chunk=2,allocation_unit=1)
            entered, release = Event(), Event()
            store.register('doc','1',[1,2,3,4])
            store.commit(store.begin('doc','1'), [b'a',b'b'])

            def build(doc, version):
                plan = store.begin(doc,version)
                if version=='2':
                    entered.set()
                    if not release.wait(10):
                        raise TimeoutError('Test did not release older build')
                store.commit(plan,[b'c'])
                return dict(status='ok', latest_at_commit=store.latest(doc))

            gate = Refresh(store,build)
            try:
                gate.enqueue('doc','2',[1,2,5,6])
                gate.start()
                self.assertTrue(entered.wait(10))
                self.assertTrue(gate.enqueue('doc','3',[1,2,5,7]))
                self.assertFalse(gate.enqueue('doc','3',[1,2,5,7]))
                release.set()
                self.assertTrue(gate.wait_idle(10))
                self.assertEqual([r['latest_at_commit'] for r in gate.events], ['3','3'])
                self.assertEqual(store.state('doc','2'),'READY')
                self.assertEqual(store.state('doc','3'),'READY')
                self.assertFalse(store.reservations)
                self.assertFalse(store.pins)
            finally:
                release.set()
                gate.close()
                store.close()
