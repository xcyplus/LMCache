# SPDX-License-Identifier: Apache-2.0
"""Check that Step 6 harness substitutions match the locked source once."""


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Benchmark source changed around {before!r}")
    return source.replace(before, after)
