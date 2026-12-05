"""Stub for the harness env only (Qwen4 measurement, 12-05). transformers' check_imports scans tokenization_qwen4.py
statically and finds the function-local `from xgrammar import TokenizerInfo` (structured outputs only, never used by the
harness). Any real use fails loudly."""


def __getattr__(name):
    raise ImportError("xgrammar stub (harness env): %s is not available" % name)
