"""repo_q4 = drc /home/wxu/dopt_9b/repo_meas (commit 55159df's dopt) + two env switches for the Qwen4 measurement,
both defaulting to the unchanged behaviour:
  DOPT_TRUST_REMOTE_CODE=1  load_tokenizer passes trust_remote_code (Qwen4's reference tokenizer, tiktoken)
  DOPT_CLOSE_TEXT           the forced-close text (default '\\n</think>\\n\\n'; Qwen4: '</think>', its template's form)
usage: python make_repo_q4.py <src repo> <dst repo>"""
import os, shutil, sys
src, dst = sys.argv[1], sys.argv[2]
assert not os.path.exists(dst), dst + " exists"
shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))


def patch(path, old, new):
    t = open(path).read()
    assert t.count(old) == 1, (path, old)
    open(path, "w").write(t.replace(old, new))


llm = os.path.join(dst, "dopt", "llm.py")
patch(llm, "import itertools\n", "import itertools\nimport os\n")
patch(llm, "    return AutoTokenizer.from_pretrained(path)\n",
      "    # Qwen4 measurement (12-05): its reference tokenizer needs trust_remote_code (env switch, default off)\n"
      "    return AutoTokenizer.from_pretrained(path, trust_remote_code=os.environ.get(\"DOPT_TRUST_REMOTE_CODE\") == \"1\")\n")
ctx = os.path.join(dst, "dopt", "context.py")
patch(ctx, 'CLOSE_TEXT = "\\n</think>\\n\\n"\n',
      '# Qwen4 measurement (12-05): DOPT_CLOSE_TEXT overrides (Qwen4 template: "</think>" right after the reasoning)\n'
      'CLOSE_TEXT = __import__("os").environ.get("DOPT_CLOSE_TEXT", "\\n</think>\\n\\n")\n')
open(os.path.join(dst, "Q4_PATCH.txt"), "w").write(__doc__)
print("ok", dst)
