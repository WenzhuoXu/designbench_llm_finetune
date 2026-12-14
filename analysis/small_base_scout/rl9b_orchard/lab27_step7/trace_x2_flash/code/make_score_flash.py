"""lab27_score_flash.py = lab27_score.py (md5 a660120a) with one change: each row's teacher_model is the model id and
provider the API answered with for that reply (reply.api of the unit log), and teacher_provider / teacher_request_model are
added beside it, instead of the fixed 27B string. Nothing else differs (the diff is printed).
  python make_score_flash.py lab27_score.py lab27_score_flash.py"""
import difflib
import hashlib
import sys

src_p, dst_p = sys.argv[1:3]
src = open(src_p, encoding="utf-8").read()
assert hashlib.md5(src.encode()).hexdigest().startswith("a660120a"), "lab27_score.py is not md5 a660120a"
old = '"phase": "improve", "remaining0": r["remaining0"], "teacher_model": "Qwen/Qwen3.8-27B@1d4bf0f2",'
new = ('"phase": "improve", "remaining0": r["remaining0"], "teacher_model": _teacher(decs[row["t"]])[0],\n'
       '                        "teacher_provider": _teacher(decs[row["t"]])[1],\n'
       '                        "teacher_request_model": _teacher(decs[row["t"]])[2],')
helper = ('def _teacher(dec):\n'
          '    """(model@provider, provider, requested model) of the API reply of one decision (flash_collect_t1c.py reply.api)."""\n'
          '    a = (dec.get("reply") or {}).get("api") or {}\n'
          '    if not a.get("model") or not a.get("provider"):\n'
          '        raise SystemExit("reply without api.model / api.provider: not a flash_collect_t1c.py unit")\n'
          '    return "%s@%s (OpenRouter)" % (a["model"], a["provider"]), a["provider"], a.get("requested_model")\n\n\n')
assert src.count(old) == 1 and src.count("def main():\n") == 1
dst = src.replace(old, new).replace("def main():\n", helper + "def main():\n")
dst = ("# lab27_score_flash.py = lab27_score.py (a660120a) + teacher_model / teacher_provider / teacher_request_model from the "
       "unit's API reply (12-14); nothing else changed.\n" + dst)
open(dst_p, "w", encoding="utf-8", newline="\n").write(dst)
print("".join(difflib.unified_diff(src.splitlines(True), dst.splitlines(True), src_p, dst_p, n=0)))
