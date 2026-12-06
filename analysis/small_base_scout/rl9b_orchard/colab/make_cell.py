#!/usr/bin/env python3
"""Writes cell.txt: colab_side.py as ONE Colab cell line, exec(zlib(base64(...))) with a sha1 check, so typing it into
the notebook cannot break indentation and a damaged paste stops before anything runs.
  python3 make_cell.py colab_side.py cell.txt"""
import base64, hashlib, sys, zlib

src = open(sys.argv[1], "rb").read()
b64 = base64.b64encode(zlib.compress(src, 9)).decode()
sha = hashlib.sha1(src).hexdigest()
cell = ("B='%s';import zlib,base64,hashlib;S=zlib.decompress(base64.b64decode(B));"
        "assert hashlib.sha1(S).hexdigest()=='%s','cell text damaged';exec(S.decode())" % (b64, sha))
open(sys.argv[2], "w").write(cell)
print("colab_side.py sha1 %s, %d bytes -> cell %d chars" % (sha, len(src), len(cell)))
