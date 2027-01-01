"""chkimp.py: every compiler module must load from this folder"""
import os, sys, rows, legal, hefnew, ioblk, io16, canon, lib2, gp16, l3, simp, part, owncc
H = os.path.dirname(os.path.abspath(__file__)); bad = [(n, m.__file__) for n, m in list(sys.modules.items()) if "/turbo/owncc" in (getattr(m, "__file__", None) or "") and not m.__file__.startswith(H + "/")]
print("modules from another folder:", bad, "own:", sum((getattr(m, "__file__", None) or "").startswith(H + "/") for m in list(sys.modules.values())))
