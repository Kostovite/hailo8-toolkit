"""nunit.py: program of a conv 3x3 (order col) with ONE subcluster per round -> the same with n subclusters (RULES 103.204). Stock wrote width pieces with a second input only with one unit; the step from 1 to n units is the same two phrases in every stock pair:
 store: k waits, write -> n times (k - 1 waits, write), next lane.    second input: read 8 lanes, add -> n times (the same with the unit bit 0x10000000), end of units, idle step"""
R = lambda j, *w: ("r", j, tuple(w)); U = 0x10000000; DOT = R(0, 0, 0, 0)
F8 = R(0, 0x200, 0x10800000, 0x429); N8 = R(0, 0x2c0, 0x10800000, 0x429); RD, ADD, END = R(0, 0, 0x80000800, 0xa80a), R(0, 0, 0, 0xa00a), R(0, 0x88000, 0, 0xa02b)
unit = lambda x: ("r", x[1], (x[2][0], x[2][1] | U, x[2][2]))
def isread(x): return x[0] == "l" and len(x[2]) == 3 and x[2][1][0] == "l" and x[2][1][2] == (RD,) and x[2][2] == ADD
def go(t, n):
    o = []; i = 0; t = list(t)
    while i < len(t):
        x = t[i]; y = t[i + 1] if i + 1 < len(t) else None
        if isread(x):
            z = ("l", x[1], (x[2][0], ("l", x[2][1][1], (unit(RD),)), unit(ADD))); o += [("l", n, (z, unit(END))), R(0, 0x40, U, 0)]
            if y == END: o.append(DOT); i += 2; continue
            if y and y[0] == "l" and y[2][0] == END: t[i + 1] = ("l", y[1], (DOT,) + tuple(y[2][1:])); i += 1; continue   # the last word of the phrase is the first one of the loop behind
            raise KeyError("units: second input in an unknown phrase")
        if x[0] == "l" and x[2] == (DOT,) and y == F8: o += [("l", n, (("l", x[1] - 1, (DOT,)), F8)), N8]; i += 2; continue
        if x == F8: raise KeyError("units: store in an unknown phrase")
        o.append(x if x[0] == "r" else ("l", x[1], go(x[2], n))); i += 1
    return tuple(o)
