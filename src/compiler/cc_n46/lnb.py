"""lnb.py: unit of one step of a cluster: 8 columns x 8 channels for 8-bit data, 4 x 4 for 16-bit data. LN = compute step, LI / LO = 8-byte words of the input / output data (columns and channels of one tile). use(bits) switches at run time"""
import os
def use(bits):
    global BITS, LN, LI, LO
    BITS = bits; LN = 4 if bits.startswith("a16_w16") else 8; LI = 4 if bits.startswith("a16") else 8; LO = 4 if bits.endswith("a16") else 8
use(os.environ.get("BITS", "a8_w8_a8"))
