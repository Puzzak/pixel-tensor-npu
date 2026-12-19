"""Split a compiled Google Tensor tflite (one DISPATCH_OP) into the pieces libnpu_g6 loads, with no schema module needed.
  externalized programs (G5/G6, DGC0 v6/v7): <out>/desc.bin (DGC0 descriptor) + p0.bin..pN.bin (darwinn_external_parameter_k:
      p0 = DIVE control image, p1 = weights + scales, p2 = instruction stream) + io.txt
  monolithic programs (G3/G4 rio_a0, DGC0 v5): <out>/program.dgc0 (weights + instructions inline) + io.txt
io.txt lists the DISPATCH_OP inputs/outputs in op order (= the program's I/O order; outputs are NOT alphabetical),
in the format dgc_run.c / libnpu_g6 tools read: "  in[k]  name [shape] dtype" / "  out[k] name [shape] dtype".
Same outputs as santafe/split_program.py + dgc_io.py on the phone, without the generated tools_schema module.
usage: split_dgc0.py <compiled.tflite> <out_dir>"""
import os, struct, sys
from flatbuffers import flexbuffers

TYPES = {0: "f32", 1: "f16", 2: "i32", 3: "u8", 4: "i64", 6: "bool", 7: "i16", 9: "i8", 17: "i4"}


class T:  # flatbuffer table
    def __init__(s, b, pos):
        s.b, s.pos = b, pos
        vt = pos - struct.unpack_from("<i", b, pos)[0]
        s.vt, s.vtlen = vt, struct.unpack_from("<H", b, vt)[0]

    def off(s, f):
        o = 4 + 2 * f
        return struct.unpack_from("<H", s.b, s.vt + o)[0] if o < s.vtlen else 0

    def scalar(s, f, fmt, d=0):
        o = s.off(f)
        return struct.unpack_from(fmt, s.b, s.pos + o)[0] if o else d

    def ref(s, f):
        o = s.off(f)
        return s.pos + o + struct.unpack_from("<I", s.b, s.pos + o)[0] if o else None

    def string(s, f):
        r = s.ref(f)
        return None if r is None else bytes(s.b[r + 4:r + 4 + struct.unpack_from("<I", s.b, r)[0]]).decode()

    def vec(s, f):
        r = s.ref(f)
        return (r + 4, struct.unpack_from("<I", s.b, r)[0]) if r is not None else (0, 0)

    def tables(s, f):
        st, n = s.vec(f)
        return [T(s.b, st + 4 * i + struct.unpack_from("<I", s.b, st + 4 * i)[0]) for i in range(n)]

    def ints(s, f):
        st, n = s.vec(f)
        return list(struct.unpack_from(f"<{n}i", s.b, st)) if n else []

    def bytes_(s, f):
        st, n = s.vec(f)
        return bytes(s.b[st:st + n])


def model(b, base):
    return T(b, base + struct.unpack_from("<I", b, base)[0])


def buffer_data(b, base, m, idx):
    buf = m.tables(4)[idx]
    st, n = buf.vec(0)
    if n:
        return bytes(b[st:st + n])
    off, size = buf.scalar(1, "<Q"), buf.scalar(2, "<Q")       # large models: data after the flatbuffer
    return bytes(b[base + off:base + off + size])


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    b = open(src, "rb").read()
    m = model(b, 0)
    sg = m.tables(2)[0]
    ops = sg.tables(3)
    if len(ops) != 1:
        sys.exit(f"expected one DISPATCH_OP, found {len(ops)} ops")
    op, tens = ops[0], sg.tables(0)
    with open(os.path.join(out, "io.txt"), "w", newline="\n") as f:
        for label, fld in (("in", 1), ("out", 2)):
            for k, i in enumerate(op.ints(fld)):
                t = tens[i]
                f.write(f"  {label}[{k}]{' ' if label == 'in' else ''} {t.string(3)} {t.ints(0)} {TYPES.get(t.scalar(1, '<b'), t.scalar(1, '<b'))}\n")
    opts = flexbuffers.Loads(op.bytes_(5))
    bc = b[opts["bytecode_offset"]:opts["bytecode_offset"] + opts["bytecode_size"]]
    if bc[4:8] == b"DGC0":                                       # old apply_plugin builds: the bytecode IS the DGC0
        open(os.path.join(out, "program.dgc0"), "wb").write(bc)
        print(f"monolithic DGC0 (raw bytecode) {len(bc)} B, entry {opts.get('name')}")
        return
    mi = model(bc, 0)
    s2 = mi.tables(2)[0]
    iop = s2.tables(3)[0]
    co = iop.bytes_(5)
    if not co and iop.scalar(10, "<Q"):                         # >2 GB-style models: large_custom_options_offset/size
        lo, ls = iop.scalar(9, "<Q"), iop.scalar(10, "<Q")      # (fields 9/10), offset from the inner model start
        co = bytes(bc[lo:lo + ls])
    d = co.find(b"DGC0") - 4
    params = {}
    for t in s2.tables(0):
        name = t.string(3) or ""
        if name.startswith("darwinn_external_parameter_"):
            p = buffer_data(bc, 0, mi, t.scalar(2, "<I"))
            size = struct.unpack_from("<I", p, 248)[0]                # 0x100-byte header; payload size = u32 #62
            params[int(name.rsplit("_", 1)[1])] = p[0x100:0x100 + size]
    if not params:
        open(os.path.join(out, "program.dgc0"), "wb").write(co[d:])
        print(f"monolithic DGC0 {len(co) - d} B (no external parameters), entry {opts.get('name')}")
        return
    open(os.path.join(out, "desc.bin"), "wb").write(co[d:])
    for k in sorted(params):
        open(os.path.join(out, f"p{k}.bin"), "wb").write(params[k])
    print(f"externalized: desc {len(co) - d} B + " + " + ".join(f"p{k} {len(params[k])} B" for k in sorted(params))
          + f", entry {opts.get('name')}")


main()
