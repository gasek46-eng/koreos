#!/usr/bin/env python3
"""Physically prune CJK/non-RU-EN-Code tokens from a .kora4 model and its tokenizer.json."""
import json, os, struct, sys

def gpt2_bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

DEC = gpt2_bytes_to_unicode()

def is_dropped_cp(cp):
    return (
        (0x0590 <= cp <= 0x06FF) or  # Hebrew/Arabic
        (0x0900 <= cp <= 0x109F) or  # Indic/Thai/Myanmar
        (0x1100 <= cp <= 0x11FF) or  # Hangul Jamo
        (0x2E80 <= cp <= 0x9FFF) or  # CJK Radicals/Kana/Kanji
        (0xAC00 <= cp <= 0xD7AF) or  # Hangul Syllables
        (0xF900 <= cp <= 0xFAFF) or  # CJK Compat
        (0xFE30 <= cp <= 0xFE4F) or  # CJK Compat Forms
        (0xFF00 <= cp <= 0xFFEF) or  # Fullwidth
        (0x20000 <= cp <= 0x2FFFF)   # CJK Ext
    )

def token_is_cjk(tok_str):
    raw = bytes(DEC[ch] for ch in tok_str if ch in DEC)
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return any(is_dropped_cp(ord(ch)) for ch in txt)

def main():
    if len(sys.argv) != 5:
        print("Usage: prune_vocab.py <in.kora4> <in_tok.json> <out.kora4> <out_tok.json>")
        sys.exit(1)
    in_kora, in_tok, out_kora, out_tok = sys.argv[1:5]
    tj = json.load(open(in_tok, "r", encoding="utf-8"))
    vocab = tj["model"]["vocab"]
    added = {a["id"]: a for a in tj.get("added_tokens", [])}
    inv_vocab = {i: s for s, i in vocab.items()}
    for i, a in added.items():
        inv_vocab[i] = a["content"]

    with open(in_kora, "rb") as f:
        hdr_bytes = bytearray(f.read(80))
    # kora4_header_t: 14*uint32 (56B) + 2*float (8B) + 2*uint64 (16B) = 80B
    hdr = list(struct.unpack("<14I2f2Q", hdr_bytes))
    magic, ver, n_layers, hidden_dim, ffn_dim, n_heads, n_kv, vocab_size, n_exp, topk, arch_gen, full_int, arch_flags, mtp, rms_eps, rope_theta, tensor_count, table_offset = hdr
    assert magic == 0x34524F4B, f"Bad magic: {hex(magic)}"

    keep_set = set(added.keys())
    for b_id in range(256):
        keep_set.add(b_id)
    for tid in range(vocab_size):
        if tid in keep_set:
            continue
        s = inv_vocab.get(tid)
        if s is None or not token_is_cjk(s):
            keep_set.add(tid)

    # Align vocab_size to 32 rows for clean SIMD alignment
    keep_ids = sorted(tid for tid in keep_set if tid < vocab_size)
    old_to_new = {old: new for new, old in enumerate(keep_ids)}
    new_vocab_size = len(keep_ids)

    # Filter merges & remap vocab
    new_vocab = {s: old_to_new[i] for s, i in vocab.items() if i in old_to_new}
    new_added = []
    for a in tj.get("added_tokens", []):
        if a["id"] in old_to_new:
            na = dict(a)
            na["id"] = old_to_new[a["id"]]
            new_added.append(na)
    new_merges = []
    for m in tj["model"].get("merges", []):
        a, b = m if isinstance(m, list) else m.split(" ", 1)
        if a in new_vocab and b in new_vocab and (a + b) in new_vocab:
            new_merges.append(m)
    tj["model"]["vocab"] = new_vocab
    tj["model"]["merges"] = new_merges
    tj["added_tokens"] = new_added
    with open(out_tok, "w", encoding="utf-8") as f:
        json.dump(tj, f, ensure_ascii=False)

    # Rewrite .kora4 pruning rows of embed_tokens and lm_head
    with open(in_kora, "rb") as fin:
        fin.seek(table_offset)
        entry_fmt = "<96s4I2Q"  # 96 + 4*4(16) + 2*8(16) = 128 bytes
        esz = struct.calcsize(entry_fmt)
        entries = [list(struct.unpack(entry_fmt, fin.read(esz))) for _ in range(tensor_count)]

        hdr[7] = new_vocab_size
        cur_off = (80 + tensor_count * esz + 4095) & ~4095
        with open(out_kora, "wb") as fout:
            fout.write(b"\x00" * cur_off)
            for e in entries:
                name_b, dtype, rows, cols, resv, off4k, blen = e
                name = name_b.split(b"\x00", 1)[0].decode("utf-8", "replace")
                fin.seek(off4k)
                e[5] = cur_off
                if name in ("model.embed_tokens.weight", "lm_head.weight") and rows == vocab_size:
                    row_bytes = blen // rows
                    e[2] = new_vocab_size
                    e[6] = new_vocab_size * row_bytes
                    # Read full tensor once into memory or chunked
                    data = fin.read(blen)
                    out_chunks = [data[tid * row_bytes:(tid + 1) * row_bytes] for tid in keep_ids]
                    fout.write(b"".join(out_chunks))
                    written = len(keep_ids) * row_bytes
                else:
                    left = blen
                    while left > 0:
                        chunk = fin.read(min(left, 4 * 1024 * 1024))
                        fout.write(chunk)
                        left -= len(chunk)
                    written = blen
                padded = (written + 4095) & ~4095
                if padded > written:
                    fout.write(b"\x00" * (padded - written))
                cur_off += padded

            fout.seek(0)
            fout.write(struct.pack("<14I2f2Q", *hdr))
            fout.seek(table_offset)
            for e in entries:
                fout.write(struct.pack(entry_fmt, *e))

    print(f"Pruned vocab: {vocab_size} -> {new_vocab_size} ({100*new_vocab_size/vocab_size:.1f}%), merges: {len(new_merges)}")

if __name__ == "__main__":
    main()
