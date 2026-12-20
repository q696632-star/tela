"""Writes native/src/models/common/unicode.inc: the Unicode data the tokenizer needs, probed from the reference's own engine.

The reference is HF tokenizers (Rust): its regex engine decides \\p{L}, \\p{N} and \\s, and its NFC normalizer decides
composition. Python's regex and unicodedata are newer or older than it (4,644 letters differ), so every table here is
read from tokenizers itself, one code point at a time; unicodedata only supplies the combining classes, which are checked
against the reference's reordering before they are written.

Run in ComfyUI's venv:  python native/tools/gen_unicode.py > native/src/models/common/unicode.inc
"""
import sys
import unicodedata

import tokenizers
from tokenizers import Regex, normalizers, pre_tokenizers

nfc, nfd = normalizers.NFC(), normalizers.NFD()
HANGUL = range(0xAC00, 0xD7A4)
CODEPOINTS = [cp for cp in range(0x110000) if not 0xD800 <= cp < 0xE000]


def probe_class(pattern):
    # A removed match leaves nothing: an empty result means the reference's regex matched the whole character.
    split = pre_tokenizers.Split(Regex(pattern), "removed")
    return [cp for cp in CODEPOINTS if not split.pre_tokenize_str(chr(cp))]


def ranges(points):
    out = []
    for cp in points:
        if out and out[-1][1] + 1 == cp:
            out[-1][1] = cp
        else:
            out.append([cp, cp])
    return out


def combining_classes():
    # The reference's data is older than unicodedata's (it leaves U+07FD at class 0), so each class is read from it:
    # one probe mark per class, then every character is placed by how the reference reorders it against the probes.
    probe = {}
    for cp in CODEPOINTS:
        ccc = unicodedata.combining(chr(cp))
        c = chr(cp)
        # A mark the reference knows is reordered behind U+0345 (class 240); U+0345 itself is the top probe.
        is_known = cp == 0x345 or nfd.normalize_str("\u0345" + c) != "\u0345" + c
        if ccc and ccc not in probe and nfd.normalize_str(c) == c and is_known:
            probe[ccc] = c
    known = sorted(probe)
    for a in known:
        for b in known:
            want = probe[a] + probe[b] if a <= b else probe[b] + probe[a]
            assert nfd.normalize_str(probe[a] + probe[b]) == want, (a, b)

    def moved(text, want):
        return nfd.normalize_str(text) != want

    classes = {}
    for cp in CODEPOINTS:
        c = chr(cp)
        if nfd.normalize_str(c) != c:
            continue
        below_top = moved(probe[240] + c, probe[240] + c)  # 0 < class < 240
        is_top = moved(c + probe[known[0]], c + probe[known[0]])  # class > the lowest probe's
        if not below_top and not is_top:
            continue
        # The class is the largest probe it does not move behind: binary search over the sorted probes.
        lo, hi = 0, len(known) - 1  # c is moved behind probe[known[i]] iff its class is below known[i]
        while lo < hi:
            mid = (lo + hi) // 2
            if moved(probe[known[mid]] + c, probe[known[mid]] + c):
                hi = mid
            else:
                lo = mid + 1
        classes[cp] = known[lo] if (not moved(probe[known[lo]] + c, probe[known[lo]] + c)) else known[lo - 1] if lo else 1
    return classes


def emit(name, rows, width):
    print(f"inline constexpr std::uint32_t {name}[][{width}] = {{")
    for i in range(0, len(rows), 6):
        print("    " + " ".join("{" + ", ".join(str(v) for v in row) + "}," for row in rows[i:i + 6]))
    print("};")


def main():
    letters = ranges(probe_class(r"\p{L}"))
    numbers = ranges(probe_class(r"\p{N}"))
    spaces = ranges(probe_class(r"\s"))

    classes, last = [], None
    for cp, ccc in sorted(combining_classes().items()):
        if last and last[1] + 1 == cp and last[2] == ccc:
            last[1] = cp
        else:
            last = [cp, cp, ccc]
            classes.append(last)
    lost = [cp for cp in CODEPOINTS if unicodedata.combining(chr(cp)) and not any(lo <= cp <= hi for lo, hi, _ in classes)]
    print("marks the reference leaves at class 0:", len(lost), [hex(c) for c in lost[:8]], file=sys.stderr)

    decomposed, pool = [], []
    for cp in CODEPOINTS:
        if cp in HANGUL:
            continue
        full = nfd.normalize_str(chr(cp))
        if full != chr(cp):
            decomposed.append([cp, len(pool), len(full)])
            pool.extend(ord(ch) for ch in full)

    pairs = []
    for cp in CODEPOINTS:
        if cp in HANGUL:
            continue
        spec = unicodedata.decomposition(chr(cp)).split()
        if len(spec) == 2 and not spec[0].startswith("<"):
            first, second = int(spec[0], 16), int(spec[1], 16)
            if nfc.normalize_str(chr(first) + chr(second)) == chr(cp):
                pairs.append([first, second, cp])
    pairs.sort()
    # Every pair of fully decomposed characters the table does not hold must stay apart in the reference (a decomposable
    # first, like U+00C2, composes by way of its decomposition, which the algorithm does).
    held = {(f, s) for f, s, _ in pairs}
    firsts = sorted({f for f, _, _ in pairs if nfd.normalize_str(chr(f)) == chr(f)})
    seconds = sorted({s for _, s, _ in pairs if nfd.normalize_str(chr(s)) == chr(s)})
    for f in firsts:
        for s in seconds:
            composed = nfc.normalize_str(chr(f) + chr(s))
            assert (len(composed) == 1) == ((f, s) in held), (hex(f), hex(s))

    print(f"// Generated by native/tools/gen_unicode.py from tokenizers {tokenizers.__version__} (letters, numbers, space: its regex "
          f"engine; decompositions, compositions: its NFC; combining classes: unicodedata {unicodedata.unidata_version}, checked "
          "against its reordering). Do not edit.")
    emit("letter_ranges", letters, 2)
    emit("number_ranges", numbers, 2)
    emit("space_ranges", spaces, 2)
    emit("combining_ranges", classes, 3)
    emit("decomposition_index", decomposed, 3)  # {code point, offset into the pool, length}: the full canonical decomposition
    print("inline constexpr std::uint32_t decomposition_pool[] = {")
    for i in range(0, len(pool), 12):
        print("    " + ", ".join(str(v) for v in pool[i:i + 12]) + ",")
    print("};")
    emit("composition_pairs", pairs, 3)  # {first, second, composite}, sorted
    print(f"{len(letters)} {len(numbers)} {len(spaces)} {len(classes)} {len(decomposed)} {len(pool)} {len(pairs)}", file=sys.stderr)


main()
