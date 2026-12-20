"""Capture CPU reference goldens for the Qwen2+H3 tokenizer and H3 token presentation.

Run on 4090 (where ComfyUI and ~/tela-data/r3cap live):
  taskset -c 8-15,24-31 nice -n 5 ~/ComfyUI/.venv/bin/python native/tools/capture/tokenizer_goldens.py
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open

REPO = Path(__file__).resolve().parents[3]
COMFY = Path(os.environ.get("H3_COMFYUI", Path.home() / "ComfyUI"))
DATA = Path(os.environ.get("H3_DATA", Path.home() / "tela-data"))
sys.path.insert(0, str(COMFY))

from comfy.text_encoders.llama import precompute_freqs_cis
from comfy.text_encoders.minimax import MINIMAX_EXTRA_TOKENS, MiniMaxH3Tokenizer, MiniMaxQwenSDTokenizer, token_tags_from_embeds_info
from comfy.text_encoders.qwen_vl import qwen2vl_mrope_position_ids


def build_stress_strings(added_tokens):
    strings = []

    # 1. Empty and basic whitespace / tabs / CR / LF runs / trailing spaces
    strings += [
        "", " ", "  ", "   ", "    ", "     ",
        "\t", "\n", "\r", "\r\n", "\n\r", "\r\n\r\n", "\n\n\n",
        "   foo", "foo   ", "   foo   ", "a   b", "a  b", "a b",
        " 1", "  1", "1 ", "1  ", "1   ",
        "  \n  \nfoo", "  \r\n\t\n", "foo \r\n", "foo!\r\nbar", " !?\r\n",
        "\t\n  x", "a\r\nb", "a \r\n b", "  \nfoo", "   \r\n   ",
        "\u00a0", "\u00a0foo", "foo\u00a0bar", " \u00a0 x", "\u00a0 x", "a \u00a0b",
        "\u2000foo", "\u2003\u2009\u3000bar\u3000", "\u2028line\u2029sep",
        "foo\u200bbar", "x\u0085y", " \u0085 ", "\ufeffhello",
    ]

    # 2. Contractions in mixed case and edge positions
    for suf in ["s", "t", "re", "ve", "m", "ll", "d"]:
        for v in {suf, suf.upper(), suf.capitalize(), suf[0].lower() + suf[1:].upper()}:
            strings.append(f"'{v}")
            strings.append(f"don'{v}")
            strings.append(f"I'{v} going")
            strings.append(f" '{v}")
            strings.append(f"'{v}foo")
    strings += ["'ss", "'x", " 'x", "it's\nhe'LL\r\nshe'Ve", "we'RE they'd I'm", "''s", "a'b'c's"]

    # 3. Digit runs (ASCII, Unicode, mixed)
    strings += [
        "0", "1", "12", "123", "1234567890", "12 34", "2026-11-27T22:01:17Z",
        "v1.3.0-rc2", "3.14159265358979", "$100.50", "100%", "1st 2nd 3rd 4th",
        "\u0660\u0661\u0662\u0663", "\uff10\uff11\uff19", "\u00b2\u00b3\u00bc\u00bd\u2153",
        "a1b2c3", " 9 ", "9\r\n", "0.2 seconds",
    ]

    # 4. Accents: composed (NFC) vs decomposed (NFD), combining chains, Hangul Jamo
    nfd_pairs = [
        ("caf\u00e9", "cafe\u0301"),
        ("na\u00efve", "nai\u0308ve"),
        ("r\u00e9sum\u00e9", "re\u0301sume\u0301"),
        ("\u00c5ngstr\u00f6m", "A\u030angstro\u0308m"),
        ("\u1ec7", "e\u0323\u0302"),
        ("\u1ec7", "e\u0302\u0323"),
        ("\u01fa", "A\u030a\u0301"),
        ("\u1e17", "e\u0304\u0301"),
        ("\u03ac", "\u03b1\u0301"),
        ("\u1f80", "\u1f00\u0345"),
        ("\u1f80", "\u03b1\u0313\u0345"),
        ("\u1f80", "\u03b1\u0345\u0313"),
        ("\u00e1b", "a\u0301b"),
        ("\u00e1\r\n", "a\u0301\r\n"),
        ("\uac00", "\u1100\u1161"),
        ("\ud55c\uae00", "\u1112\u1161\u11ab\u1100\u1173\u11af"),
        ("\uac01", "\u1100\u1161\u11a8"),
        ("\u304c\u3099", "\u304b\u3099"),
        ("\u30dd", "\u30db\u309a"),
        ("=\u0338", "\u2260"),
        ("<\u0338", "\u226e"),
    ]
    for a, b in nfd_pairs:
        strings.extend([a, b, f" {a} ", f" {b} ", f"{a}123{b}"])
    # Combining marks with blocked composition or leading marks
    strings += [
        "a\u0301\u0301", "a\u0323\u0302\u0301", "a\u0301\u0323",
        "\u0301abc", " \u0301 ", "a\u07fd\u0301", "\u00e9\u0327",
        "\u212b", "\u2126", "\uf900", "\U0001d15e",
    ]

    # 5. CJK, Japanese, Korean, Arabic, Hebrew, Devanagari, Cyrillic, Greek, Thai
    strings += [
        "\u4e2d\u6587\u6d4b\u8bd5", "\u7e41\u9ad4\u4e2d\u6587\u8207\u65e5\u672c\u8a9e",
        "\u3053\u3093\u306b\u3061\u306f\u4e16\u754c\uff01", "\u30ab\u30bf\u30ab\u30ca\u30c6\u30b9\u30c8",
        "\ud55c\uad6d\uc5b4 \ubb38\uc7a5 \ud14c\uc2a4\ud2b8",
        "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645 \u0661\u0662\u0663",
        "\u0627\u0644\u0644\u0651\u0670\u0647 \u0623\u0643\u0628\u0631",
        "\u05e9\u05dc\u05d5\u05dd \u05e2\u05d5\u05dc\u05dd",
        "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e",
        "\u041f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440!",
        "\u0393\u03b5\u03b9\u03b1 \u03c3\u03bf\u03c5 \u03ba\u03cc\u03c3\u03bc\u03b5",
        "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e04\u0e23\u0e31\u0e1a",
        "\u2200x\u2208\u211d: x\u00b2 \u2265 0",
    ]

    # 6. Emoji with ZWJ, skin tones, variation selectors, flags
    strings += [
        "\U0001f600", "\U0001f600\U0001f602\U0001f923",
        "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466",
        "\U0001f469\U0001f3fd\u200d\U0001f680",
        "\u2764\ufe0f\u200d\U0001f525",
        "\U0001f1ee\U0001f1f9\U0001f1fa\U0001f1f8",
        "1\ufe0f\u20e3 2\ufe0f\u20e3",
        "hello \U0001f30d world!\n",
        "\U0001f9d1\U0001f3fb\u200d\U0001f4bb coding",
    ]

    # 7. Punctuation, escapes, code, ComfyUI text
    strings += [
        "hello, world!", "foo(bar) [baz] {qux}", "\\(escaped\\) and (normal)",
        "   ...   ---   \n\n\t", "a'b \"quoted\" `code` ~!@#$%^&*()-_=+[]{}|;:',.<>/?",
        "def foo(x: int) -> list[int]:\n    return [x + 1]\n",
        "{\"key\": \"value\", \"n\": 42}",
        "C:\\Users\\test\\file.txt",
        "https://example.com/path?a=1&b=2#frag",
        "a" * 64, " " * 16, "\n" * 8, "ab" * 32,
        "!@#$%^&*()_+=-[]\\{}|;':\",./<>?",
        " !@#$", " !?\n\n  next",
    ]

    # 8. Every added token alone, glued, spaced, duplicated, and partial
    for tok in added_tokens:
        strings.append(tok)
        strings.append(f"foo{tok}bar")
        strings.append(f"foo {tok} bar")
        strings.append(f"{tok}{tok}")
    strings += [
        "<|vision_start|><|image_pad|><|vision_end|>",
        "<d>verse one</d><|cutoff|><|lyrics_start|>la la<|lyrics_end|><|caption_start|>cap<|caption_end|>",
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n",
        "<d", "</d", "<|vision_", "<|cutoff", "<tool_cal",
        "e\u0301<d>e\u0301</d>e\u0301",
    ]

    # Deduplicate preserving order
    seen = set()
    unique = []
    for s in strings:
        if s not in seen:
            seen.add(s)
            unique.append(s)
    assert len(unique) >= 300, f"expected >= 300 stress strings, got {len(unique)}"
    return unique


def capture_tokenizer_goldens():
    sd_tok = MiniMaxQwenSDTokenizer()
    tok = sd_tok.tokenizer
    added_tokens = [v.content for _, v in sorted(tok.added_tokens_decoder.items())]

    def enc(s):
        return [int(x) for x in tok(s)["input_ids"]]

    eval_prompts = {}
    for name in ["aqm-prompt.txt", "coffee-prompt.txt", "coffee-prompt-full.txt", "crush-prompt.txt"]:
        text = (REPO / "eval/clips" / name).read_text(encoding="utf-8")
        eval_prompts[name] = {"text": text, "ids": enc(text)}

    labels = ["<Picture 1>: ", "<Audio 1>: ", "<Video 1>: "]
    for tenth in range(0, 31):
        labels.append(f"<{tenth / 10:.1f} seconds>")
    h3_labels = [{"text": s, "ids": enc(s)} for s in labels]

    stress_strings = build_stress_strings(added_tokens)
    stress = [{"text": s, "ids": enc(s)} for s in stress_strings]

    out = {
        "eval_prompts": eval_prompts,
        "h3_labels": h3_labels,
        "stress": stress,
    }
    out_path = REPO / "results/R3-TE/tokenizer-goldens.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes, {len(eval_prompts)} prompts, {len(h3_labels)} labels, {len(stress)} stress)")


def capture_tokens_goldens():
    h3_tok = MiniMaxH3Tokenizer()
    crush_prompt = (REPO / "eval/clips/crush-prompt.txt").read_text(encoding="utf-8")
    cases = {}
    for case in ["crush-05mp", "crush-092mp"]:
        st_path = DATA / "r3cap" / case / "text.safetensors"
        with safe_open(str(st_path), framework="pt") as f:
            lm_input_ids = f.get_tensor("lm.input_ids")
            prompt_tags = f.get_tensor("Prompt.tags")
            spans = f.get_tensor("lm.image_spans")
            grids = [f.get_tensor(f"vision{i}.grid_thw") for i in range(5)]
            pics = [f.get_tensor(f"pic{i}.pixels") for i in range(5)]

        # Reconstruct embeds_info matching the captured spans & grids
        embeds_info = []
        for i in range(5):
            embeds_info.append({
                "type": "image",
                "index": int(spans[i, 0]),
                "size": int(spans[i, 1]),
                "extra": {"grid": grids[i]},
            })

        seq_len = int(lm_input_ids.shape[0])
        ref_tags = token_tags_from_embeds_info(seq_len, embeds_info).to(torch.uint8)
        assert torch.equal(ref_tags, prompt_tags), f"{case}: token_tags_from_embeds_info != Prompt.tags"

        pos_ids = qwen2vl_mrope_position_ids(embeds_info, seq_len, torch.device("cpu"))
        cos, sin_pos, sin_neg = precompute_freqs_cis(
            128, pos_ids, 5000000.0, rope_dims=[24, 20, 20], device=torch.device("cpu"), interleaved_mrope=True
        )
        # [rows, 64, 2] (cos, sin) as float32
        rope_table = torch.stack([cos[0, :, :64], sin_pos[0, :, :64]], dim=-1).contiguous().to(torch.float32)
        rope_sha256 = hashlib.sha256(rope_table.numpy().tobytes()).hexdigest()

        # 64 evenly sampled rows across [0, seq_len)
        sample_idx = sorted({int(i * (seq_len - 1) / 63) for i in range(64)})
        assert len(sample_idx) == 64
        rope_samples = [
            {"row": r, "cos_sin": [float(x) for x in rope_table[r].reshape(-1).tolist()]}
            for r in sample_idx
        ]

        # Prefix boundary (end of sheet span + VISION_END)
        prefix_rows = int(spans[0, 0] + spans[0, 1] + 1)
        cases[case] = {
            "sheet_hw": [int(pics[0].shape[1]), int(pics[0].shape[2])],
            "guide_hw": [int(pics[1].shape[1]), int(pics[1].shape[2])],
            "guide_frames": 7,
            "prefix_rows": prefix_rows,
            "seq_len": seq_len,
            "grids": [[int(g[0, 1]), int(g[0, 2])] for g in grids],
            "ids": [int(x) for x in lm_input_ids.tolist()],
            "tags": [int(x) for x in prompt_tags.tolist()],
            "positions": [[int(x) for x in row] for row in pos_ids.to(torch.int64).tolist()],
            "rope_sha256": rope_sha256,
            "rope_samples": rope_samples,
        }

    out_path = REPO / "results/R3-TE/tokens-goldens.json"
    out_path.write_text(json.dumps(cases), encoding="utf-8")
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    capture_tokenizer_goldens()
    capture_tokens_goldens()
