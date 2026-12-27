# Round-trip, training, special token and save/load tests for TokenizerBase and RegexTokenizer.
# Run from the repository root: pytest tests/test_tokenizer.py
import pytest
import regex as re

from lmforge.paths import TOKENIZER_DATA_PATH
from lmforge.tokenizer.base_tokenizer import TokenizerBase
from lmforge.tokenizer.regex_tokenizer import RegexTokenizer, GPT2_SPLIT_PATTERN, GPT4_SPLIT_PATTERN

DATA_FILE = TOKENIZER_DATA_PATH / "tiny_shakespeare.txt"
SPECIALS = ["<|endoftext|>", "<|pad|>"]
TOKENIZER_CLASSES = [TokenizerBase, RegexTokenizer]


# Independent reference: plain chunked BPE without deduplication, written separately from the tokenizer classes.
# If RegexTokenizer.train ever disagrees with this, one of the optimizations broke something.
def reference_bpe(text, num_merges, initial_vocab_size=256, pattern=GPT2_SPLIT_PATTERN):
    chunks = [list(chunk.encode("utf-8")) for chunk in re.findall(pattern, text)]
    merges = {}
    for new_idx in range(initial_vocab_size, initial_vocab_size + num_merges):
        stats = {}
        for ids in chunks:
            for pair in zip(ids, ids[1:]):
                stats[pair] = stats.get(pair, 0) + 1
        if not stats:
            break
        top_pair = max(stats, key=stats.get)
        if stats[top_pair] < 2:
            break
        new_chunks = []
        for ids in chunks:
            out, i = [], 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i + 1]) == top_pair:
                    out.append(new_idx)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            new_chunks.append(out)
        chunks = new_chunks
        merges[top_pair] = new_idx
    return merges


@pytest.fixture(scope="module")
def texts():
    if not DATA_FILE.exists():
        pytest.skip(f"Missing {DATA_FILE} (it is gitignored, download Tiny Shakespeare first)")
    text = DATA_FILE.read_text(encoding="utf-8")
    train_text, test_text = text[:200_000], text[300_000:320_000]   # test text is never seen in training
    cases = ["the cat saw the dog and the bird", "a a a", "zq", "", "e", "Merhaba dünya, ğüşıöç 🙂",
             "  multiple   spaces\n\n\ttab", "I'm can't 12345 3.14", test_text]
    return train_text, test_text, cases


# One trained tokenizer per (class, specials) pair, shared by the tests below.
@pytest.fixture(scope="module", params=[(cls, specials) for cls in TOKENIZER_CLASSES for specials in ([], SPECIALS)],
                ids=lambda p: f"{p[0].__name__}-specials{len(p[1])}")
def trained(request, texts):
    cls, specials = request.param
    train_text, _, _ = texts
    data, size = (train_text[:20_000], 306) if cls is TokenizerBase else (train_text, 556)
    tok = cls(special_tokens=specials)
    tok.train(data, size)
    return cls, tok, data, size, len(specials)


@pytest.mark.parametrize("cls", TOKENIZER_CLASSES, ids=lambda c: c.__name__)
def test_fresh_tokenizer(cls, texts):
    _, _, cases = texts
    fresh = cls(min_frequency=3)
    assert fresh.vocab_size == 256 and fresh.min_frequency == 3
    assert all(fresh.decode(fresh.encode(s)) == s for s in cases)


@pytest.mark.parametrize("cls", TOKENIZER_CLASSES, ids=lambda c: c.__name__)
def test_special_token_names_are_copied(cls):
    names = ["<|endoftext|>"]
    copied = cls(special_tokens=names)
    names.append("changed later")
    assert copied.special_token_names == ["<|endoftext|>"]


def test_vocab_size(trained):
    _, tok, _, size, _ = trained
    assert tok.vocab_size == size


def test_merge_ids_are_contiguous(trained):
    _, tok, _, size, k = trained
    assert sorted(tok.merges.values()) == list(range(256, size - k))


def test_special_ids_follow_merges(trained):
    _, tok, _, size, k = trained
    assert list(tok.special_tokens.values()) == list(range(size - k, size))


def test_round_trip(trained, texts):
    _, tok, _, _, _ = trained
    _, _, cases = texts
    for s in cases:
        assert tok.decode(tok.encode(s)) == s, repr(s[:40])


def test_compresses_and_ids_in_vocab(trained, texts):
    _, tok, _, _, _ = trained
    _, test_text, _ = texts
    ids = tok.encode(test_text)
    assert len(ids) < len(test_text.encode())
    assert all(i in tok.vocab for i in ids)


def test_retrain_is_deterministic(trained):
    _, tok, data, size, _ = trained
    before = (list(tok.merges.items()), dict(tok.special_tokens))
    tok.train(data, size)
    assert (list(tok.merges.items()), tok.special_tokens) == before


def test_save_load_identical(trained, texts, tmp_path):
    cls, tok, _, size, _ = trained
    _, test_text, _ = texts
    path = tmp_path / "tok.json"
    tok.save(str(path))
    loaded = cls.load(str(path))
    assert list(loaded.merges.items()) == list(tok.merges.items())
    assert loaded.vocab == tok.vocab
    assert loaded.special_tokens == tok.special_tokens
    assert loaded._config() == tok._config()
    assert loaded.vocab_size == size
    assert loaded.encode(test_text) == tok.encode(test_text)


def test_regex_matches_reference_bpe(texts):
    train_text, _, _ = texts
    tok = RegexTokenizer()
    tok.train(train_text, 556)
    assert list(tok.merges.items()) == list(reference_bpe(train_text, 300).items())


def test_retrain_smaller_vocab(texts):
    train_text, _, _ = texts
    tok = RegexTokenizer()
    tok.train(train_text, 556)
    tok.train(train_text, 300)
    assert len(tok.merges) == 44 and tok.vocab_size == 300


def test_early_stop_specials_have_no_gap(texts):
    train_text, _, _ = texts
    early = RegexTokenizer(min_frequency=10**9, special_tokens=SPECIALS)
    early.train(train_text, 556)
    assert list(early.special_tokens.values()) == [256, 257]
    assert early.vocab_size == 258


@pytest.fixture(scope="module")
def gpt4_saved(texts, tmp_path_factory):
    train_text, _, _ = texts
    gpt4 = RegexTokenizer(pattern=GPT4_SPLIT_PATTERN, special_tokens=SPECIALS)
    gpt4.train(train_text, 400)
    path = tmp_path_factory.mktemp("gpt4") / "gpt4.json"
    gpt4.save(str(path))
    return gpt4, path


def test_gpt4_pattern_survives_save_load(gpt4_saved, texts):
    gpt4, path = gpt4_saved
    _, test_text, _ = texts
    loaded = RegexTokenizer.load(str(path))
    assert loaded.pattern == GPT4_SPLIT_PATTERN
    assert loaded.special_tokens == gpt4.special_tokens
    assert loaded.encode(test_text) == gpt4.encode(test_text)


def test_loading_with_wrong_class_is_rejected(gpt4_saved):
    _, path = gpt4_saved
    with pytest.raises(AssertionError):
        TokenizerBase.load(str(path))
