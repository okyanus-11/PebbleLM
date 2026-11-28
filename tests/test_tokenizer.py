from pebble.tokenizer import BOS, EOS, ByteTokenizer

def test_utf8_round_trip():
    t = ByteTokenizer()
    text = "PebbleLM — merhaba 🌱"
    assert t.decode(t.encode(text)) == text

def test_special_tokens():
    t = ByteTokenizer()
    ids = t.encode("ok", add_bos=True, add_eos=True)
    assert ids[0] == BOS and ids[-1] == EOS
    assert t.decode(ids) == "ok"
