"""UTF-8 byte tokenizer: 0..255 are bytes; 256/257/258 are BOS/EOS/PAD."""
BOS, EOS, PAD = 256, 257, 258
VOCAB_SIZE = 259

class ByteTokenizer:
    vocab_size = VOCAB_SIZE

    def encode(self, text, add_bos=False, add_eos=False):
        ids = list(text.encode("utf-8"))
        if add_bos: ids.insert(0, BOS)
        if add_eos: ids.append(EOS)
        return ids

    def decode(self, ids, skip_special_tokens=True):
        out = bytearray()
        labels = {BOS: "<bos>", EOS: "<eos>", PAD: "<pad>"}
        for value in ids:
            value = int(value)
            if 0 <= value <= 255:
                out.append(value)
            elif not skip_special_tokens and value in labels:
                out.extend(labels[value].encode("ascii"))
        return out.decode("utf-8", errors="replace")
