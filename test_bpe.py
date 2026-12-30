import unittest
from bpe import ByteBPE


class BPETests(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(ByteBPE.train("aaaaa", 1).encode("aaaaa"), [256, 256, 97])

    def test_unseen(self):
        model = ByteBPE.train("banana banana")
        for text in ["", "汉字🙂", "banana\n香蕉", "\x00"]:
            self.assertEqual(model.decode(model.encode(text)), text)

    def test_tie(self):
        self.assertEqual(ByteBPE.train("babab", 1).rules, [(98, 97)])

    def test_empty(self):
        self.assertEqual(ByteBPE.train("").encode("a"), [97])

    def test_invalid(self):
        for token in [-1, 256]:
            with self.assertRaises(ValueError):
                ByteBPE().decode([token])

    def test_replay(self):
        self.assertEqual(ByteBPE.train("abababab", 2).encode("abab"), [257])
