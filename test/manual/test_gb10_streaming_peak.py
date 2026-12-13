import unittest

from sglang.benchmark.traffic_metrics import calculate_metrics
from sglang.benchmark.traffic_requests import RequestFuncOutput


class WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


class TestStreamingPeak(unittest.TestCase):
    def test_chunk_boundaries(self):
        for chunks in ([" two", " three", " four"], [" two three four"], ["", " two three four"]):
            with self.subTest(chunks=chunks):
                output = RequestFuncOutput(
                    generated_text="one two three four",
                    success=True,
                    latency=0.4,
                    ttft=0.1,
                    itl=[0.3 / len(chunks)] * len(chunks),
                    text_chunks=chunks,
                    output_len=4,
                    start_time=1.0,
                )
                result, _ = calculate_metrics(
                    None, [output], 1.0, WordTokenizer(), "sglang-oai-chat", accept_length=3
                )
                self.assertEqual(result.total_output, 4)
                self.assertEqual(result.max_output_tokens_per_s, 4)


if __name__ == "__main__":
    unittest.main()
