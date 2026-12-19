import json
import re
import unittest

from torch import nn

from archscope.export import standalone_html
from archscope.graph import graph_payload
from archscope.record import Recorder
from archscope.tree import build_tree


class ExportTest(unittest.TestCase):
    def setUp(self):
        self.model = nn.Sequential(*[nn.Sequential(nn.LayerNorm(4), nn.Linear(4, 4)) for _ in range(3)])

    def test_the_file_needs_no_server(self):
        html = standalone_html(graph_payload("toy", build_tree(self.model)))
        script = html.split('<script type="module">')[1]
        self.assertIsNone(re.search(r"^\s*(import|export) ", script, re.M))
        self.assertIn("function createArchitecture(source)", script)
        self.assertNotIn('src="', html)
        self.assertNotIn('href="', html)

    def test_recorded_activations_travel_with_the_graph(self):
        recorder = Recorder(self.model)
        recorder.start()
        self.model(__import__("torch").ones(1, 4))
        overlay = recorder.stop()
        html = standalone_html(graph_payload("toy", build_tree(self.model), recorder), {0: overlay}, step=0)
        data = json.loads(html.split('id="archscope-data">')[1].split("</script>")[0])
        self.assertEqual(data["step"], 0)
        self.assertEqual(set(data["activations"]["0"]["rms"]), set(overlay["rms"]))

    def test_text_in_the_data_cannot_close_the_script(self):
        html = standalone_html(graph_payload("</script><b>x", build_tree(self.model)))
        self.assertEqual(html.count("</script>"), 2)


if __name__ == "__main__":
    unittest.main()
