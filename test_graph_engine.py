import unittest

from app.agents.graph import END, StateGraph


class TestStateGraphEngine(unittest.TestCase):
    def test_linear_graph_runs_all_nodes_in_order(self):
        g = StateGraph()
        g.add_node("a", lambda s: {"path": s.get("path", []) + ["a"]})
        g.add_node("b", lambda s: {"path": s["path"] + ["b"]})
        g.set_entry_point("a")
        g.add_edge("a", "b")
        g.add_edge("b", END)
        out = g.compile().invoke({})
        self.assertEqual(out["path"], ["a", "b"])
        self.assertEqual(out["__trace__"], ["a", "b"])

    def test_conditional_routing_picks_correct_branch(self):
        g = StateGraph()
        g.add_node("start", lambda s: {})
        g.add_node("left", lambda s: {"went": "left"})
        g.add_node("right", lambda s: {"went": "right"})
        g.set_entry_point("start")
        g.add_conditional_edges("start", lambda s: "L" if s["x"] < 0 else "R",
                                 {"L": "left", "R": "right"})
        g.add_edge("left", END)
        g.add_edge("right", END)
        compiled = g.compile()
        self.assertEqual(compiled.invoke({"x": -5})["went"], "left")
        self.assertEqual(compiled.invoke({"x": 5})["went"], "right")

    def test_compile_fails_fast_on_undefined_node_reference(self):
        g = StateGraph()
        g.add_node("a", lambda s: {})
        g.set_entry_point("a")
        g.add_edge("a", "does_not_exist")
        with self.assertRaises(ValueError):
            g.compile()

    def test_compile_fails_without_entry_point(self):
        g = StateGraph()
        g.add_node("a", lambda s: {})
        with self.assertRaises(ValueError):
            g.compile()

    def test_infinite_loop_is_caught_by_max_steps(self):
        g = StateGraph()
        g.add_node("loop", lambda s: {})
        g.set_entry_point("loop")
        g.add_edge("loop", "loop")
        with self.assertRaises(RuntimeError):
            g.compile(max_steps=10).invoke({})

    def test_invalid_conditional_branch_key_raises(self):
        g = StateGraph()
        g.add_node("a", lambda s: {})
        g.add_node("b", lambda s: {})
        g.set_entry_point("a")
        g.add_conditional_edges("a", lambda s: "unmapped_key", {"x": "b"})
        with self.assertRaises(KeyError):
            g.compile().invoke({})


if __name__ == "__main__":
    unittest.main()
