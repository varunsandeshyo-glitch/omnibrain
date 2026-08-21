"""
StateGraph — a minimal LangGraph-compatible orchestration engine.

Production target (see requirements.txt): `langgraph.graph.StateGraph`.

Why hand-rolled: this sandbox build has no package-index access, so
`langgraph` cannot be installed. Rather than flatten the orchestration
logic into a single function (which would misrepresent the "Agentic
Orchestrator" module the project brief calls for), this file implements
the actual subset of LangGraph's public API this project needs —
`add_node`, `add_edge`, `add_conditional_edges`, `set_entry_point`,
`compile()` returning a `.invoke(state)` callable — as a plain-Python
directed graph executor over a shared mutable state dict. Node functions
written against this engine are structurally identical to LangGraph node
functions (`def node(state: dict) -> dict`), so migrating to real
`langgraph` later is a matter of changing the `import` line at the top of
`app/agents/build_graph.py`, not rewriting any node logic.

END is a sentinel identical in spirit to `langgraph.graph.END`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

END = "__END__"

NodeFn = Callable[[dict], dict]
ConditionFn = Callable[[dict], str]


@dataclass
class _ConditionalEdge:
    condition: ConditionFn
    path_map: dict[str, str]


@dataclass
class GraphRun:
    """Records the path taken through the graph for a single invocation —
    this is what the UI renders as the agent's "thought process" and what
    the tracer logs as spans."""
    node_order: list[str] = field(default_factory=list)


class CompiledGraph:
    def __init__(self, nodes: dict[str, NodeFn], edges: dict[str, str],
                 conditional_edges: dict[str, _ConditionalEdge], entry_point: str,
                 max_steps: int = 25):
        self.nodes = nodes
        self.edges = edges
        self.conditional_edges = conditional_edges
        self.entry_point = entry_point
        self.max_steps = max_steps

    def invoke(self, state: dict) -> dict:
        state = dict(state)
        run = GraphRun()
        state.setdefault("__trace__", run.node_order)

        current = self.entry_point
        steps = 0
        while current != END:
            steps += 1
            if steps > self.max_steps:
                raise RuntimeError(f"StateGraph exceeded max_steps={self.max_steps}; "
                                    f"possible infinite loop. Path so far: {run.node_order}")
            if current not in self.nodes:
                raise KeyError(f"Unknown node '{current}'. Known nodes: {list(self.nodes)}")

            fn = self.nodes[current]
            result = fn(state)
            if result:
                state.update(result)
            run.node_order.append(current)

            if current in self.conditional_edges:
                cond = self.conditional_edges[current]
                branch_key = cond.condition(state)
                if branch_key not in cond.path_map:
                    raise KeyError(
                        f"Conditional edge from '{current}' returned '{branch_key}', "
                        f"which is not in path_map {list(cond.path_map)}")
                current = cond.path_map[branch_key]
            elif current in self.edges:
                current = self.edges[current]
            else:
                current = END

        return state


class StateGraph:
    """Builder — mirrors `langgraph.graph.StateGraph`'s fluent API."""

    def __init__(self, state_schema: type | None = None):
        self.state_schema = state_schema
        self._nodes: dict[str, NodeFn] = {}
        self._edges: dict[str, str] = {}
        self._conditional_edges: dict[str, _ConditionalEdge] = {}
        self._entry_point: str | None = None

    def add_node(self, name: str, fn: NodeFn) -> "StateGraph":
        self._nodes[name] = fn
        return self

    def set_entry_point(self, name: str) -> "StateGraph":
        self._entry_point = name
        return self

    def add_edge(self, start: str, end: str) -> "StateGraph":
        self._edges[start] = end
        return self

    def add_conditional_edges(self, start: str, condition: ConditionFn,
                               path_map: dict[str, str]) -> "StateGraph":
        self._conditional_edges[start] = _ConditionalEdge(condition=condition, path_map=path_map)
        return self

    def compile(self, max_steps: int = 25) -> CompiledGraph:
        if self._entry_point is None:
            raise ValueError("Entry point not set — call set_entry_point() before compile().")
        missing = [n for n in list(self._edges.values()) + [self._entry_point]
                   if n != END and n not in self._nodes]
        if missing:
            raise ValueError(f"Edges reference undefined node(s): {missing}")
        return CompiledGraph(nodes=self._nodes, edges=self._edges,
                              conditional_edges=self._conditional_edges,
                              entry_point=self._entry_point, max_steps=max_steps)
