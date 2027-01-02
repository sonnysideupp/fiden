"""Generate run_tree.json: what `Client.read_run(id, load_child_runs=True)` returns, a
`langsmith.schemas.Run` with its `child_runs`, serialized by the langsmith SDK's own model (0.18.3).
Nothing is sent anywhere. (A `RunTree` leaves `child_runs` out when it serializes.)"""

import json
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from langsmith.schemas import Run

HERE = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
T0 = datetime(2025, 12, 20, 10, 0, 0, tzinfo=UTC)
TRACE = uuid.UUID("01940000-0000-7000-8000-0000000000f1")


def run(rid, name, run_type, start, end, inputs, outputs, parent=None, **kw):
    return Run(
        id=rid,
        name=name,
        run_type=run_type,
        start_time=T0 + timedelta(seconds=start),
        end_time=T0 + timedelta(seconds=end),
        inputs=inputs,
        outputs=outputs,
        trace_id=TRACE,
        parent_run_id=parent,
        **kw,
    )


ids = [uuid.UUID(f"01940000-0000-7000-8000-0000000000f{i}") for i in range(1, 6)]
llm = run(
    ids[1],
    "ChatOpenAI",
    "llm",
    0.1,
    1.2,
    {"messages": [[{"role": "user", "content": "refund order 7"}]]},
    {
        "generations": [
            [
                {
                    "text": "",
                    "message": {
                        "tool_calls": [{"name": "lookup_order", "args": {"order_id": "7"}, "id": "call_1"}]
                    },
                }
            ]
        ]
    },
    parent=ids[0],
    prompt_tokens=82,
    completion_tokens=17,
    total_tokens=99,
    status="success",
    extra={
        "invocation_params": {"model": "gpt-4o-mini"},
        "metadata": {"ls_model_name": "gpt-4o-mini", "langgraph_node": "agent"},
    },
)
tool = run(
    ids[2],
    "lookup_order",
    "tool",
    1.3,
    1.4,
    {"order_id": "7"},
    {"output": {"status": "refunded"}},
    parent=ids[0],
    status="success",
    extra={"metadata": {"langgraph_node": "tools"}},
)
fail = run(
    ids[3],
    "issue_refund",
    "tool",
    1.5,
    1.6,
    {"order_id": "7"},
    None,
    parent=ids[0],
    status="error",
    error="RefundError: order 7 already refunded",
    extra={"metadata": {"langgraph_node": "tools"}},
)
root = run(
    ids[0],
    "support",
    "chain",
    0.0,
    2.0,
    {"question": "refund order 7"},
    {"answer": "Already refunded."},
    status="success",
    child_runs=[llm, tool, fail],
    extra={"metadata": {"thread_id": "conv-42", "user_id": "cust-981"}},
    feedback_stats={"thumbs": {"n": 1, "avg": 0.0}},
)
(HERE / "run_tree.json").write_text(json.dumps(json.loads(root.model_dump_json()), indent=1) + "\n")
