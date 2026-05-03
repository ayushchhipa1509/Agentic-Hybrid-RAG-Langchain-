from __future__ import annotations

import json
from pathlib import Path

from src.agent.graph import answer_question


def main() -> None:
    path = Path(__file__).with_name("test_queries.jsonl")
    for line in path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        response = answer_question(item["question"], thread_id="eval")
        print(json.dumps({"question": item["question"], **response.__dict__}, indent=2))


if __name__ == "__main__":
    main()
