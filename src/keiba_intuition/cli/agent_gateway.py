from __future__ import annotations

import argparse
import json
from pathlib import Path

from keiba_intuition.agent.gateway import AgentToolGateway


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace-root", default=".")
    parser.add_argument("--spec", action="store_true")
    parser.add_argument("--call-json", default=None)
    args = parser.parse_args()

    gateway = AgentToolGateway(Path(args.workspace_root))
    if args.spec:
        print(gateway.spec_json())
        return
    if args.call_json is None:
        raise SystemExit("--spec or --call-json is required")
    payload = json.loads(args.call_json)
    result = gateway.call(str(payload["name"]), dict(payload.get("arguments", {})))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
