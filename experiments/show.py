#!/usr/bin/env python3
"""Print the readable story of one or more run folders."""
import json
import sys

KEEP = ("cmd", "status", "fault", "detail", "reason", "ref", "cm", "alarm", "visible", "by", "obj", "resolved", "success",
        "why", "ms", "age_ticks", "n", "tick", "dx", "dy", "truth_pos_err_cm", "truth_right_object", "content", "error")
for d in sys.argv[1:]:
    print("==", d.rstrip("/").split("/")[-1])
    for line in open(d + "/events.jsonl"):
        e = json.loads(line)
        if e["type"] in ("turn_start", "midstream_preempt", "scene_init"):
            continue
        print(f"{e['t']:6.1f} {e['type']:20s}", {k: v for k, v in e.items() if k in KEEP and v not in ("", None)})
