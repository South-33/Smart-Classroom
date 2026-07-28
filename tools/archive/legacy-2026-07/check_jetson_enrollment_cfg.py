import json, sys
with open("/home/jetsonnum/SmartCampus2/.codex/jetson_runtime_config.json") as f:
    d = json.load(f)
for key in d:
    if "enroll" in key.lower() or "convex" in key.lower() or "backend" in key.lower():
        print(f"{key}: {json.dumps(d[key], indent=2)}")
