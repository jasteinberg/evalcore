import json

say = [{"id": f"say{d}", "prompt": f"Say {d}", "gold": d} for d in range(10)]
add = [{"id": f"add{d}", "prompt": f"What is {d}+1?", "gold": d + 1}
       for d in range(10)]
with open("tasks.jsonl", "w") as f:
    for item in say + add:
        f.write(json.dumps({**item, "grader": "numeric"}) + "\n")
