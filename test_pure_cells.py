"""Runs the notebook cells tagged "pure" (no GPU needed) and checks the brief's data rules."""
import json, sys
nb = json.load(open("fft_lora_takehome.ipynb"))
ns = {}
for c in nb["cells"]:
    if c["cell_type"] == "code" and "pure" in c["metadata"].get("tags", []):
        src = c["source"].replace('"REPLACE_WITH_YOUR_STUDENT_ID"', '"TEST123"')
        exec(compile(src, "cell", "exec"), ns)

train, val, test_id, test_ood, general = (ns[k] for k in ("train", "val", "test_id", "test_ood", "general"))
assert (len(train), len(val), len(test_id), len(test_ood), len(general)) == (1000, 100, 200, 100, 30)
assert ns["leakage_overlap"] == 0
assert [e["template"] for e in test_ood] == ["T5"] * 50 + ["T6"] * 50
assert all(e["template"] in ("T1", "T2", "T3", "T4") for e in train + val + test_id)
for e in train + test_id + test_ood:
    g = e["gold"]
    assert list(g) == ns["KEYS"]
    assert len(g["order_id"]) == 4 and 1 <= g["quantity"] <= 9 and 1 <= int(g["date"].split()[0]) <= 28
    # every gold value appears in the text (the task is solvable)
    assert all(str(v) in e["text"] for v in g.values()), e
assert all(g["kind"] == "math" for g in general[:20]) and all(g["kind"] == "capital" for g in general[20:])
for g in general[:20]:
    a, op, b = g["question"][8:-1].split()
    assert 10 <= int(a) <= 99 and 10 <= int(b) <= 99 and (op == "+" or int(a) > int(b))
# determinism: same seed -> same data
ns2 = {}
for c in nb["cells"]:
    if c["cell_type"] == "code" and "pure" in c["metadata"].get("tags", []):
        exec(compile(c["source"].replace('"REPLACE_WITH_YOUR_STUDENT_ID"', '"TEST123"'), "cell", "exec"), ns2)
assert ns2["test_id"] == test_id and ns2["general"] == general
# probe scoring
gp, item = ns["general_pass"], {"kind": "math", "answer": "85"}
assert gp("85", item) and gp("The answer is 85.", item) and not gp("185", item) and not gp("850", item)
assert gp("new delhi", {"kind": "capital", "answer": "Delhi"})
# labels
le = ns["label_extraction"]; g = test_id[0]["gold"]; s = json.dumps(g)
assert le(s, g, False) == "ok" and le("x " + s, g, False) == "extra_text"
assert le("```json\n" + s + "\n```", g, False) == "code_fence" and le(s[:20], g, True) == "truncated"
assert le("no json", g, False) == "not_json"
assert le(json.dumps({**g, "city": "Nowhere"}), g, False) == "wrong_value"
assert le(json.dumps({k: v for k, v in g.items() if k != "date"}), g, False) == "missing_field"
assert le(json.dumps({**{k: v for k, v in g.items() if k != "date"}, "order_date": g["date"]}), g, False) == "wrong_key"
# DPO pairs
pt, pe = ns["pref_train"], ns["pref_test"]
assert len(pt) == 600 and len(pe) == 100
for p in pt:
    gold = json.loads(p["chosen"][0]["content"]); rej = p["rejected"][0]["content"]
    if p["kind"] == "format":
        assert "```" in rej and json.dumps(gold) in rej
    else:
        r = json.loads(rej); assert sum(r[k] != gold[k] for k in gold) == 2
print("ALL PURE-CELL CHECKS PASSED")
