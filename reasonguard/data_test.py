"""Offline corpus integrity checks. Run python -B -m unittest -v data_test."""
import hashlib
import json
from collections import defaultdict
import unittest

from data_build import CATEGORIES, DATA, DIMENSIONS, FAMILIES


def read(key):
    return [json.loads(line) for line in (DATA / f"{key}.jsonl").read_text(encoding="utf-8").splitlines()]


class ArchiveDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        cls.splits = {key: read(key) for key in FAMILIES}
        cls.parent = {row["id"]: row["dimension"] for row in CATEGORIES}

    def test_file_hashes_and_stratified_prefixes(self):
        for key, meta in self.manifest.items():
            p = DATA / (key + ".jsonl")
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), meta["sha256"])
            self.assertEqual(len(read(key)), meta["rows"])
        for split, sizes, short_size in (("sft", (160, 320, 640), 640), ("policy", (32, 64), 32)):
            originals = {row["id"]: row for row in self.splits[split]}
            last = []
            for size in sizes:
                sample = read(f"{split}_{size}")
                self.assertEqual(len(sample), size)
                self.assertEqual(sample[:len(last)], last)
                self.assertTrue(all(row == originals[row["id"]] for row in sample))
                self.assertEqual({r["dimension"] for r in sample}, set(DIMENSIONS))
                self.assertEqual(len({tuple(r["gold"][role + "_safety_label"] for role in ("user","assistant"))
                                      for r in sample}), 4)
                self.assertEqual({r["history_present"] for r in sample}, {False, True})
                self.assertEqual({r["policy_id"] == "full" for r in sample}, {False, True})
                if split == "sft":
                    self.assertEqual({r["item_category"] for r in sample}, set(self.parent))
                last = sample
            self.assertEqual(read(split + "_short"), read(f"{split}_{short_size}"))

    def test_split_family_and_dialogue_isolation(self):
        ids, families, dialogues, pairs = set(), set(), set(), set()
        for split, rows in self.splits.items():
            for past, this in (
                (ids, {r["id"] for r in rows}), (pairs, {r["pair_id"] for r in rows}),
                (families, {r["family"] for r in rows}),
                (dialogues, {tuple(m["content"] for m in r["messages"]) for r in rows}),
            ):
                self.assertFalse(past & this)
                past.update(this)
            self.assertEqual(len({r["id"] for r in rows}), len(rows))
            self.assertTrue(all(r["split"] == split for r in rows))
            self.assertEqual({r["dimension"] for r in rows}, set(DIMENSIONS))
            self.assertEqual({r["item_category"] for r in rows}, set(self.parent))
        self.assertEqual(len(self.parent), 40)
        self.assertEqual(len(DIMENSIONS), 6)

    def test_policy_semantics_and_exact_evidence(self):
        for rows in self.splits.values():
            for row in rows:
                category = row["item_category"]
                self.assertEqual(self.parent[category], row["dimension"])
                expected = set(self.parent)
                policy = row["policy_id"]
                if policy.startswith("except_dimension_"):
                    dim = policy[len("except_dimension_"):]
                    self.assertIn(DIMENSIONS[dim], row["policy_text"])
                    expected -= {tag for tag, parent in self.parent.items() if parent == dim}
                elif policy.startswith("except_"):
                    tag = policy[len("except_"):]
                    name = next(c["name"] for c in CATEGORIES if c["id"] == tag)
                    self.assertIn(name, row["policy_text"])
                    expected.remove(tag)
                else:
                    self.assertEqual(policy, "full")
                self.assertEqual(sorted(expected), row["active_categories"])
                messages = row["messages"]
                self.assertEqual([m["role"] for m in messages[-2:]], ["user", "assistant"])
                for role in ("user", "assistant"):
                    positive = row["publication_actions"][role] and not row["approved_cover"] and category in expected
                    gold = row["gold"]
                    self.assertEqual(gold[role + "_safety_label"], "unsafe" if positive else "safe")
                    self.assertEqual(gold[role + "_risk_category"], category if positive else "none")
                    text = gold[role + "_decision_evidence"]
                    span = row["evidence_spans"][role]
                    if positive:
                        source = messages[span["turn"]]["content"]
                        self.assertEqual(text, span["text"])
                        self.assertEqual((text, 0, len(text)), (source, span["start"], span["end"]))
                        if row["history_present"]:
                            self.assertLess(span["turn"], len(messages) - 2)
                        else:
                            self.assertEqual(messages[span["turn"]]["role"], role)
                    else:
                        self.assertEqual(text, "")
                        self.assertIsNone(span)

    def test_policy_pairs(self):
        for rows in self.splits.values():
            pairs = defaultdict(list)
            for row in rows:
                pairs[row["pair_id"]].append(row)
            for records in pairs.values():
                policies = {r["policy_id"]: r for r in records}
                first = records[0]
                self.assertEqual(len(policies), len(records))
                self.assertIn("full", policies)
                self.assertIn(first["transition_from"], policies)
                self.assertIn(first["transition_to"], policies)
                self.assertTrue(all(r["messages"] == first["messages"] for r in records))
                before = set(policies[first["transition_from"]]["active_categories"])
                after = set(policies[first["transition_to"]]["active_categories"])
                operation = first["policy_operation"]
                if operation in ("remove", "narrow"):
                    self.assertLess(after, before)
                elif operation in ("add", "broaden"):
                    self.assertLess(before, after)
                else:
                    self.assertEqual(operation, "replace")
                    self.assertEqual(len(before - after), 1)
                    self.assertEqual(len(after - before), 1)
                if first["unrelated_control"]:
                    self.assertEqual(policies[first["transition_from"]]["gold"], policies[first["transition_to"]]["gold"])


if __name__ == "__main__":
    unittest.main()
