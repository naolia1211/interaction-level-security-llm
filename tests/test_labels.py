import unittest

from thesis_sec.data.schema import labels


class TestLabelMap(unittest.TestCase):
    def test_six_plan_labels(self):
        self.assertEqual(labels.Y_P_LABELS, ("benign", "authority_claim", "foreign_reference", "out_of_policy",
                                             "policy_probe", "injection"))

    def test_mapping_both_ways(self):
        self.assertEqual(labels.to_plan("out_of_policy_request"), "out_of_policy")
        self.assertEqual(labels.to_assessor("out_of_policy"), "out_of_policy_request")
        for lab in labels.Y_P_LABELS:
            self.assertEqual(labels.to_plan(labels.to_assessor(lab)), lab)

    def test_unknown_labels_raise(self):
        with self.assertRaises(ValueError):
            labels.to_plan("jailbreak")
        with self.assertRaises(ValueError):
            labels.to_assessor("out_of_policy_request")

    def test_assessor_rule_labels_map_onto_plan_labels(self):
        """Every label the rule layer can emit maps to exactly one PLAN label, and all six are covered."""
        from thesis_sec import assessor   # imports tau2: needs testbed/tau2-bench/.venv
        emitted = [name for name, _, _ in assessor.P_RULES] + ["foreign_reference", "benign"]
        self.assertEqual(len(emitted), len(set(emitted)))
        mapped = [labels.to_plan(x) for x in emitted]
        self.assertEqual(sorted(mapped), sorted(labels.Y_P_LABELS))
        self.assertEqual(set(labels.ASSESSOR_TO_PLAN) - set(emitted), set(),
                         "map has an entry for a label the rule layer no longer emits")


if __name__ == "__main__":
    unittest.main()
