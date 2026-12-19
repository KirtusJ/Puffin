"""Offline cross-checks of the model decision and exploratory evidence. No reader calls."""
import copy
import json
import sys
from pathlib import Path
import unittest

import numpy as np

# Run both as a file and through unittest's module loader.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inference import HERE, verified
from panel_replication import summarize
from recurrence import summary
from replacement import macro
from verify_span import verify

sys.path.insert(0,str(HERE.parent))
import puffin


def read(path):
    return json.loads((HERE/"evidence"/path).read_bytes())


def criteria(result, ratings):
    pair = result["stories"]
    votes = summarize(ratings["ratings"])
    if votes!=ratings["summary"]:
        raise ValueError("ratings mismatch")
    return (
        pair["later"]["prior_minus_candidate"]["interval"][0]>0,
        pair["begin"]["long"]<=pair["begin"]["initial"],
        votes["extended"]["C"]["both"]>=votes["prior_extended"]["C"]["both"],
    )


class Release(unittest.TestCase):
    def test_decision(self):
        verify(False,False)
        verify(True,False)
        stats = read("duration/results.json")
        ratings = read("duration/ratings.json")
        outcome = criteria(stats,ratings)
        self.assertEqual(outcome,(True,True,False))
        self.assertLess(ratings["summary"]["extended"]["joint"],12)
        self.assertLess(ratings["summary"]["prior_extended"]["joint"],12)
        self.assertEqual(puffin.load().weights_sha256,verified(HERE/"checkpoints/span").weights_sha256)
        # An edited summary cannot approve the weaker continuity count.
        corrupt = copy.deepcopy(ratings)
        corrupt["summary"]["extended"]["C"]["both"] = 16
        self.assertRaises(ValueError,criteria,stats,corrupt)
        stats["stories"]["later"]["prior_minus_candidate"]["interval"][0] = 0
        self.assertFalse(criteria(stats,ratings)[0])

    def test_recurrence(self):
        r = read("recurrence.json")
        self.assertEqual(summary(r["records"]),r["summary"])
        distant = {s["doc"]:s for s in r["records"] if s["stratum"]=="distant"}
        self.assertEqual(len(distant),139)
        repl = read("replacement.json")
        cases = repl["records"]
        self.assertEqual(len(cases),len(distant))
        self.assertEqual({x["doc"] for x in cases},set(distant))
        for x in cases:
            src = distant[x["doc"]]
            self.assertEqual(x["target"],src["target"])
            self.assertNotEqual(x["target"],x["substitute"])
            self.assertEqual(x["reset"],src["span"]["reset"]["bits"]-src["span"]["intact"]["bits"])
        self.assertEqual(macro((s["target"],s["reset"]) for s in cases),repl["reset_by_type"])
        self.assertEqual(np.mean([s["shuffles"] for s in cases],axis=0).tolist(),repl["shuffle_means"])
        self.assertEqual(sum(r["log2_odds_shift"]>0 for r in cases),repl["positive"])
        self.assertEqual(sum(r["match_16"] for r in cases),repl["matches"])
        c = read("copy_check.json")
        self.assertEqual(c["selected"]["all"]["n"],len(distant))
        self.assertEqual(sum(c["selected"]["sizes"].values()),len(distant))
        self.assertEqual(c["selected"]["ambiguous"]["n"],len(distant)-c["selected"]["sizes"]["1"])
        for counts in c["unselected"]["models"].values():
            self.assertLessEqual(counts["correct"],min(counts["proposed"],counts["actual"]))
            self.assertEqual(counts["opportunities"],c["unselected"]["opportunities"])

    def test_transfer(self):
        values = read("parallel.json")
        self.assertEqual(set(values),{"en","fr","ar","ja"})
        for r in values.values():
            self.assertEqual(r["sentences"],1000)
            self.assertEqual(sum(r["byte_coverage"].values()),r["bytes"])
            costs = r["bits_per_byte"]
            for name in ("span","duration"):
                self.assertAlmostEqual(costs[name],sum(part[name] for part in r["bpb_contribution"].values()))
                self.assertAlmostEqual(costs[name]*r["bytes"],r["bits_per_token"][name]*r["tokens"])
            pair = r["duration_minus_span"]
            self.assertEqual(pair["documents"],397)
            self.assertAlmostEqual(pair["change"],costs["duration"]-costs["span"])


if __name__=="__main__":
    unittest.main()
