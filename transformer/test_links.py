"""Offline mutation tests for the two released name-prediction tables."""
from functools import cache
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock,patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import check_links
from links_score import single
from tokens import BOS,V
import numpy as np


class Readings(unittest.TestCase):
    def test_release(self):
        check_links.check(False)

    def test_all_columns_through_checker(self):
        # Patch only the in-memory records. Even columns absent from the
        # balanced summary must fail before any aggregate comparison.
        read=cache(check_links.load)
        main=read("readings")["arms"]["aligned"]["readings"][0]
        balanced=read("challenge")["readings"]["aligned"][0]
        with patch.object(check_links,"load",read):
            for split,row in (("main",main),("balanced",balanced)):
                for col,original in enumerate(row):
                    loss=col in (0,3,5,6)
                    for bad in (-1 if loss else 2,float("nan"),float("inf"),-float("inf")):
                        with self.subTest(split=split,col=col,value=bad):
                            row[col]=bad
                            try:
                                with self.assertRaises(ValueError) as exc:
                                    check_links.check(False)
                                reason="invalid loss" if loss else "invalid flag"
                                self.assertEqual(exc.exception.args,(reason,split,"aligned",0))
                            finally:
                                row[col]=original

    def test_dimensions_and_types(self):
        valid=[.5,1,1,2.,1,.75,.25,1]
        for rows in ([],[valid,valid],[valid[:-1]],[valid+[0]],[None]):
            with self.subTest(rows=rows),self.assertRaises(ValueError):
                check_links.check_readings({"arm":rows},1)
        for col,bad in ((0,True),(3,"2"),(5,None),(6,10**400),(1,True),(2,.5),(4,-1),(7,"1")):
            row=valid.copy()
            row[col]=bad
            with self.subTest(col=col),self.assertRaises(ValueError):
                check_links.check_readings({"arm":[row]},1)

    def test_inconsistent_fields(self):
        cases=[
            ("pair accuracy",    [1.1,1,0,2.,1,.75,.25,1]),
            ("pair accuracy",    [ .5,1,1,2.,0,.75,.25,0]),
            ("exchange switch",  [ .5,1,1,2.,0,1.5,.25,1]),
            ("exchange switch",  [1.5,0,0,2.,0,1.5,.25,0]),
            ("vocabulary loss",  [ .5,1,1,.4,1,.75,.25,1]),
            ("vocabulary winner",[1.5,0,1,2.,1,.75,.25,0]),
            ("vocabulary winner",[ .5,1,1,11,1,.75,.25,1]),
            ("vocabulary miss",  [ .5,1,0,1.,1,.75,.25,1]),
            ("tie target",       [ 1.,1,1,2.,1, 1.,.25,1]),
        ]
        for balanced in (False,True):
            for reason,row in cases:
                with self.subTest(row=row,balanced=balanced),self.assertRaisesRegex(ValueError,reason):
                    check_links.check_readings({"arm":[row,row]},2,balanced=balanced)

    def test_argmax_ties(self):
        # Alphabetical candidate order is the reverse of token ID order.
        # Exercise exact one-bit losses and roundoff in the actual scorer.
        for score in (0.,1.,20.):
            logits=np.full((1,V),-10.,dtype=np.float32)
            logits[0,[302,301]]=score
            model=Mock()
            model.forward.return_value=logits
            rows=[single(model,dict(ids=[BOS,302,301],candidates=[302,301],target=t))
                  for t in (0,1)]
            self.assertEqual([(r[1],r[2],r[4],r[7]) for r in rows],[(1,0,0,0),(0,1,1,0)])
            check_links.check_readings({"a":rows},2)
            check_links.check_readings({"a":rows},2,balanced=True)
            with self.assertRaisesRegex(ValueError,"tie target"):
                check_links.check_readings({"a":rows[::-1]},2,balanced=True)
            with self.assertRaisesRegex(ValueError,"tie target"):
                check_links.check_readings({"a":rows,"b":rows[::-1]},2)

    def test_close_but_distinct_logits(self):
        # Tiny strict wins on both passes are possible even within roundoff
        # tolerance. A forced tie would incorrectly forbid the switch.
        a=np.full((1,V),-10.,dtype=np.float32)
        a[0,[302,301]]=[-1e-13,1e-13]
        b=a.copy()
        b[0,[301,302]]=[-1e-13,1e-13]
        model=Mock()
        model.forward.side_effect=[a,b,a]
        row=single(model,dict(ids=[BOS,302,301],candidates=[302,301],target=1))
        self.assertEqual((row[1],row[4],row[7]),(1,1,1))
        check_links.check_readings({"a":[row]},1)


if __name__=="__main__":
    unittest.main()
