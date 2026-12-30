import json
import tempfile
from pathlib import Path
from unittest import TestCase

from fxiii import codex_research as book, research_rank, scout, coverage as c


class ResearchTests(TestCase):
    def test_lineage_and_read_only_packet(self):
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp)
            fields=dict.fromkeys(book.FIELDS["hypothesis"],"test")
            fields.update(train="2020-01-01/2021-01-01",validation="2020-12-01/2022-01-01")
            with self.assertRaises(ValueError):
                book.append(home,"hypothesis",fields)
            fields["validation"]="2021-01-01/2022-01-01"
            parent=book.append(home,"hypothesis",fields)
            fail=dict.fromkeys(book.FIELDS["failure"],"test")
            with self.assertRaises(ValueError):
                book.append(home,"failure",fail,"unknown")
            child=book.append(home,"failure",fail,parent)
            packet=book.packet(home)
            self.assertEqual(packet["open_items"],[child])
            self.assertFalse(packet["execution"] or packet["dispatch"])
            with self.assertRaises(ValueError):
                book.append(home,"failure",dict(fail,execution=True),parent)

    def test_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp)
            row=dict(run=1,coverage=.25,cumulative_recall=None,advantage=-2)
            for data in ({"2014":[row]},dict(folders=["a"],metrics=[row])):
                (home/"cumulative.json").write_text(json.dumps(data))
                fold=next(iter(book.review(home)["folds"].values()))
                self.assertEqual(len(fold["checkpoints"]),2)
                self.assertEqual(fold["behind_random"],[1])

    def test_unseen_and_interaction(self):
        model=research_rank.Archive()
        x=dict(signal="s",policy="p",regime="flat",stop=1)
        other=dict(x,stop=2)
        for i in range(50):
            model.observe(i,x,dict(reward=1.,score=1.,recent=1.))
        a,b=model.estimate(x),model.estimate(other)
        self.assertGreater(a[0],b[0])
        self.assertLess(a[1],b[1])
        self.assertIn(tuple(x.items())[0:2]+(("stop",1),),model.data)

    def test_adaptive_arms(self):
        grid=dict(signal=list("abcd"),policy=list("xyz"),regime=list("123"),stop=list(range(80)))
        memory=scout.Memory()
        rows={str(i):dict(score=i,method="random",reward=.2,recent=i) for i in range(200)}
        memory.advance(grid,dict(proposals=rows,control=list(range(200))),"first")
        def train(ids):
            return {i:(float(i),[1.,2.,3.]) for i in ids}
        trace,design,_=scout.explore(grid,train,500,15,memory=memory)
        self.assertFalse(memory.tried.intersection(trace))
        self.assertEqual(sum(design["allocation"].values()),500)
        self.assertTrue({"predict","uncertain","archive"}<={v["method"] for v in trace.values()})
