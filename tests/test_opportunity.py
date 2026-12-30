from unittest import TestCase

from fxiii import opportunity as op

FAMILY=("trend","strength","control","trend",1,"follow",None,None,(1,1,None))
TERMS=dict(room_net_bp=3.)


def add(engine,day,normal=2.,stress=1.,gap=False,ids=(0,),family=FAMILY):
    engine.observe(day*86400,day,[(i,family,normal,stress,gap) for i in ids])


def predict(engine,day=20,i=0):
    return engine.forecast(day*86400,i,FAMILY,TERMS)


class EvidenceTests(TestCase):
    def test_missing_not_zero_and_not_permanent(self):
        engine=op.Evidence()
        for day in range(12):
            add(engine,day)
        add(engine,12,-.5,-1.,True)
        r=predict(engine)
        self.assertEqual(r["gate"],"eligible")
        self.assertEqual(r["gaps"],1)
        self.assertAlmostEqual(r["normal"],23.5/13)
        add(engine,13,-.5,-1.,True)
        self.assertEqual(predict(engine)["gate"],"coverage")
        self.assertEqual(predict(engine,120)["gate"],"sparse")

    def test_sparse_peer_pool_no_double_count_or_future(self):
        e=op.Evidence()
        for day in range(12):
            add(e,day,ids=(0,1,2) if day<3 else (1,2))
        with self.assertRaises(ValueError):
            predict(e,11)
        forecast=predict(e)
        self.assertEqual(forecast["borrowed"],9)
        self.assertEqual(forecast["observed"],3)
        self.assertEqual(forecast["gate"],"eligible")
        self.assertEqual(predict(e,i=1)["borrowed"],0)
        self.assertEqual(predict(e,i=3)["gate"],"sparse")
        self.assertEqual(predict(e,i=1)["scope"],"context")

    def test_losing_candidate_and_unrelated_peers(self):
        e=op.Evidence()
        for day in range(3):
            add(e,day,-.01,-.02)
        for day in range(3,12):
            add(e,day,ids=(1,),family=(*FAMILY[:-1],(0,1,None)))
        self.assertEqual(predict(e)["borrowed"],0)
        for day in range(12,21):
            add(e,day,ids=(1,))
        self.assertEqual(predict(e,22)["gate"],"expectation")

    def test_stress_is_separate_and_day_clustering(self):
        for stress,gate in ((-.5,"eligible"),(-5.,"cost_stress")):
            e=op.Evidence()
            for day in range(12):
                add(e,day,stress=stress)
            self.assertEqual(predict(e)["gate"],gate)
            self.assertEqual(e.forecast(20*86400,0,FAMILY,dict(room_net_bp=0.))["gate"],"cost_room")
        e=op.Evidence()
        for hour in range(12):
            e.observe(hour*3600,0,[(0,FAMILY,8.,6.,False)])
        self.assertEqual(predict(e)["gate"],"sparse")
