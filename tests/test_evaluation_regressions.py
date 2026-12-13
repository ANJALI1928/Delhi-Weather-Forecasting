import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weather_pipeline.evaluation import add_conformal_intervals, summarize_predictions, add_ensemble

class EvaluationRegressions(unittest.TestCase):
    def test_exact_conformal_rank(self):
        cal = pd.DataFrame({'model':['m']*4,'horizon':[1]*4,'absolute_error':[1.,2.,3.,4.]})
        pred = pd.DataFrame({'model':['m'],'horizon':[1],'prediction':[10.]})
        self.assertEqual(add_conformal_intervals(pred,cal,.6).iloc[0]['interval_radius'],3.)
    def test_coverage_excludes_missing_actual(self):
        p = pd.DataFrame({'model':['m','m'],'horizon':[1,1],'actual':[1.,np.nan],'absolute_error':[0.,np.nan],'squared_error':[0.,np.nan],'error':[0.,np.nan],'scaled_absolute_error':[0.,np.nan],'lower':[0.,0.],'upper':[2.,2.]})
        self.assertEqual(summarize_predictions(p).iloc[0]['coverage'],1.)
    def test_negative_weight_rejected(self):
        p = pd.DataFrame({'model':['m'],'prediction':[1.]})
        with self.assertRaises(ValueError):
            add_ensemble(p,['m'],{'m':-1})
