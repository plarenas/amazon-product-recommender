import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from recommender.data import load_rows, synthetic_rows, validate
from recommender.metrics import evaluate
from recommender.experiment import dataset, run, tune_svd, demo_recommendations, training_rows
from surprise import SVD
from surprise.model_selection import train_test_split


class DataTests(unittest.TestCase):
    def test_sequential_filter_preserves_order_and_is_not_iterative(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ratings.csv'
            path.write_text('u1,i1,5,0\nu1,i2,4,0\nu1,i3,4,0\nu2,i1,3,0\nu2,i2,2,0\nu2,i4,2,0\nu3,i5,1,0\n')
            rows, info = load_rows(path, min_user=3, min_item=2)
        self.assertEqual(rows, [('u1', 'i1', 5.0), ('u1', 'i2', 4.0), ('u2', 'i1', 3.0), ('u2', 'i2', 2.0)])
        self.assertEqual(info['input_rows'], 7)
        self.assertEqual(info['after_user_filter'], 6)

    def test_rejects_bad_ratings_and_duplicate_pairs(self):
        good = [('u1', 'i1', 5), ('u1', 'i2', 4), ('u2', 'i1', 3), ('u2', 'i2', 2)]
        for bad in [float('nan'), float('inf'), 0, 6]:
            with self.assertRaises(ValueError):
                validate(good[:-1] + [('u3', 'i3', bad)])
        with self.assertRaises(ValueError):
            validate(good + [good[0]])

    def test_demo_is_deterministic_and_has_fictional_ids(self):
        rows = synthetic_rows()
        self.assertEqual(rows, synthetic_rows())
        self.assertEqual(len(rows), 600)
        self.assertTrue(all(u.startswith('demo_user_') and i.startswith('demo_item_') for u, i, _ in rows))


class MetricTests(unittest.TestCase):
    def test_hand_calculated_macro_metrics(self):
        predictions = [('a','x',5,5,{}), ('a','y',1,4,{}), ('a','z',5,2,{}),
                       ('b','x',1,1,{}), ('b','y',2,2,{})]
        result = evaluate(predictions, k=10)
        self.assertAlmostEqual(result['precision_at_10'], .25)
        self.assertAlmostEqual(result['recall_at_10'], .25)
        self.assertAlmostEqual(result['f1_of_macro_precision_recall'], .25)
        self.assertAlmostEqual(result['rmse'], math.sqrt(18/5))

    def test_no_recommendations_has_finite_zero_scores(self):
        scores = evaluate([('u','i',1,2,{})])
        for name in ['precision_at_10','recall_at_10','f1_of_macro_precision_recall']:
            self.assertEqual(scores[name], 0)
        with self.assertRaises(ValueError):
            evaluate([])


class ExperimentTests(unittest.TestCase):
    def test_tuning_receives_training_rows_only(self):
        rows = synthetic_rows()
        train, test = train_test_split(dataset(rows), test_size=.3, random_state=42)
        captured = []
        class Search:
            best_params = {'rmse': {'random_state': 1}}
            best_score = {'rmse': 1.0}
            def __init__(self, *args, **kwargs):
                pass
            def fit(self, data):
                captured.extend((u,i) for u,i,_,_ in data.raw_ratings)
        with patch('recommender.experiment.GridSearchCV', Search):
            tune_svd(train)
        self.assertEqual(len(captured), train.n_ratings)
        self.assertFalse(set(captured) & {(u,i) for u,i,_ in test})

    def test_ordered_split_exposes_unknown_items(self):
        rows = [(f'u{u}', f'i{i}', float(1+(u+i)%5)) for i in range(10) for u in range(5)]
        report, _, _ = run(rows, mode='historical')
        self.assertEqual(report['test_unknown_item_fraction'], 1)
        self.assertEqual(report['test_unknown_user_fraction'], 0)

    def test_recommendations_exclude_training_interactions(self):
        train, _ = train_test_split(dataset(synthetic_rows()), test_size=.3, random_state=42)
        model = SVD(random_state=1).fit(train)
        seen = {i for u,i,_ in training_rows(train) if u == 'demo_user_000'}
        recs = demo_recommendations(train, model)
        self.assertEqual(len(recs), 5)
        self.assertFalse(seen & {r['item'] for r in recs})


if __name__ == '__main__':
    unittest.main()
