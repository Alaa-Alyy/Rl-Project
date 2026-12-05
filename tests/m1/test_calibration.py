import pandas as pd
import pytest

from src.environment.calibration.calibrate_assistments import clean_dataset


def _rows(correct_values, extra_values=None):
    extra_values = extra_values or ["first", "second"][:len(correct_values)]
    return pd.DataFrame({
        "user_id": [10] * len(correct_values),
        "order_id": [100] * len(correct_values),
        "skill_name": ["Addition Whole Numbers"] * len(correct_values),
        "correct": correct_values,
        "original": [1] * len(correct_values),
        "irrelevant_source_field": extra_values,
    })


def test_clean_dataset_deduplicates_same_bkt_observation_key():
    cleaned, report = clean_dataset(_rows([1, 1]), min_students=1, max_skills=None)
    assert len(cleaned) == 1
    assert report["rows_after_dedup"] == 1


def test_clean_dataset_rejects_conflicting_labels_for_duplicate_key():
    with pytest.raises(ValueError, match="conflicting correctness labels"):
        clean_dataset(_rows([0, 1]), min_students=1, max_skills=None)



def test_calibration_records_fit_settings(tmp_path, monkeypatch):
    import json
    from src.environment.calibration import calibrate_assistments as module

    rows = module.make_synthetic_assistments_like(n_students=30, n_skills=2)[0]
    fitted = pd.DataFrame([dict(prior=0.2, learns=0.2, guesses=0.2, slips=0.1, forgets=0.0)])

    def fit(train, forgets, num_fits, seed):
        assert num_fits == 3
        return fitted

    monkeypatch.setattr(module, 'fit_with_pybkt', fit)
    monkeypatch.setattr(module, 'evaluate', lambda *args: {})
    monkeypatch.setattr(module, 'irt_moments', lambda train: {'ability_sd': 1.0, 'difficulty_scale': 1.0})
    module.calibrate(rows, tmp_path, 'test', min_students=2, max_skills=1,
                     num_fits=3, write_population=False)

    saved = json.loads((tmp_path / 'calibration_summary.json').read_text())
    assert saved['fit_settings'] == {
        'min_students': 2, 'max_skills': 1, 'pybkt_requested': True,
        'pybkt_num_fits_requested': 3, 'pybkt_num_fits_used': 3,
    }
