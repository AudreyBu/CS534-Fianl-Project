from pathlib import Path

from scripts.run_matrix import make_jobs, normalize_models, read_config


ROOT = Path(__file__).resolve().parents[1]


def test_full_matrix_has_96_jobs_per_seed():
    config = read_config()
    jobs = make_jobs(
        config["models"], [123], ROOT / "data" / "splits",
        config["mask_run_order"],
    )
    assert len(jobs) == 96
    assert len({(job["model"], job["fold_id"], job["mask_level"])
                for job in jobs}) == 96


def test_single_model_single_seed_has_24_jobs():
    config = read_config()
    models = normalize_models(["unetplusplus_fusion"], config["models"])
    jobs = make_jobs(
        models, [456], ROOT / "data" / "splits", config["mask_run_order"]
    )
    assert len(jobs) == 24
    assert {job["seed"] for job in jobs} == {456}
