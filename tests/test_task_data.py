from adaptive_router.task_data import MultipleChoiceSample, load_task_jsonl, save_task_jsonl


def test_multiple_choice_task_round_trip(tmp_path):
    sample = MultipleChoiceSample(
        sample_id="arc-1",
        split="test",
        question="Which option is correct?",
        choices={"A": "first", "B": "second"},
        gold_label="B",
        source="unit-test",
    )
    path = tmp_path / "tasks.jsonl"
    save_task_jsonl([sample], str(path))
    assert load_task_jsonl(str(path)) == [sample]

