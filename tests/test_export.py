import json

from deep_financial.evaluation.export import export_run, to_submission_answer


def test_pages_become_zero_based_page_index():
    answer = {
        "question": "Q?",
        "kind": "number",
        "value": 5,
        "references": [{"sha1": "abc", "page": 3}],
        "reasoning_summary": "because",
    }
    assert to_submission_answer(answer) == {
        "question_text": "Q?",
        "kind": "number",
        "value": 5,
        "references": [{"pdf_sha1": "abc", "page_index": 2}],
        "reasoning_process": "because",
    }


def test_export_run_writes_answers_wrapper(tmp_path):
    run = tmp_path / "r.json"
    run.write_text(
        json.dumps(
            {"answers": [{"question": "Q", "kind": "name", "value": "N/A", "references": []}]}
        )
    )
    out = tmp_path / "out.json"
    assert export_run(run, out) == 1
    assert json.loads(out.read_text())["answers"][0]["references"] == []
