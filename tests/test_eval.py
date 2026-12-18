from evals.run import extraction_mismatches


def test_marked_synonym_and_string_id_required():
    label = {"order_id": "0007", "request_type": "维修", "expected_solution": ["维修台灯", "修理台灯"]}
    actual = {"order_id": "0007", "request_type": "维修", "expected_solution": "修理台灯"}
    assert extraction_mismatches(label, actual) == []
    assert extraction_mismatches(label, {**actual, "order_id": 7}) == ["order_id"]
    assert extraction_mismatches(label, {**actual, "expected_solution": "退款"}) == ["expected_solution"]


def test_missing_key_differs_from_null():
    label = {"order_id": None, "request_type": None, "expected_solution": [None]}
    assert extraction_mismatches(label, {"order_id": None, "request_type": None}) == ["expected_solution"]
