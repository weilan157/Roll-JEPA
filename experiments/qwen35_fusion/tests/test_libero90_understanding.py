from ..eval_libero90_understanding import score_condition
from ..schema import StructuredCondition


def _condition(*steps):
    return StructuredCondition.from_dict({"steps": list(steps)})


def test_score_condition_coarse_and_strict():
    expected = {
        "skills": ["pick", "place"],
        "step_terms": [["pudding"], ["pudding", "plate"]],
        "relations": ["none", "right_of"],
        "strict_terms": ["right"],
    }
    good = _condition(
        {"skill": "pick", "source": "chocolate pudding", "gripper": "close"},
        {
            "skill": "place", "source": "chocolate pudding", "target": "plate",
            "relation": "right_of", "gripper": "open",
        },
    )
    coarse, strict, failures = score_condition(good, expected)
    assert coarse and not strict
    assert any("strict qualifiers" in failure for failure in failures)

    # The checklist searches source/target text, so the strict qualifier must
    # appear in one of those fields.
    with_position = StructuredCondition.from_dict({
        "steps": [
            {"skill": "pick", "source": "chocolate pudding", "gripper": "close"},
            {
                "skill": "place", "source": "chocolate pudding right",
                "target": "plate", "relation": "right_of", "gripper": "open",
            },
        ]
    })
    coarse, strict, failures = score_condition(with_position, expected)
    assert coarse and strict and failures == []

    wrong_skill = _condition(
        {"skill": "place", "source": "chocolate pudding", "target": "plate",
         "relation": "right_of"},
    )
    coarse, strict, failures = score_condition(wrong_skill, expected)
    assert not coarse and not strict
    assert any("skills" in failure for failure in failures)


def test_score_condition_detects_extra_step_and_wrong_relation():
    expected = {
        "skills": ["close"],
        "step_terms": [["top drawer"]],
        "relations": ["none"],
        "strict_terms": [],
    }
    extra_open = _condition(
        {"skill": "open", "source": "top drawer of the cabinet"},
        {"skill": "close", "source": "top drawer of the cabinet"},
    )
    coarse, strict, failures = score_condition(extra_open, expected)
    assert not coarse and not strict
    assert any("skills" in failure for failure in failures)

    wrong_relation = _condition(
        {"skill": "close", "source": "top drawer"},
    )
    coarse, strict, _ = score_condition(wrong_relation, expected)
    assert coarse
    expected["relations"] = ["in"]
    coarse, strict, failures = score_condition(wrong_relation, expected)
    assert not coarse and not strict
    assert any("relations" in failure for failure in failures)
