import math

import pytest

from adaptive_router.hf_inference import entropy_from_probabilities, probabilities_from_log_scores


def test_log_scores_are_normalized_to_probabilities():
    probabilities = probabilities_from_log_scores([0.0, math.log(3.0)])
    assert probabilities == pytest.approx([0.25, 0.75])
    assert entropy_from_probabilities(probabilities) > 0.0

