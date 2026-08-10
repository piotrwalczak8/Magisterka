from Orange.classification import CN2Learner


def build_cn2_model(beam_width=10, min_covered_examples=100):
    learner = CN2Learner()

    learner.rule_finder.search_algorithm.beam_width = beam_width
    learner.rule_finder.general_validator.min_covered_examples = min_covered_examples

    return learner