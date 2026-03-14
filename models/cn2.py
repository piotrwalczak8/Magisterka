from Orange.classification import CN2Learner

def build_cn2_model(beam_width=10, min_coverage=100):
    """
    Tworzy i konfiguruje algorytm CN2
    """
    learner = CN2Learner()
    learner.beam_width = beam_width
    learner.min_coverage = min_coverage
    return learner
