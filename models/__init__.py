"""The only model selection point: three independent network folders."""

MODEL_NAMES = ('single', 'fusion', 'patent')


def build_model(settings):
    settings = dict(settings)
    name = settings.pop('architecture')
    if name == 'single':
        from .single.model import SingleLightDetector
        return SingleLightDetector(**settings)
    if name == 'fusion':
        from .fusion.model import FusionBaselineDetector
        return FusionBaselineDetector(**settings)
    if name == 'patent':
        from .patent.model import PatentGuidedDetector
        return PatentGuidedDetector(**settings)
    raise ValueError(f'Unknown model {name}; choose {MODEL_NAMES}')
