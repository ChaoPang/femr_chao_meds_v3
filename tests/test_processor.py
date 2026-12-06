import datetime
from types import SimpleNamespace

import meds

from ora.models.processor import BatchCreator
from ora.models.tokenizer import HierarchicalTokenizer


class _StubTokenizer(HierarchicalTokenizer):
    """One token per event, no ontology or vocabulary needed."""

    def __init__(self):
        pass

    def start_subject(self):
        pass

    def get_feature_codes(self, event):
        return [0], [1.0]

    def get_time_data(self, age, delta):
        return [0.0, 0.0, 0.0, 0.0]


def test_first_token_is_anchored_to_birth():
    """Regression: the first (demographics) token took its age and timestamp from the
    subject's last event, which leaks the end of the record into position 0."""
    birth = datetime.datetime(2000, 1, 1)
    subject = SimpleNamespace(
        subject_id=1,
        events=[
            SimpleNamespace(time=birth, code=meds.birth_code),
            SimpleNamespace(time=datetime.datetime(2010, 1, 1), code="A", table="condition"),
            SimpleNamespace(time=datetime.datetime(2020, 1, 1), code="B", table="condition"),
        ],
    )

    creator = BatchCreator(_StubTokenizer())
    creator.start_batch()
    creator.add_subject(subject)

    assert len(creator.ages) == 3
    assert creator.ages[0] == 0.0
    assert creator.timestamps[0] == birth.replace(tzinfo=datetime.timezone.utc).timestamp()
