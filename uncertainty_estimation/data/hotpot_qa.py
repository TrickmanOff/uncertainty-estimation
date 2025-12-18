import json
import random

from uncertainty_estimation.data.common import DATA_DIRPATH


def normalize_str(s: str) -> str:
    s = s.lower()
    s = ' '.join(s.split())
    return s


class HotpotQADataset:
    DIRPATH = DATA_DIRPATH / 'hotpotqa'

    def __init__(self, split='dev'):
        assert split == 'dev'
        idxs = list(range(7405))
        random.Random(233).shuffle(idxs)

        with open(self.DIRPATH / f'{split}.json', 'r') as f:
            data = json.load(f)

        with open(self.DIRPATH / f'fewshots.json', 'r') as f:
            self.fewshots = json.load(f)

        self._data = [data[i] for i in idxs]

    def __getitem__(self, index: int) -> dict:
        return self._data[index]

    def __len__(self) -> int:
        return len(self._data)

    def get_question(self, index: int) -> str:
        sample = self[index]
        return sample['question']

    def is_answer_correct(self, index: int, answer: str) -> bool:
        sample = self[index]
        gt_answer = sample['answer']

        # TODO: check if some more sophisticated logic is required
        return normalize_str(gt_answer) == normalize_str(answer)
