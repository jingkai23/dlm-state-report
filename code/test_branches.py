"""CPU fixture for the intervention logic. No language model or dataset is needed."""
from types import SimpleNamespace
import torch
from branches import MASK, U0Stepper, fork_pair


def fixture(input_ids, attention_mask):
    assert attention_mask.shape == input_ids.shape
    scores = torch.zeros(1, input_ids.size(1), 10)
    # The last two positions represent A and B. A previous decision can change
    # the token selected at the other position. The initial choice is A.
    scores[0, -2, 2 if input_ids[0, -1] == MASK else 3] = 6
    scores[0, -1, 4 if input_ids[0, -2] == MASK else 5] = 4
    return SimpleNamespace(logits=scores)


x = torch.zeros(256, dtype=torch.long)
x[-2:] = MASK
stepper = U0Stepper(fixture, torch.tensor([1]))
a, ta, positions, values, *_ = stepper.next_action(x)
b, tb = int(positions[1]), int(values[1])
arms, details = fork_pair(stepper, x, a, b, ta, tb)
assert details == {"A_after_B": 3, "B_after_A": 5}
assert {k: v[-2:].tolist() for k, v in arms.items()} == {
    "AB": [2, 5], "BA": [3, 4], "PAR": [2, 4]
}
native, steps = stepper.finish(x)
assert steps == 2 and native.equal(arms["AB"]) and x.eq(MASK).sum() == 2
print("PASS  recomputed second action, parallel baseline and independent states")
