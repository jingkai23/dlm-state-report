"""Two-position intervention from the counterfactual commitment experiment."""
import torch

MASK, EOS, PAD = 151669, 151645, 151643

class U0Stepper:
    def __init__(self, model, prompt, mask_id=MASK):
        self.model = model
        self.prompt = prompt
        self.mask_id = mask_id
        self.calls = 0
        self.attention = torch.ones((1, prompt.numel() + 256), device=prompt.device, dtype=torch.bool)

    @torch.inference_mode()
    def logits(self, canvas):
        if canvas.shape != (256,): raise RuntimeError(f"bad canvas shape: {tuple(canvas.shape)}")
        ids = torch.cat((self.prompt, canvas)).unsqueeze(0)
        out = self.model(input_ids=ids, attention_mask=self.attention)
        self.calls += 1
        return out.logits[0, self.prompt.numel():].float()

    @torch.inference_mode()
    def predictions(self, canvas):
        logits = self.logits(canvas)
        pos = torch.nonzero(canvas.eq(self.mask_id), as_tuple=False).flatten()
        if pos.numel() == 0: raise RuntimeError("no masked response positions")
        z = logits[pos]
        vals = z.argmax(-1)
        probs = torch.softmax(z, -1)
        conf = probs.gather(1, vals[:, None]).squeeze(1)
        vocab_ties = (z == z.max(-1, keepdim=True).values).sum(-1)
        return pos, vals, conf, vocab_ties

    @torch.inference_mode()
    def next_action(self, canvas):
        pos, vals, conf, vocab_ties = self.predictions(canvas)
        j = int(torch.topk(conf, k=1).indices[0])
        return int(pos[j]), int(vals[j]), pos, vals, conf, vocab_ties

    @torch.inference_mode()
    def finish(self, canvas):
        y = canvas.clone()
        n = 0
        while bool(y.eq(self.mask_id).any()):
            p, tok, _, _, _, _ = self.next_action(y)
            if tok == self.mask_id: raise RuntimeError("MASK predicted as committed token")
            y[p] = tok
            n += 1
            if n > 256: raise RuntimeError("decoder exceeded 256 remaining commits")
        return y, n


def fork_pair(stepper, canvas, a, b, tok_a, tok_b):
    """Return AB, BA and PAR states after two decisions; later picks are recomputed."""
    ab = canvas.clone(); ab[a] = tok_a
    p1, vals1, _, _ = stepper.predictions(ab)
    where_b = torch.nonzero(p1.eq(b), as_tuple=False).flatten()
    if where_b.numel() != 1: raise RuntimeError("B absent after A commit")
    tok_b_after_a = int(vals1[int(where_b[0])])
    ab[b] = tok_b_after_a

    ba = canvas.clone(); ba[b] = tok_b
    p2, vals2, _, _ = stepper.predictions(ba)
    where_a = torch.nonzero(p2.eq(a), as_tuple=False).flatten()
    if where_a.numel() != 1: raise RuntimeError("A absent after B commit")
    tok_a_after_b = int(vals2[int(where_a[0])])
    ba[a] = tok_a_after_b

    par = canvas.clone(); par[a] = tok_a; par[b] = tok_b
    if any(int(y[p]) == MASK for y in (ab, ba, par) for p in (a, b)):
        raise RuntimeError("fork failed to commit both positions")
    details = {"A_after_B": tok_a_after_b, "B_after_A": tok_b_after_a}
    return {"AB": ab, "BA": ba, "PAR": par}, details
