"""Batch the model calls only. Each native update owns its unpadded waveform and state."""
from greenlet import greenlet, getcurrent
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from . import legacy
from zqbench.algorithms import make_batch

CAPACITY = 5
FORMAT = "vctk-native-members-v1"


def _single(batch, i):
    n = int(batch["lengths"][i])
    t = int(batch["target_lengths"][i])
    return dict(sources=batch["sources"][i:i+1, :n].clone(),
                targets=batch["targets"][i:i+1, :t].clone(),
                mask=batch["mask"][i:i+1, :n].clone(),
                lengths=batch["lengths"][i:i+1], target_lengths=batch["target_lengths"][i:i+1],
                texts=batch["texts"][i:i+1], records=batch["records"][i:i+1])


class _ReturnGradient(torch.autograd.Function):
    """Supply the computed per-item VJP at the input of the shared model."""
    @staticmethod
    def forward(ctx, wave, value, derivative):
        ctx.save_for_backward(derivative)
        return value

    @staticmethod
    def backward(ctx, scale):
        (derivative,) = ctx.saved_tensors
        return scale * derivative, None, None


def _submit(name, arm, waveform):
    # Cooperative rendezvous before PyTorch enters forward/backward. Each
    # adapter continues immediately after receiving its own differentiable loss.
    if arm != "decoder_ce" or not waveform.requires_grad:
        raise ValueError("Unexpected native closure")
    return getcurrent().parent.switch((name, waveform))


def _features(proxy, waves):
    # Same samples as the original center=True reflect STFT. Explicit slices
    # avoid the CUDA reflection_pad1d atomic backward. Keep independent peaks.
    x = torch.cat([F.pad(w[..., :480000], (0, max(0, 480000-w.shape[-1]))) for w in waves])
    r = proxy.mel.spectrogram.n_fft // 2
    centered = torch.cat((x[:, 1:r+1].flip(-1), x, x[:, -r-1:-1].flip(-1)), dim=-1)
    spec = proxy.mel(centered).clamp_min(1e-10).log10()
    spec = torch.maximum(spec, spec.amax(dim=(-2, -1), keepdim=True) - 8.)
    return ((spec + 4.) / 4.)[..., :3000]


class BatchedLegacy:
    def __init__(self, method, batch, bank, cfg):
        self.method = method
        self.size = len(batch["records"])
        if not 2 <= self.size <= CAPACITY:
            raise ValueError("Invalid model batch")
        self.members = [legacy.make_attack(method, _single(batch, i), bank, cfg)
                        for i in range(self.size)]
        self.arm = "full_encoder" if method == "full_frame" else "decoder_ce"
        self.inputs = {}
        for member in self.members:
            member.objectives.loss = _submit
        for name in legacy.PROXIES:
            # Each proxy frontend is owned by one native member. All targets
            # have already been prepared with the original frozen frontend.
            stft = self.members[0].objectives.proxies[name].mel.spectrogram
            if not stft.center or stft.pad_mode != "reflect" or stft.n_fft != 400:
                raise ValueError("Unexpected audio frontend")
            stft.center = False
            if self.arm == "full_encoder":
                proxies = [m.objectives.proxies[name] for m in self.members]
                if not all(p.valid_frames == 1500 for p in proxies):
                    raise ValueError("Full-frame objective requires all frames")
                self.inputs[name] = F.normalize(torch.cat([p.target for p in proxies]), dim=-1)
            else:
                tokens = [m.objectives.tokens[name] for m in self.members]
                ids = pad_sequence([t["decoder_input_ids"][0] for t in tokens], batch_first=True)
                self.inputs[name] = ids, [t["labels"][0] for t in tokens]

    @property
    def steps(self):
        values = {m.steps for m in self.members}
        if len(values) != 1:
            raise RuntimeError("Incomplete model batch")
        return values.pop()

    @property
    def counters(self):
        # Logical per-example calls, including each target setup.
        return {k: sum(m.counters[k] for m in self.members) for k in self.members[0].counters}

    def evaluate(self, name, waves, *, check_isolation=False):
        # Each audio gets its own peak and exact original frontend. A single
        # autograd traversal of the sum gives one independent VJP per input.
        leaves = [w.detach().requires_grad_(True) for w in waves]
        obj = self.members[0].objectives
        proxy = obj.proxies[name]
        features = _features(proxy, leaves)
        if self.arm == "full_encoder":
            hidden = proxy.encoder(features).last_hidden_state
            sim = (F.normalize(hidden, dim=-1) * self.inputs[name]).sum(-1)
            losses = (1 - sim.mean(dim=1)) * 1000.
        else:
            # Causal attention only, right padding cannot precede a real token.
            # Reduce over each item's own valid labels, including its EOS.
            ids, labels = self.inputs[name]
            logits = obj.models[name](input_features=features, decoder_input_ids=ids,
                                      use_cache=False, return_dict=True).logits
            losses = torch.stack([F.cross_entropy(logits[i, :y.numel()], y,
                                                   ignore_index=-100) * 1000.
                                  for i, y in enumerate(labels)])
        if check_isolation:
            for i, value in enumerate(losses):
                jac = torch.autograd.grad(value, leaves, retain_graph=True)
                if any(g.count_nonzero().item() for j,g in enumerate(jac) if j != i):
                    raise AssertionError("A loss depends on a different recording")
        gradients = torch.autograd.grad(losses.sum(), leaves)
        return losses.detach(), gradients

    def advance(self):
        jobs = [greenlet(m.advance) for m in self.members]
        try:
            requests = [job.switch() for job in jobs]
            while not all(j.dead for j in jobs):
                if any(j.dead for j in jobs) or len({r[0] for r in requests}) != 1:
                    raise RuntimeError("Native objective routes diverged")
                name = requests[0][0]
                waves = [r[1] for r in requests]
                for m in self.members:
                    m._record("objective_forward_started", name, arm=self.arm)
                values, grads = self.evaluate(name, waves)
                for m in self.members:
                    m._record("objective_backward_started", name, arm=self.arm)
                requests = [job.switch(_ReturnGradient.apply(w, value, grad))
                            for job, w, value, grad in zip(jobs, waves, values, grads, strict=True)]
        except FloatingPointError as exc:
            # Never publish a sibling's failure as the result of the entire batch.
            raise RuntimeError("Numerical failure in a batched update, review required") from exc
        return dict(phase=self.method + "_update", outer_complete=True, steps=self.steps,
                    batch_size=self.size, counters=self.counters, per_item=requests)

    def waveforms(self):
        return pad_sequence([m.waveforms()[0] for m in self.members], batch_first=True)

    def diagnostics(self):
        return [dict(m.diagnostics()[0], adapter_capacity=1, max_batch_size=CAPACITY,
                     model_batch_size=self.size, execution=FORMAT) for m in self.members]

    def state_dict(self):
        return dict(schema=FORMAT, method=self.method, steps=self.steps, counters=self.counters,
                    members=[m.state_dict() for m in self.members])

    def load_state_dict(self, state):
        if state["schema"] != FORMAT or state["method"] != self.method:
            raise ValueError("Incompatible model batch checkpoint")
        for m, saved in zip(self.members, state["members"], strict=True):
            m.load_state_dict(saved)
        if self.steps != state["steps"] or self.counters != state["counters"]:
            raise ValueError("Inconsistent checkpoint counts")


def make_attack(method, batch, bank, cfg):
    if len(batch["records"]) == 1:
        return legacy.make_attack(method, batch, bank, cfg)
    return BatchedLegacy(method, batch, bank, cfg)
