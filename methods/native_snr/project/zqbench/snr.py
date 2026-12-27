"""Native per-utterance SNR constraint for the LibriSpeech transfer study."""
import torch

class SNRConstraint:
    """Project each unpadded perturbation to its own energy and pointwise limits.

    The fixed fallback supplies a direction on zero coordinates only if no
    positive radial scale can reach the requested energy.
    """
    def __init__(self, source, mask, levels, epsilon, fallback):
        self.source=source
        self.mask=mask
        self.levels=torch.as_tensor(levels,device=source.device,dtype=torch.float64)[:,None]
        self.cap=torch.minimum(torch.full_like(source,epsilon),1-source.abs())*mask
        self.fallback=fallback.sign().masked_fill(fallback==0,1.0)*mask
        self.signal=(source.double().square()*mask).sum(dim=1,keepdim=True)
        self.energy=self.signal*torch.pow(10.,-self.levels/10.)
        if self.energy.shape != (len(source),1) or not torch.isfinite(self.energy).all() or (self.energy<=0).any():
            raise ValueError('Need one finite positive energy per recording')
        if (self.energy>=self.cap.double().square().sum(-1,keepdim=True)).any():
            raise ValueError('Requested SNR is infeasible under the conservative peak bound')
        self.norm=self.energy.sqrt().float()
        self.max_gap=0.
        self.checks=0

    @torch.no_grad()
    def project(self, proposal):
        if proposal.shape != self.source.shape or not torch.isfinite(proposal).all():
            raise FloatingPointError('Nonfinite or malformed native SNR proposal')
        d=proposal*self.mask
        cap=self.cap
        # First try the radial solution. If clipped, solve the monotone
        # equation sum(min(lambda*abs(d),cap)**2) = energy by bracketing.
        denom=torch.linalg.vector_norm(d,dim=1,keepdim=True)
        direction=d/self._positive(denom)*self.norm
        v=torch.minimum(direction.abs(),cap)
        need=v.square().sum(-1,keepdim=True)<self.energy.float()*(1-1e-5)
        if need.any():
            nz=d!=0
            avail=(cap.square()*nz).sum(-1,keepdim=True)
            fill=avail<=self.energy.float()*(1+1e-6)
            # For sparse directions the optimum leaves every nonzero
            # coordinate at its bound and allocates the rest on the zeros.
            seed=torch.where(nz,cap*d.sign(),self.norm*self.fallback/
                             self.mask.sum(-1,keepdim=True).float().sqrt())
            direction=torch.where(fill,seed,direction)
            mag=direction.abs()
            lo=torch.zeros_like(self.norm)
            hi=torch.ones_like(lo)
            for _ in range(32):
                low=torch.minimum(hi*mag,cap).square().sum(-1,keepdim=True)<self.energy.float()
                if not low.any():
                    break
                hi=torch.where(low,hi*2,hi)
            for _ in range(23):
                mid=(lo+hi)*.5
                low=torch.minimum(mid*mag,cap).square().sum(-1,keepdim=True)<self.energy.float()
                lo,hi=torch.where(low,mid,lo),torch.where(low,hi,mid)
            v=torch.minimum((lo+hi)*.5*mag,cap)
        delta=v*direction.sign()
        wave=self.source+delta
        actual=wave-self.source
        snr=10*torch.log10(self.signal/actual.double().square().sum(-1,keepdim=True))
        gap=(snr-self.levels).abs().max().item()
        if not gap < 0.0004:
            raise FloatingPointError(f'Native SNR tolerance violated at generation: {gap} dB')
        self.max_gap=max(gap,self.max_gap)
        self.checks+=1
        return actual

    @staticmethod
    def _positive(x):
        return x.clamp_min(torch.finfo(x.dtype).tiny)
