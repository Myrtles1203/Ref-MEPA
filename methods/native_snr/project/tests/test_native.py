from test_algorithms import ToyBank, batch, configuration
import unittest
import torch
from zqbench.algorithms import make_attack
from zqbench.snr import SNRConstraint

class AuditedBank(ToyBank):
    def __init__(self,b):
        self.data=b
        self.n=0
    def check(self,waves):
        d=waves.detach()-self.data["sources"]
        assert (d.abs()<=.0500001).all() and (waves.abs()<=1.).all()
        assert (waves[~self.data["mask"]]==0).all()
        gap=10*torch.log10(self.data["sources"].double().square().sum(1)/d.double().square().sum(1))
        assert abs(gap[0].item()-4)<.0004 and abs(gap[1].item()-20)<.0004
        self.n+=1
    def decode(self,name,waves,lengths):
        self.check(waves)
        return super().decode(name,waves,lengths)
    def encoder_loss(self,name,waves,targets,target_lengths):
        self.check(waves)
        return super().encoder_loss(name,waves,targets,target_lengths)
    def text_loss(self,name,waves,lengths,texts):
        self.check(waves)
        return super().text_loss(name,waves,lengths,texts)

class Tests(unittest.TestCase):
    def data(self):
        d=batch((220,138))
        d['sources'][:]=.04*d['mask']
        d['sources'][1,0]=.997
        for r,t in zip(d['records'],(4,20)):
            r['snr_target_db']=t
        c=configuration()
        c.pop('_profile_only')
        c['native_snr']={'profile_db':10}
        c['zq'].update(proxy_check_interval=1,sigma=.001,max_init_evaluations=2)
        return d,c
    def test_trajectory_and_resume(self):
        for method in ('utlsa','zq'):
            d,c=self.data()
            bank=AuditedBank(d)
            a=make_attack(method,d,bank,c)
            bank.check(a.waveforms())
            while not a.initialization_complete:
                a.advance()
                bank.check(a.waveforms())
            for _ in range(4):
                a.advance()
                bank.check(a.waveforms())
            restored=make_attack(method,d,bank,c,state=a.state_dict())
            for _ in range(8):
                a.advance()
                restored.advance()
                bank.check(a.waveforms())
                torch.testing.assert_close(restored.waveforms(),a.waveforms(),rtol=0,atol=0)
                self.assertEqual(restored.counters,a.counters)
            self.assertEqual(a.counters['victim_queries'],0)
            self.assertEqual(a.counters['gradient_evaluations'],a.steps*len(a.ids)*(3 if method=='utlsa' else 6))
            self.assertGreater(bank.n,20)
            d['records'][0]['snr_target_db']=7
            with self.assertRaises(ValueError):make_attack(method,d,bank,c,state=a.state_dict())
    def test_reject_infeasible(self):
        x=torch.ones((2,5))*.8
        with self.assertRaises(ValueError):SNRConstraint(x,x!=0,[4,20],.05,x)
    def test_sparse_zero_clipped_and_padding(self):
        d,c=self.data()
        x=d['sources']
        bank=AuditedBank(d)
        p=SNRConstraint(x,d['mask'],[4,20],.05,torch.ones_like(x))
        z=torch.zeros_like(x)
        for k in (0,2,30,99,220):
            z[:,:k]=.3
            bank.check(x+p.project(z))
