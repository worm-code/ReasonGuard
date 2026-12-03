import json
import math
from pathlib import Path
import unittest

import torch

if __package__:
    from .teacher import EVIDENCE_SLOTS, OTHER_SLOTS, gspo_terms, sft_actions, sft_loss
    from .teacher_codec import Codec, reward_components
    from .teacher_model import log_distribution
else:
    from teacher import EVIDENCE_SLOTS, OTHER_SLOTS, gspo_terms, sft_actions, sft_loss
    from teacher_codec import Codec, reward_components
    from teacher_model import log_distribution


HERE = Path(__file__).resolve().parent


class TeacherMathTest(unittest.TestCase):
    def test_evidence_ablation_uses_identical_prefixes_for_different_gold_evidence(self):
        a = torch.tensor([[0,1,4,0,1,6,0]])
        b = torch.tensor([[0,1,2,0,1,3,0]])
        forced = sft_actions(a, True)
        self.assertTrue(torch.equal(forced, sft_actions(b,True)))
        self.assertTrue(torch.equal(forced[:,OTHER_SLOTS], a[:,OTHER_SLOTS]))
        self.assertTrue((forced[:,EVIDENCE_SLOTS] == 0).all().item())
        self.assertEqual(a[0,2].item(),4)
        self.assertIs(sft_actions(a, False),a)

    def test_sft_ablation_loss_excludes_both_evidence_slots_and_preserves_accumulation(self):
        raw = torch.linspace(-3.,2.,2*7*4).reshape(2,7,4)
        logp = raw.log_softmax(-1).detach().requires_grad_()
        targets = torch.tensor([[0,1,2,1,2,1,0],[1,0,1,0,2,2,1]])
        actions = sft_actions(targets,True)
        loss = sft_loss(logp[:1],actions[:1],2,True) + sft_loss(logp[1:],actions[1:],2,True)
        expected = -torch.stack([logp[i,j,targets[i,j]] for i in range(2) for j in OTHER_SLOTS]).mean()
        self.assertAlmostEqual(loss.item(),expected.item(),places=6)
        loss.backward()
        self.assertEqual(logp.grad[:,EVIDENCE_SLOTS,:].abs().sum().item(),0)
        self.assertEqual(torch.count_nonzero(logp.grad).item(),10)
        original = -logp.gather(-1, targets.unsqueeze(-1)).sum() / (7 * 2)
        self.assertEqual(sft_loss(logp,targets,2,False).item(),original.item())

    def test_rollout_probabilities_sum_to_one_only_over_valid_choices(self):
        raw = torch.tensor([[[2.0, 1.0, 4.0]]], requires_grad=True)
        mask = torch.tensor([[[True, True, False]]])
        logp = log_distribution(raw, mask, explore=True)
        probs = logp.exp().masked_fill(~mask,0)
        self.assertAlmostEqual(probs.sum().item(), 1.0, places=6)
        self.assertEqual(probs[..., -1].item(), 0.0)
        (-logp[...,0].mean()).backward()
        self.assertEqual(raw.grad[..., -1].item(),0.0)

    def test_ratio_is_geometric_mean_and_clip_depends_on_advantage_sign(self):
        probabilities = torch.tensor([[[0.6,0.4],[0.8,0.2]]]).repeat(2,1,1)
        logp = probabilities.log().requires_grad_()
        old = torch.full((2,2),math.log(0.4))
        loss, ratio, kl = gspo_terms(logp,logp.detach(),torch.ones_like(probabilities,dtype=torch.bool),
                                    torch.zeros((2,2),dtype=torch.long),old,torch.tensor([1.,-1.]),0.2,0.02)
        self.assertAlmostEqual(ratio[0].item(),math.sqrt(1.5*2),places=6)
        self.assertAlmostEqual(loss[0].item(),-1.2,places=6)
        self.assertAlmostEqual(loss[1].item(),math.sqrt(3),places=6)
        self.assertTrue(torch.all(kl == 0))

    def test_kl_penalty_is_positive_for_changed_conditionals(self):
        allowed = torch.tensor([[[True,True]]])
        logp = torch.tensor([[[.7,.3]]]).log()
        ref = torch.tensor([[[.5,.5]]]).log()
        loss, _, kl = gspo_terms(logp,ref,allowed,torch.tensor([[0]]),logp[:,:,:1].squeeze(-1),
                                torch.tensor([0.]),.2,.02)
        self.assertAlmostEqual(kl.item(),.7*math.log(1.4)+.3*math.log(.6),places=6)
        self.assertAlmostEqual(loss.item(),.02*kl.item(),places=7)


class GroundingTest(unittest.TestCase):
    def test_gold_codec_and_rewards_across_frozen_splits(self):
        codec = Codec(json.loads((HERE/"taxonomy.json").read_text(encoding="utf-8")))
        for filename in ("sft_160.jsonl","policy_32.jsonl","test.jsonl"):
            with (HERE/"data"/filename).open(encoding="utf-8") as handle:
                for row in map(json.loads,handle):
                    codes = codec.targets(row)
                    pred = codec.decode(row,codes)
                    self.assertEqual(pred,row["gold"])
                    self.assertEqual(reward_components(row,pred,codec.parents,codes),
                                     {"classification":1.0,"policy":1.0,"format":1.0})
                    incomplete = codec.decode(row,codes[:-1]+[1])
                    reward = reward_components(row,incomplete,codec.parents,codes)
                    self.assertEqual(reward["format"],0.0)
                    self.assertEqual(reward["classification"],1.0)


if __name__ == "__main__":
    unittest.main()
