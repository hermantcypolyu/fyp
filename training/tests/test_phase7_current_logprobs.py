from __future__ import annotations

import unittest
from unittest import mock

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is required for the Phase 7 logprob test")
class TestPhase7CurrentLogprobs(unittest.TestCase):
    def test_restricted_logits_preserve_sampled_logprobs_and_gradients(self):
        try:
            from peft import LoraConfig, get_peft_model
            from transformers import Qwen2Config, Qwen2ForCausalLM
        except ImportError as exc:
            self.skipTest(f"Transformers and PEFT are required for the Phase 7 logprob test: {exc}")

        from scripts import run_optimizer_smoke

        torch.manual_seed(4)
        config = Qwen2Config(
            vocab_size=53,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
            use_cache=False,
            attention_dropout=0.0,
        )
        lora_config = LoraConfig(
            r=2,
            lora_alpha=4,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        reference_model = get_peft_model(Qwen2ForCausalLM(config), lora_config).eval()
        restricted_model = get_peft_model(Qwen2ForCausalLM(config), lora_config)
        restricted_model.load_state_dict(reference_model.state_dict())
        restricted_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        restricted_model.train()

        prompt_token_ids = (3, 5, 7, 9, 11)
        generation_token_ids = (13, 15, 17, 19)
        input_ids = torch.tensor([[*prompt_token_ids, *generation_token_ids]], dtype=torch.long)
        prompt_length = len(prompt_token_ids)
        generation_length = len(generation_token_ids)

        full_logits = reference_model(input_ids=input_ids, use_cache=False).logits[
            0,
            prompt_length - 1 : prompt_length + generation_length - 1,
            :,
        ]
        targets = input_ids[0, prompt_length : prompt_length + generation_length]
        expected = (
            torch.log_softmax(full_logits.float(), dim=-1)
            .gather(
                dim=-1,
                index=targets.unsqueeze(-1),
            )
            .squeeze(-1)
        )
        expected.sum().backward()

        with mock.patch.object(run_optimizer_smoke, "torch", torch, create=True):
            actual = run_optimizer_smoke.current_generation_log_probs(
                restricted_model,
                prompt_token_ids=prompt_token_ids,
                generation_token_ids=generation_token_ids,
                temperature=1.0,
                device=torch.device("cpu"),
            )
        actual.sum().backward()

        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        reference_gradients = {
            name: parameter.grad for name, parameter in reference_model.named_parameters() if parameter.grad is not None
        }
        restricted_gradients = {
            name: parameter.grad
            for name, parameter in restricted_model.named_parameters()
            if parameter.grad is not None
        }
        self.assertEqual(reference_gradients.keys(), restricted_gradients.keys())
        for name in reference_gradients:
            torch.testing.assert_close(
                restricted_gradients[name],
                reference_gradients[name],
                rtol=1e-5,
                atol=1e-6,
            )


if __name__ == "__main__":
    unittest.main()
