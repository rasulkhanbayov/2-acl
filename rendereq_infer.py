#!/usr/bin/env python3
"""
rendereq_infer.py
=================
Phase-2 inference harness for the Render-Equivalence paper.

Reads a RENDEQ manifest.jsonl, strips the answer key (model-view only), sends each
(image, question) pair to a VLM via vLLM, parses the answer, and writes a JSONL log
suitable for Phase-3 baselines and Phase-5 E1 scoring.

Label-free discipline (enforced here):
  The `answer` field in manifest.jsonl is NEVER loaded during inference.
  It is loaded ONLY by the offline scorer (score_predictions.py).
  This is the structural guarantee that REA/RM remain label-free.

Usage:
    # 20-item probe on one model (gate: parse-success >= 95%)
    python rendereq_infer.py \\
        --manifest data/rendeq_v4/manifest.jsonl \\
        --img-dir  data/rendeq_v4/images \\
        --model    Qwen/Qwen2.5-VL-7B-Instruct \\
        --out      results/probe_qwen7b.jsonl \\
        --n        20

    # Full run, 3 seeds
    python rendereq_infer.py \\
        --manifest data/rendeq_v4/manifest.jsonl \\
        --img-dir  data/rendeq_v4/images \\
        --model    Qwen/Qwen2.5-VL-7B-Instruct \\
        --out      results/qwen7b_seed0.jsonl \\
        --seed     0
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Prompt templates — one per question type.
# Every template forces a single machine-parseable "Answer: ..." line.
# Parsing ambiguity silently inflates RFR; the contract is fixed here.
# ---------------------------------------------------------------------------

PROMPT_TEMPLATES: Dict[str, str] = {
    "value_read": (
        "Look at the chart carefully.\n"
        "{question}\n\n"
        "Respond with exactly one line in this format:\n"
        "Answer: <number>\n"
        "Give only the number, no units, no explanation."
    ),
    "comparison": (
        "Look at the chart carefully.\n"
        "{question}\n\n"
        "Respond with exactly one line in this format:\n"
        "Answer: <label>\n"
        "Give only the label that is larger, exactly as it appears in the chart."
    ),
    "extremum": (
        "Look at the chart carefully.\n"
        "{question}\n\n"
        "Respond with exactly one line in this format:\n"
        "Answer: <label>\n"
        "Give only the label (category or series name), exactly as it appears in the chart."
    ),
    "trend_sign": (
        "Look at the chart carefully.\n"
        "{question}\n\n"
        "Respond with exactly one line in this format:\n"
        "Answer: increasing\n"
        "or\n"
        "Answer: decreasing\n"
        "Give only one of those two words, nothing else."
    ),
    "arithmetic": (
        "Look at the chart carefully.\n"
        "{question}\n\n"
        "Respond with exactly one line in this format:\n"
        "Answer: <number>\n"
        "Give only the number, no units, no explanation."
    ),
}

UNPARSEABLE = "__UNPARSEABLE__"

# ---------------------------------------------------------------------------
# Answer parser
# ---------------------------------------------------------------------------

_ANSWER_RE = re.compile(r"(?i)answer\s*:\s*(.+)")
_NUMERIC_RE = re.compile(r"^-?[\d,]+\.?\d*$")


def parse_answer(raw: str, answer_type: str) -> str:
    """Extract the answer from raw model output.

    Returns the parsed value as a string, or UNPARSEABLE.
    Handles two output styles:
      - Formatted: "Answer: <value>" anywhere in the output (required by prompt)
      - Bare: model outputs just the value with no prefix (Qwen2.5-VL chat mode)
    Never raises; never silently drops — UNPARSEABLE is always logged.
    """
    text = raw.strip()
    if not text:
        return UNPARSEABLE

    # 1. Look for "Answer: ..." line (case-insensitive); prefer last occurrence
    for line in reversed(text.splitlines()):
        m = _ANSWER_RE.search(line.strip())
        if m:
            val = m.group(1).strip()
            if not val:
                continue
            if answer_type == "numeric":
                clean = val.replace(",", "").replace(" ", "")
                try:
                    float(clean)
                    return clean
                except ValueError:
                    return UNPARSEABLE
            else:
                return val

    # 2. Bare-answer fallback: accept if the full output is a single short token/phrase
    #    (model answered without the "Answer:" prefix — common in chat-tuned models)
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) == 1:
        val = lines[0]
        if answer_type == "numeric":
            clean = val.replace(",", "").replace(" ", "")
            try:
                float(clean)
                return clean
            except ValueError:
                pass
        else:
            # Categorical bare answer: accept if it's a single label-like token
            # (no sentence structure — no period, comma-separated list, etc.)
            # Strip trailing parenthetical coordinates like "(x=26.6)" that some
            # models append to scatter-plot point labels — these inflate word count
            # but the bare label before the parenthetical is the actual answer.
            check_val = re.sub(r"\s*\([^)]*\)\s*$", "", val).strip()
            if len(check_val.split()) <= 6 and "." not in check_val and check_val:
                return check_val

    return UNPARSEABLE


# ---------------------------------------------------------------------------
# Model-view manifest loader — structurally excludes the answer field
# ---------------------------------------------------------------------------

def load_model_view(manifest_path: str, n: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load manifest records with the `answer` field removed.

    This is the structural guarantee that the inference harness never sees
    ground truth. The answer key is only loaded by the offline scorer.
    """
    records = []
    with open(manifest_path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if n is not None and i >= n:
                break
            rec = json.loads(line)
            rec.pop("answer", None)          # structural removal — never pass to model
            records.append(rec)
    return records


# ---------------------------------------------------------------------------
# Image loader
# ---------------------------------------------------------------------------

def load_image_pil(path: str):
    from PIL import Image
    return Image.open(path).convert("RGB")


def load_image_b64(path: str) -> str:
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode()


# ---------------------------------------------------------------------------
# Inference engine — HF transformers (primary) with vLLM as optional fast path.
#
# vLLM is preferred for the full run (batch throughput), but requires a
# compatible torch/CUDA combination. If vLLM is unavailable or fails to
# initialise, the harness falls back to HF transformers automatically.
# For the 20-item probe the HF path is fast enough.
# ---------------------------------------------------------------------------

_HF_CACHE_DIR = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")


class _HFEngine:
    """HuggingFace transformers inference engine for vision-language models."""

    def __init__(self, model_id: str, load_in_4bit: bool = False):
        import torch
        from transformers import AutoProcessor, AutoModelForCausalLM, Qwen2_5_VLForConditionalGeneration

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_id = model_id
        # Extra chat-template arguments for the generic path (2026-12-04, red-flag m4). EXAONE 4.5 thinks by
        # default; enable_thinking=False selects its non-reasoning mode, matching the one-line answer protocol.
        # Empty for every other model, so earlier runs are unchanged. Override with RENDEREQ_CHAT_KWARGS='{...}'.
        if os.environ.get("RENDEREQ_CHAT_KWARGS"):
            self.chat_template_kwargs = json.loads(os.environ["RENDEREQ_CHAT_KWARGS"])
        else:
            self.chat_template_kwargs = {"enable_thinking": False} if "EXAONE" in model_id else {}
        if self.chat_template_kwargs:
            print(f"[engine] chat template kwargs: {self.chat_template_kwargs}")
        quant_note = " [4-bit]" if load_in_4bit else ""
        print(f"[engine] loading {model_id} via HF transformers on {self.device}{quant_note} ...")

        quant_kwargs = {}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            quant_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )

        self.processor = AutoProcessor.from_pretrained(
            model_id, trust_remote_code=True,
            cache_dir=_HF_CACHE_DIR,
        )

        # Use model-specific class where known; fall back to AutoModelForCausalLM
        self.is_internvl = "InternVL" in model_id
        # Any model outside the Qwen2/2.5-VL and InternVL2 families takes the generic
        # image-text-to-text path (processor chat template, no qwen_vl_utils resizing).
        self.is_generic_vlm = not self.is_internvl and not ("Qwen2.5-VL" in model_id or "Qwen2-VL" in model_id)
        if "Qwen2.5-VL" in model_id or "Qwen2-VL" in model_id:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
                cache_dir=_HF_CACHE_DIR,
                **quant_kwargs,
            )
        elif self.is_internvl:
            from transformers import AutoModel, AutoTokenizer
            from transformers.modeling_utils import PreTrainedModel
            from transformers.generation.utils import GenerationMixin
            # AutoProcessor resolves to a CLIPImageProcessor for InternVL2 (image-only;
            # no convert_tokens_to_ids). Text tokenization needs the actual tokenizer.
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_id, trust_remote_code=True, cache_dir=_HF_CACHE_DIR,
            )
            # InternVL2's dynamic module classes are incompatible with transformers 5.x:
            # 1. InternVLChatModel doesn't set all_tied_weights_keys in __init__
            # 2. InternLM2ForCausalLM doesn't inherit GenerationMixin (removed in 5.x)
            # Fix 1: patch _move_missing_keys_from_meta_to_device to guard the attribute.
            # With 4-bit quantization, transformers also reads all_tied_weights_keys
            # earlier, in get_keys_to_not_convert() during preprocess_model() — before
            # _move_missing_keys_from_meta_to_device ever runs — so that needs the same guard.
            # Fix 2: applied post-load by adding GenerationMixin to InternLM2's class
            _orig_move = PreTrainedModel._move_missing_keys_from_meta_to_device
            def _safe_move(self_model, missing_keys, device_map, device_mesh=None, hf_quantizer=None):
                if not hasattr(self_model, "all_tied_weights_keys"):
                    self_model.all_tied_weights_keys = {}
                return _orig_move(self_model, missing_keys, device_map, device_mesh, hf_quantizer)
            PreTrainedModel._move_missing_keys_from_meta_to_device = _safe_move

            _orig_get_keys_to_not_convert = None
            if load_in_4bit:
                import transformers.quantizers.base as _quant_base
                _orig_get_keys_to_not_convert = _quant_base.get_keys_to_not_convert
                def _safe_get_keys_to_not_convert(model_arg):
                    if not hasattr(model_arg, "all_tied_weights_keys"):
                        model_arg.all_tied_weights_keys = {}
                    return _orig_get_keys_to_not_convert(model_arg)
                _quant_base.get_keys_to_not_convert = _safe_get_keys_to_not_convert
            try:
                if load_in_4bit:
                    self.model = AutoModel.from_pretrained(
                        model_id,
                        torch_dtype=torch.bfloat16,
                        trust_remote_code=True,
                        cache_dir=_HF_CACHE_DIR,
                        device_map="auto",
                        **quant_kwargs,
                    )
                else:
                    self.model = AutoModel.from_pretrained(
                        model_id,
                        torch_dtype=torch.bfloat16,
                        trust_remote_code=True,
                        cache_dir=_HF_CACHE_DIR,
                    ).to(self.device)
            finally:
                PreTrainedModel._move_missing_keys_from_meta_to_device = _orig_move
                if _orig_get_keys_to_not_convert is not None:
                    _quant_base.get_keys_to_not_convert = _orig_get_keys_to_not_convert
            # Reinitialize non-persistent rotary embedding buffers.
            # transformers 5.x uses meta-tensor init: model.__init__ runs on meta device,
            # then weights are loaded. Non-persistent buffers (inv_freq, cos_cached,
            # sin_cached) are excluded from state_dict and never restored, leaving
            # garbage from the meta allocation. Force-recompute them post-load.
            device = next(self.model.parameters()).device
            for module in self.model.modules():
                cls_name = type(module).__name__
                if "RotaryEmbedding" in cls_name and hasattr(module, "_set_cos_sin_cache"):
                    inv_freq = 1.0 / (
                        module.base ** (
                            torch.arange(0, module.dim, 2, dtype=torch.float32, device=device)
                            / module.dim
                        )
                    )
                    module.register_buffer("inv_freq", inv_freq, persistent=False)
                    module._set_cos_sin_cache(
                        seq_len=module.max_position_embeddings,
                        device=device,
                        dtype=torch.bfloat16,
                    )
            # Patch InternLM2ForCausalLM for transformers >=5.0 compatibility:
            # 1. Add GenerationMixin (generate() was removed from PreTrainedModel in 5.0)
            # 2. Add generation_config attribute (normally set by PreTrainedModel.__init__)
            # 3. DynamicCache lost its old tuple-subscript API in 5.x; InternLM2 uses
            #    past_key_values[layer_idx][0/1] for key/value tensors. Add __getitem__
            #    to DynamicCache that returns (layer.keys, layer.values) for that layer.
            #    Without this, decode steps past the first crash or silently corrupt the
            #    KV cache (subscripting falls through to something that duplicates the
            #    sequence instead of raising, producing garbled attention shapes).
            from transformers import GenerationConfig
            from transformers.cache_utils import DynamicCache
            if not hasattr(DynamicCache, "__getitem__"):
                def _cache_getitem(self_cache, layer_idx):
                    layer = self_cache.layers[layer_idx]
                    return (layer.keys, layer.values)
                DynamicCache.__getitem__ = _cache_getitem
            lm = getattr(self.model, "language_model", None)
            if lm is not None and not isinstance(lm, GenerationMixin):
                lm.__class__ = type(
                    lm.__class__.__name__,
                    (lm.__class__, GenerationMixin),
                    {},
                )
            if lm is not None and not hasattr(lm, "generation_config"):
                lm.generation_config = GenerationConfig()
            # Patch InternLM2ForCausalLM.prepare_inputs_for_generation for transformers 5.x:
            # transformers 5.x passes an empty DynamicCache on the first step (not None).
            # InternLM2's prepare_inputs_for_generation checks `if past_key_values is not None`
            # using the old tuple-index API. Fix applied in modeling_internlm2.py (Cache-aware
            # past_length extraction + position_ids slicing for decode steps).
            from transformers.cache_utils import DynamicCache
            if lm is not None:
                _orig_prep = lm.__class__.prepare_inputs_for_generation
                # Must name inputs_embeds explicitly so inspect.signature reveals it to
                # transformers 5.x GenerationMixin.generate() inputs_embeds support check.
                def _safe_prep(self_lm, input_ids, past_key_values=None,
                               inputs_embeds=None, attention_mask=None, **kwargs):
                    if isinstance(past_key_values, DynamicCache):
                        initialized = (len(past_key_values.layers) > 0
                                       and past_key_values.layers[0].is_initialized)
                        if not initialized:
                            past_key_values = None
                    # Drop inputs_embeds on decode steps: model_kwargs keeps the original
                    # fused visual+text embeddings but we must use input_ids for decode.
                    if past_key_values is not None:
                        inputs_embeds = None
                    # transformers 5.x's _update_model_kwargs_for_generation extends
                    # position_ids by appending across steps, but the vendor's own
                    # position_ids-slicing branch (see modeling_internlm2.py) only fires
                    # when position_ids is None on entry — on decode steps it is already
                    # populated (full length) in kwargs and passes straight through, so
                    # RoPE broadcasts the new-token query against the full cached position
                    # range. The vendor slices input_ids down to
                    # `input_ids.shape[1] - past_length` (or 1) inside _orig_prep; mirror
                    # that same arithmetic here for position_ids, from attention_mask/
                    # past_key_values directly rather than trusting input_ids' length,
                    # since input_ids has not been sliced yet at this point.
                    position_ids = kwargs.get("position_ids")
                    if position_ids is not None and past_key_values is not None:
                        past_length = past_key_values[0][0].shape[2]
                        new_len = max(input_ids.shape[1] - past_length, 1)
                        if position_ids.shape[1] != new_len:
                            kwargs["position_ids"] = position_ids[:, -new_len:]
                    return _orig_prep(self_lm, input_ids, past_key_values=past_key_values,
                                      inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                                      **kwargs)
                lm.__class__.prepare_inputs_for_generation = _safe_prep
        else:
            try:
                from transformers import AutoModelForImageTextToText
                loader = AutoModelForImageTextToText
            except ImportError:
                loader = AutoModelForCausalLM
            self.model = loader.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
                cache_dir=_HF_CACHE_DIR,
                **quant_kwargs,
            )
        self.model.eval()
        print(f"[engine] model loaded.")

    def _generic_inputs(self, text: str, image):
        """Chat-template inputs for a generic HF image-text-to-text model."""
        import torch
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": text},
        ]}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt", **self.chat_template_kwargs,
        )
        device = next(self.model.parameters()).device
        return inputs.to(device, dtype=torch.bfloat16)

    def _record_tokens(self, tokenizer, ids, lps):
        """Keep per-token log-probs of the last generation (adversarial audit A2, 2026-11-29).
        Read by run_batch when run_inference(..., save_token_logprobs=True)."""
        special = set(getattr(tokenizer, "all_special_ids", []) or [])
        ids = [int(i) for i in ids][:len(lps)]
        self.last_token_info = {"lps": [float(x) for x in lps],
                                "toks": [tokenizer.decode([i]) for i in ids],
                                "special": [i in special for i in ids]}

    def generate_one(self, text: str, image_path: str,
                     temperature: float, max_new_tokens: int) -> Tuple[str, Optional[float]]:
        import torch
        image = load_image_pil(image_path)
        self.last_token_info = None

        if self.is_internvl:
            import importlib
            import torchvision.transforms as T
            from torchvision.transforms.functional import InterpolationMode

            IMAGENET_MEAN = (0.485, 0.456, 0.406)
            IMAGENET_STD  = (0.229, 0.224, 0.225)
            transform = T.Compose([
                T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
            device = next(self.model.parameters()).device
            pixel_values = transform(image).unsqueeze(0).to(device, dtype=torch.bfloat16)

            # Build prompt directly (same logic as model.chat) to control generation.
            conv_mod = importlib.import_module(
                "transformers_modules.OpenGVLab.InternVL2_hyphen_8B"
                ".6fb9ad6924f69424e57fab2ab061d707688f0296.conversation"
            )
            get_conv_template = conv_mod.get_conv_template
            template = get_conv_template(self.model.template)
            template.system_message = self.model.system_message
            eos_token_id = self.tokenizer.convert_tokens_to_ids(template.sep.strip())
            self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")

            question = f"<image>\n{text}"
            template.append_message(template.roles[0], question)
            template.append_message(template.roles[1], None)
            query = template.get_prompt()
            image_tokens = "<img>" + "<IMG_CONTEXT>" * self.model.num_image_token + "</img>"
            query = query.replace("<image>", image_tokens, 1)

            model_inputs = self.tokenizer(query, return_tensors="pt")
            input_ids = model_inputs["input_ids"].to(device)
            attn_mask = model_inputs["attention_mask"].to(device)

            # Call model.generate() directly to get scores for B1 logprob.
            gen_out = self.model.generate(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0),
                temperature=temperature if temperature > 0 else None,
                eos_token_id=eos_token_id,
                output_scores=True,
                return_dict_in_generate=True,
            )
            # InternVLChatModel.generate() calls language_model.generate(inputs_embeds=...)
            # so transformers 5.x sequences = new tokens only (no input prefix).
            new_token_ids = gen_out.sequences[0]
            response = self.tokenizer.decode(new_token_ids, skip_special_tokens=True).strip()
            # Trim at eos separator if present
            sep = template.sep.strip()
            if sep in response:
                response = response.split(sep)[0].strip()

            # Compute mean token logprob from scores (each score is logits over vocab)
            lp = None
            if gen_out.scores:
                import torch.nn.functional as F
                scores_list = gen_out.scores  # tuple of [1, vocab] tensors, one per new token
                new_ids = gen_out.sequences[0]  # new tokens only when inputs_embeds was used
                log_probs = []
                for step_idx, step_scores in enumerate(scores_list):
                    if step_idx >= len(new_ids):
                        break
                    tok_id = new_ids[step_idx].item()
                    lp_step = F.log_softmax(step_scores[0], dim=-1)[tok_id].item()
                    log_probs.append(lp_step)
                if log_probs:
                    lp = sum(log_probs) / len(log_probs)
                    self._record_tokens(self.tokenizer, new_ids.tolist(), log_probs)

            return response, lp

        if self.is_generic_vlm:
            inputs = self._generic_inputs(text, image)
            gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                              output_scores=True, return_dict_in_generate=True)
            if temperature > 0:
                gen_kwargs["temperature"] = temperature
            with torch.no_grad():
                out = self.model.generate(**inputs, **gen_kwargs)
            input_len = inputs["input_ids"].shape[1]
            generated_ids = out.sequences[0][input_len:]
            raw = self.processor.decode(generated_ids, skip_special_tokens=True)
            lp = None
            if out.scores:
                import torch.nn.functional as F
                token_lps = [F.log_softmax(sc[0].float(), dim=-1)[tid].item()
                             for sc, tid in zip(out.scores, generated_ids.tolist())]
                lp = float(sum(token_lps) / len(token_lps)) if token_lps else None
                if token_lps:
                    self._record_tokens(self.processor.tokenizer, generated_ids.tolist(), token_lps)
            return raw, lp

        # Build chat-format messages for Qwen2.5-VL
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": text},
                ],
            }
        ]

        # Use apply_chat_template if available, otherwise fall back to direct text
        try:
            from qwen_vl_utils import process_vision_info
            prompt_text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[prompt_text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
        except Exception:
            # Generic processor path
            inputs = self.processor(
                text=text, images=image, return_tensors="pt", padding=True
            ).to(self.device)

        do_sample = temperature > 0
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            output_scores=True,
            return_dict_in_generate=True,
        )
        if do_sample:
            gen_kwargs["temperature"] = temperature

        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_kwargs)

        # Decode only newly generated tokens
        input_len = inputs["input_ids"].shape[1]
        generated_ids = out.sequences[0][input_len:]
        raw = self.processor.decode(generated_ids, skip_special_tokens=True)

        # Mean token log-probability (token-prob baseline signal)
        lp = None
        if out.scores:
            import torch.nn.functional as F
            token_lps = []
            for step_idx, (score, tok_id) in enumerate(
                zip(out.scores, generated_ids.tolist())
            ):
                log_probs = F.log_softmax(score[0], dim=-1)
                token_lps.append(log_probs[tok_id].item())
            lp = float(sum(token_lps) / len(token_lps)) if token_lps else None
            if token_lps:
                self._record_tokens(self.processor.tokenizer, generated_ids.tolist(), token_lps)

        return raw, lp

    def _first_step_log_probs(self, text: str, image_path: str):
        """Shared helper for generate_first_token_prob and
        generate_first_token_logprobs: one forward pass (max_new_tokens=1,
        output_scores=True, no sampling), returning (log_probs over the full
        vocab, tokenizer) for the position right after the prompt. Both
        backend branches (InternVL, Qwen/generic HF) build their own
        prompt/image inputs exactly as generate_one() does, but only take one
        generation step instead of a full completion -- factored out here so
        the P(True) baseline (candidate-restricted) and the token-level
        aggregation proxy (full-vocab argmax) don't duplicate this branching
        a third time."""
        import torch
        import torch.nn.functional as F
        image = load_image_pil(image_path)

        if self.is_internvl:
            import importlib
            import torchvision.transforms as T
            from torchvision.transforms.functional import InterpolationMode

            IMAGENET_MEAN = (0.485, 0.456, 0.406)
            IMAGENET_STD  = (0.229, 0.224, 0.225)
            transform = T.Compose([
                T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ])
            device = next(self.model.parameters()).device
            pixel_values = transform(image).unsqueeze(0).to(device, dtype=torch.bfloat16)

            conv_mod = importlib.import_module(
                "transformers_modules.OpenGVLab.InternVL2_hyphen_8B"
                ".6fb9ad6924f69424e57fab2ab061d707688f0296.conversation"
            )
            get_conv_template = conv_mod.get_conv_template
            template = get_conv_template(self.model.template)
            template.system_message = self.model.system_message
            self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")

            question = f"<image>\n{text}"
            template.append_message(template.roles[0], question)
            template.append_message(template.roles[1], None)
            query = template.get_prompt()
            image_tokens = "<img>" + "<IMG_CONTEXT>" * self.model.num_image_token + "</img>"
            query = query.replace("<image>", image_tokens, 1)

            model_inputs = self.tokenizer(query, return_tensors="pt")
            input_ids = model_inputs["input_ids"].to(device)
            attn_mask = model_inputs["attention_mask"].to(device)

            with torch.no_grad():
                # InternVLChatModel doesn't expose a plain forward(logits=...)
                # call site that's simpler than generate() with max_new_tokens=1
                # and output_scores -- reuse that path for one step only.
                gen_out = self.model.generate(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=1,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
            step_logits = gen_out.scores[0][0]  # [vocab]
            tok = self.tokenizer
        elif self.is_generic_vlm:
            inputs = self._generic_inputs(text, image)
            with torch.no_grad():
                out = self.model.generate(
                    **inputs, max_new_tokens=1, do_sample=False,
                    output_scores=True, return_dict_in_generate=True,
                )
            step_logits = out.scores[0][0].float()  # [vocab]
            tok = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor
        else:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": text},
                    ],
                }
            ]
            try:
                from qwen_vl_utils import process_vision_info
                prompt_text = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = self.processor(
                    text=[prompt_text], images=image_inputs, videos=video_inputs,
                    padding=True, return_tensors="pt",
                ).to(self.device)
            except Exception:
                inputs = self.processor(
                    text=text, images=image, return_tensors="pt", padding=True
                ).to(self.device)

            with torch.no_grad():
                out = self.model.generate(
                    **inputs, max_new_tokens=1, do_sample=False,
                    output_scores=True, return_dict_in_generate=True,
                )
            step_logits = out.scores[0][0]  # [vocab]
            tok = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor

        return F.log_softmax(step_logits, dim=-1), tok

    def generate_first_token_prob(self, text: str, image_path: str,
                                  candidates: List[str]) -> Dict[str, float]:
        """P(True)-style baseline (Kadavath et al. 2022, rebuttal Experiment 4 /
        ARR review 36pC's ask for this baseline): the softmax probability mass on
        each of `candidates`' first token at the position right after the
        prompt, normalized over just those candidates. This is the real
        quantity the P(True) baseline needs -- generate_one() only returns a
        mean logprob over whatever text was actually generated, which is not
        the same thing as the probability the model assigns to a specific
        candidate ("Yes") at the very next position, so this could not be
        built as a thin wrapper around it.

        Returns {candidate: probability}, normalized to sum to 1 over the
        given candidates (i.e. P(candidate | one of these candidates), not
        the raw unnormalized softmax mass, since candidates may tokenize to
        more than one token and different candidates can have different
        token-count length -- normalizing over first-token mass only is the
        standard simplification for a "Yes"/"No" forced-choice score and is
        what every P(True) implementation in practice actually reports."""
        log_probs, tok = self._first_step_log_probs(text, image_path)
        cand_logprobs = {}
        for cand in candidates:
            # Encode without special tokens; take the first sub-token as the
            # candidate's representative token, the standard approximation
            # for single-word Yes/No-style candidates.
            ids = tok.encode(cand, add_special_tokens=False)
            if not ids:
                cand_logprobs[cand] = float("-inf")
                continue
            cand_logprobs[cand] = log_probs[ids[0]].item()

        # Normalize over just the candidates (softmax restricted to this set).
        import math
        max_lp = max(cand_logprobs.values())
        exp_vals = {c: math.exp(lp - max_lp) for c, lp in cand_logprobs.items()}
        total = sum(exp_vals.values())
        return {c: (v / total if total > 0 else 0.0) for c, v in exp_vals.items()}

    def generate_token_agg(self, text: str, image_paths: List[str], max_new_tokens: int = 64):
        """Token-level aggregation over views (red-flag m3, 2026-12-04), as TTAug in Kaya et al. (ICLR 2026,
        Eq. 1-3): the K views are decoded jointly; at every step each view's next-token distribution is
        computed, the K softmax distributions are averaged uniformly, and the argmax of the average is
        appended to every view's sequence (greedy, one shared continuation). Here the views are the K
        renderings of an instance (or the K pixel augmentations of rendering 0), all with the same prompt.
        Implemented as one batched generate() call with a logits processor that replaces every row's scores
        by the log of the batch-averaged probabilities, so all rows pick the same token and stop together.
        Returns (raw_text, info) with info = {"chosen_logprob": [log p_bar(chosen) per step]}."""
        import torch
        from transformers import LogitsProcessor, LogitsProcessorList

        class _AvgProb(LogitsProcessor):
            def __init__(self):
                self.chosen = []

            def __call__(self, input_ids, scores):
                p = torch.softmax(scores.float(), dim=-1).mean(dim=0, keepdim=True)
                self.chosen.append(float(torch.log(p.max())))
                return torch.log(p.clamp_min(1e-30)).expand_as(scores).to(scores.dtype)

        proc = _AvgProb()
        images = [load_image_pil(p) for p in image_paths]
        K = len(images)
        gen = dict(max_new_tokens=max_new_tokens, do_sample=False, return_dict_in_generate=True,
                   logits_processor=LogitsProcessorList([proc]))

        if self.is_internvl:
            import importlib
            import torchvision.transforms as T
            from torchvision.transforms.functional import InterpolationMode
            transform = T.Compose([
                T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ])
            device = next(self.model.parameters()).device
            pixel_values = torch.stack([transform(im) for im in images]).to(device, dtype=torch.bfloat16)
            conv_mod = importlib.import_module(
                "transformers_modules.OpenGVLab.InternVL2_hyphen_8B"
                ".6fb9ad6924f69424e57fab2ab061d707688f0296.conversation"
            )
            template = conv_mod.get_conv_template(self.model.template)
            template.system_message = self.model.system_message
            eos_token_id = self.tokenizer.convert_tokens_to_ids(template.sep.strip())
            self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
            template.append_message(template.roles[0], f"<image>\n{text}")
            template.append_message(template.roles[1], None)
            query = template.get_prompt().replace(
                "<image>", "<img>" + "<IMG_CONTEXT>" * self.model.num_image_token + "</img>", 1)
            mi = self.tokenizer([query] * K, return_tensors="pt")     # identical prompts: no padding needed
            with torch.no_grad():
                out = self.model.generate(pixel_values=pixel_values, input_ids=mi["input_ids"].to(device),
                                          attention_mask=mi["attention_mask"].to(device),
                                          eos_token_id=eos_token_id, **gen)
            seqs = out.sequences                                       # new tokens only (inputs_embeds path)
            if not all(torch.equal(seqs[0], seqs[i]) for i in range(1, K)):
                raise RuntimeError("token aggregation: views diverged")
            raw = self.tokenizer.decode(seqs[0], skip_special_tokens=True).strip()
            sep = template.sep.strip()
            if sep in raw:
                raw = raw.split(sep)[0].strip()
            return raw, {"chosen_logprob": proc.chosen}

        tok = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor
        old_side = getattr(tok, "padding_side", None)
        tok.padding_side = "left"                                     # batched decoding needs left padding
        try:
            convs = [[{"role": "user", "content": [{"type": "image", "image": im},
                                                   {"type": "text", "text": text}]}] for im in images]
            if self.is_generic_vlm:
                inputs = self.processor.apply_chat_template(
                    convs, add_generation_prompt=True, tokenize=True, return_dict=True,
                    return_tensors="pt", padding=True, **self.chat_template_kwargs)
                device = next(self.model.parameters()).device
                inputs = inputs.to(device, dtype=torch.bfloat16)
            else:
                from qwen_vl_utils import process_vision_info
                prompts = [self.processor.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
                           for c in convs]
                image_inputs, video_inputs = process_vision_info(convs)
                inputs = self.processor(text=prompts, images=image_inputs, videos=video_inputs,
                                        padding=True, return_tensors="pt").to(self.device)
            if getattr(tok, "pad_token_id", None) is not None:
                gen["pad_token_id"] = tok.pad_token_id
            with torch.no_grad():
                out = self.model.generate(**inputs, **gen)
        finally:
            if old_side is not None:
                tok.padding_side = old_side
        new = out.sequences[:, inputs["input_ids"].shape[1]:]
        if not all(torch.equal(new[0], new[i]) for i in range(1, K)):
            raise RuntimeError("token aggregation: views diverged")
        raw = self.processor.decode(new[0], skip_special_tokens=True)
        return raw, {"chosen_logprob": proc.chosen}

    def generate_first_token_logprobs(self, text: str, image_path: str, top_k: int = 20):
        """Token-level-aggregation proxy (rebuttal Experiment 7, ARR review
        36pC: "why do you not test [token-level aggregation]?", already
        acknowledged in main.tex Limitations as untested). A FULL,
        Kaya-et-al.-faithful token-level aggregation would need simultaneous
        generation across all K renderings with token alignment across
        divergent completions of different lengths -- a different generation
        strategy, not analysis on existing outputs, and alignment for
        free-form numeric/categorical answers has no single well-defined
        procedure. This method instead implements a deliberately narrower,
        clearly-labeled proxy: the full-vocabulary log-probability
        distribution over just the FIRST answer token, one forward pass, no
        autoregressive generation. Averaging this across K renderings and
        decoding the argmax (see aggregate_first_token_across_renderings
        below) tests whether combining at the probability level rather than
        the final-vote level helps, without claiming to reproduce the cited
        method's full token-level combination across whole answers.

        Returns the top_k (token_id, token_string, log_prob) triples at this
        position, sorted by log_prob descending, plus the tokenizer for
        decoding continuations elsewhere."""
        import torch
        log_probs, tok = self._first_step_log_probs(text, image_path)
        top_vals, top_ids = torch.topk(log_probs, top_k)
        return [(int(i), tok.decode([int(i)]), float(v))
                for v, i in zip(top_vals.tolist(), top_ids.tolist())], tok


def build_engine(model_id: str, gpu_memory_utilization: float = 0.90, backend: str = "auto",
                 load_in_4bit: bool = False):
    """Instantiate an inference engine. backend='hf' forces HF transformers;
    backend='vllm' forces vLLM; backend='auto' tries vLLM first, falls back to HF."""
    if backend == "hf":
        return _HFEngine(model_id, load_in_4bit=load_in_4bit)

    if backend in ("vllm", "auto"):
        try:
            from vllm import LLM
            engine = LLM(
                model=model_id,
                trust_remote_code=True,
                gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=4096,
                dtype="bfloat16",
                download_dir=_HF_CACHE_DIR,
            )
            engine._backend = "vllm"
            return engine
        except Exception as exc:
            if backend == "vllm":
                raise
            print(f"[engine] vLLM unavailable ({exc}); falling back to HF transformers")

    return _HFEngine(model_id, load_in_4bit=load_in_4bit)


def run_batch(
    engine,
    prompts_with_images: List[Tuple[str, str]],   # (text_prompt, image_path)
    temperature: float = 0.0,
    max_new_tokens: int = 64,
) -> List[Tuple[str, Optional[float]]]:
    """Run a batch. Returns (raw_text, mean_token_logprob) per item.
    image_path strings are file paths (HF path) or base64 (vLLM path).
    """
    if isinstance(engine, _HFEngine):
        results = []
        engine.batch_token_info = []
        for text, img_path in prompts_with_images:
            raw, lp = engine.generate_one(text, img_path, temperature, max_new_tokens)
            results.append((raw, lp))
            engine.batch_token_info.append(getattr(engine, "last_token_info", None))
        return results

    # vLLM path
    from vllm import SamplingParams
    sampling = SamplingParams(
        temperature=temperature,
        max_tokens=max_new_tokens,
        logprobs=1,
    )
    inputs = []
    for text, img_path in prompts_with_images:
        img_bytes = base64.b64decode(img_path) if not os.path.exists(img_path) else open(img_path, "rb").read()
        inputs.append({"prompt": text, "multi_modal_data": {"image": img_bytes}})

    outputs = engine.generate(inputs, sampling_params=sampling)
    results = []
    for out in outputs:
        completion = out.outputs[0]
        raw = completion.text
        lp = None
        if completion.logprobs:
            token_lps = [
                max(lp_dict.values()) if isinstance(lp_dict, dict) else lp_dict
                for lp_dict in completion.logprobs if lp_dict is not None
            ]
            lp = float(sum(token_lps) / len(token_lps)) if token_lps else None
        results.append((raw, lp))
    return results


# ---------------------------------------------------------------------------
# Main inference loop
# ---------------------------------------------------------------------------

def run_inference(
    manifest_path: str,
    img_dir: str,
    model_id: str,
    out_path: str,
    n: Optional[int] = None,
    seed: int = 0,
    temperature: float = 0.0,
    batch_size: int = 8,
    gpu_memory_utilization: float = 0.90,
    **kwargs,
):
    """Full inference run. Writes one JSONL line per (instance, rendering).

    Output record keys:
        instance_id, family, qtype, answer_type, style_idx, style,
        model, seed, raw_output, parsed_answer, mean_token_logprob,
        latency_s, question_text
    The `answer` field is absent — ground truth never touches this file.
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    records = load_model_view(manifest_path, n=n)
    print(f"[infer] loaded {len(records)} instances from {manifest_path}")
    print(f"[infer] model={model_id}  seed={seed}  out={out_path}")

    # Flatten (instance, rendering) pairs — K forward passes per instance
    jobs = []
    for rec in records:
        qtype = rec["question"]["qtype"]
        answer_type = rec["question"]["answer_type"]
        question_text = rec["question"]["text"]
        tmpl = PROMPT_TEMPLATES.get(qtype, PROMPT_TEMPLATES["value_read"])
        prompt = tmpl.format(question=question_text)
        for rend in rec["renderings"]:
            img_name = rend["image"]
            img_path = os.path.join(img_dir, img_name)
            jobs.append({
                "instance_id": rec["instance_id"],
                "family": rec["family"],
                "qtype": qtype,
                "answer_type": answer_type,
                "question_text": question_text,
                "style_idx": rend["index"],
                "style": rend["style"],
                "img_path": img_path,
                "prompt": prompt,
                "model": model_id,
                "seed": seed,
            })

    print(f"[infer] {len(jobs)} (instance, rendering) pairs to run")

    engine = build_engine(model_id, gpu_memory_utilization, backend=kwargs.get("backend", "auto"),
                          load_in_4bit=kwargs.get("load_in_4bit", False))

    n_parsed = 0
    n_unparseable = 0
    written = 0

    with open(out_path, "w", encoding="utf-8") as out_fh:
        for batch_start in range(0, len(jobs), batch_size):
            batch = jobs[batch_start: batch_start + batch_size]
            prompts_imgs = []
            for job in batch:
                if not os.path.exists(job["img_path"]):
                    print(f"[infer] WARNING: image not found: {job['img_path']}", file=sys.stderr)
                    prompts_imgs.append((job["prompt"], job["img_path"]))
                else:
                    prompts_imgs.append((job["prompt"], job["img_path"]))

            t0 = time.perf_counter()
            try:
                batch_results = run_batch(engine, prompts_imgs, temperature=temperature)
            except Exception as exc:
                print(f"[infer] ERROR on batch {batch_start}: {exc}", file=sys.stderr)
                batch_results = [(f"ERROR: {exc}", None)] * len(batch)
            elapsed = time.perf_counter() - t0
            per_item_latency = elapsed / len(batch)

            for _pos, (job, (raw, lp)) in enumerate(zip(batch, batch_results)):
                parsed = parse_answer(raw, job["answer_type"])
                if parsed == UNPARSEABLE:
                    n_unparseable += 1
                else:
                    n_parsed += 1

                out_rec = {
                    "instance_id": job["instance_id"],
                    "family": job["family"],
                    "qtype": job["qtype"],
                    "answer_type": job["answer_type"],
                    "question_text": job["question_text"],
                    "style_idx": job["style_idx"],
                    "style": job["style"],
                    "model": job["model"],
                    "seed": job["seed"],
                    "raw_output": raw,
                    "parsed_answer": parsed,
                    "mean_token_logprob": lp,
                    "latency_s": per_item_latency,
                }
                if kwargs.get("save_token_logprobs"):
                    infos = getattr(engine, "batch_token_info", None) or [None] * len(batch)
                    info = infos[_pos] if len(infos) == len(batch) else None
                    out_rec["token_logprobs"] = info["lps"] if info else None
                    out_rec["tokens"] = info["toks"] if info else None
                    out_rec["token_special"] = info["special"] if info else None
                out_fh.write(json.dumps(out_rec) + "\n")
                written += 1

            if (batch_start // batch_size) % 10 == 0:
                total_so_far = n_parsed + n_unparseable
                parse_rate = n_parsed / total_so_far if total_so_far else 0
                print(f"[infer] {written}/{len(jobs)} done | "
                      f"parse-success={parse_rate:.1%} ({n_unparseable} unparseable)")

    total = n_parsed + n_unparseable
    parse_rate = n_parsed / total if total else 0
    print(f"\n[infer] DONE. {written} records written to {out_path}")
    print(f"[infer] parse-success: {n_parsed}/{total} = {parse_rate:.1%}")
    if parse_rate < 0.95:
        print("[infer] WARNING: parse-success < 95% — fix prompt/parser before full run")
    else:
        print("[infer] parse-success >= 95%: GATE PASS")
    return {"written": written, "parse_rate": parse_rate,
            "n_parsed": n_parsed, "n_unparseable": n_unparseable}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase-2 inference harness for RENDEQ")
    ap.add_argument("--manifest", required=True, help="Path to manifest.jsonl")
    ap.add_argument("--img-dir", required=True, help="Directory containing rendered PNGs")
    ap.add_argument("--model", required=True,
                    help="HuggingFace model ID, e.g. Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--out", required=True, help="Output JSONL path")
    ap.add_argument("--n", type=int, default=None,
                    help="Limit to first N instances (for probe gate; default: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="Sampling temperature (0 = greedy; >0 for self-consistency baseline)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--gpu-mem", type=float, default=0.90,
                    help="vLLM gpu_memory_utilization (default 0.90)")
    ap.add_argument("--backend", choices=["auto", "hf", "vllm"], default="auto",
                    help="Inference backend: auto tries vLLM then falls back to HF (default)")
    ap.add_argument("--load-in-4bit", action="store_true",
                    help="Load the model in 4-bit (bitsandbytes NF4) to fit smaller GPUs")
    ap.add_argument("--save-token-logprobs", action="store_true",
                    help="Also write per-token log-probs, tokens and special-token flags (audit A2)")
    args = ap.parse_args()

    run_inference(
        manifest_path=args.manifest,
        img_dir=args.img_dir,
        model_id=args.model,
        out_path=args.out,
        n=args.n,
        seed=args.seed,
        temperature=args.temperature,
        batch_size=args.batch_size,
        gpu_memory_utilization=args.gpu_mem,
        backend=args.backend,
        load_in_4bit=args.load_in_4bit,
        save_token_logprobs=args.save_token_logprobs,
    )
