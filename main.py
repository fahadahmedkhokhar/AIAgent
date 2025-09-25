import argparse
from dataclasses import dataclass
from typing import List, Optional, Tuple
from PIL import Image
import torch
from transformers import (
    BlipProcessor, BlipForConditionalGeneration,
    AutoProcessor, AutoModel
)

# =========================
# Configs
# =========================
@dataclass
class BLIPConfig:
    model_name: str = "Salesforce/blip-image-captioning-large"
    # Sampling tuned for longer, richer text
    max_new_tokens: int = 96
    min_new_tokens: int = 40
    temperature: float = 0.85
    top_p: float = 0.92
    top_k: int = 60
    repetition_penalty: float = 1.08
    no_repeat_ngram_size: int = 3

@dataclass
class GenConfig:
    num_candidates: int = 20    # generate many, then rerank
    final_count: int = 4        # keep best 4
    seed: Optional[int] = 1234  # set None for no determinism

@dataclass
class RerankConfig:
    scorer_name: str = "openai/clip-vit-base-patch32"


# =========================
# Captioner (BLIP)
# =========================
class BLIPCaptioner:
    def __init__(self, cfg: BLIPConfig = BLIPConfig()):
        self.cfg = cfg
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.processor = BlipProcessor.from_pretrained(self.cfg.model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(self.cfg.model_name)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def generate_candidates(self, image_path: str, hint: Optional[str], n: int, seed: Optional[int]) -> List[str]:
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        image = Image.open(image_path).convert("RGB")

        # Build inputs EXACTLY as requested: if hint is provided, we use it as-is; otherwise unconditional.
        if hint is not None and hint.strip():
            inputs = self.processor(images=image, text=hint.strip(), return_tensors="pt").to(self.device)
        else:
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        gen_common = dict(
            do_sample=True,
            temperature=self.cfg.temperature,
            top_p=self.cfg.top_p,
            top_k=self.cfg.top_k,
            num_return_sequences=n,
            max_new_tokens=self.cfg.max_new_tokens,
            repetition_penalty=self.cfg.repetition_penalty,
            no_repeat_ngram_size=self.cfg.no_repeat_ngram_size,
        )

        # Prefer min_new_tokens; fall back to min_length if transformers version doesn't support it
        try:
            outputs = self.model.generate(**inputs, min_new_tokens=self.cfg.min_new_tokens, **gen_common)
        except TypeError:
            ctx_len = inputs.get("input_ids", torch.zeros(1, 1)).shape[1]
            outputs = self.model.generate(**inputs, min_length=ctx_len + self.cfg.min_new_tokens, **gen_common)

        captions = self.processor.batch_decode(outputs, skip_special_tokens=True)
        captions = [c.strip() for c in captions]

        # Light de-duplication
        seen, uniq = set(), []
        for c in captions:
            k = c.lower()
            if k and k not in seen:
                seen.add(k)
                uniq.append(c)
        return uniq


# =========================
# Image–Text Reranker (CLIP)
# =========================
class ImageTextReranker:
    def __init__(self, cfg: RerankConfig = RerankConfig(), device: Optional[str] = None):
        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(self.cfg.scorer_name)
        self.model = AutoModel.from_pretrained(self.cfg.scorer_name).to(self.device).eval()

    @torch.inference_mode()
    def score(self, image: Image.Image, text: str) -> float:
        inputs = self.processor(text=[text], images=image, return_tensors="pt", padding=True).to(self.device)
        out = self.model(**inputs)
        # Many CLIP checkpoints expose image_embeds/text_embeds; fall back robustly if not
        image_embeds = getattr(out, "image_embeds", None)
        text_embeds = getattr(out, "text_embeds", None)
        if image_embeds is None or text_embeds is None:
            # Try to derive embeddings from last hidden states (heuristic)
            image_embeds = out.vision_model_output.pooler_output if hasattr(out, "vision_model_output") else None
            text_embeds = out.text_model_output.pooler_output if hasattr(out, "text_model_output") else None
        if image_embeds is None or text_embeds is None:
            # As a last resort, compute cosine sim using processor hidden states if present
            # This path is unlikely with standard CLIP; kept for compatibility
            return 0.0
        # Normalize, then cosine sim
        image_norm = torch.nn.functional.normalize(image_embeds, dim=-1)
        text_norm  = torch.nn.functional.normalize(text_embeds, dim=-1)
        sims = image_norm @ text_norm.T
        return float(sims[0, 0])

    def rerank(self, image_path: str, candidates: List[str], top_k: int) -> List[Tuple[str, float]]:
        image = Image.open(image_path).convert("RGB")
        scored = [(c, self.score(image, c)) for c in candidates]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


# =========================
# Orchestrator
# =========================
def generate_best_four(
    image_path: str,
    hint: Optional[str],
    blip_cfg: BLIPConfig,
    gen_cfg: GenConfig,
    rerank_cfg: RerankConfig
) -> List[str]:
    captioner = BLIPCaptioner(blip_cfg)
    candidates = captioner.generate_candidates(
        image_path=image_path,
        hint=hint,
        n=gen_cfg.num_candidates,
        seed=gen_cfg.seed
    )

    # If we already have <= 4 after de-dup, just return them
    if len(candidates) <= 4:
        return candidates

    reranker = ImageTextReranker(rerank_cfg, captioner.device)
    top = reranker.rerank(image_path, candidates, top_k=4)
    return [c for c, _ in top]


# =========================
# CLI
# =========================
def main():
    parser = argparse.ArgumentParser(description="Generate 4 high-quality, image-coordinated caption alternatives.")
    parser.add_argument("--image", required=True, help="Path to image file (jpg/png/webp).")
    parser.add_argument("--hint", default=None, help="Optional text hint. Used exactly as provided.")
    parser.add_argument("--num-cands", type=int, default=20, help="Number of candidates to sample before reranking.")
    parser.add_argument("--final", type=int, default=4, help="How many final captions to return.")
    parser.add_argument("--seed", type=int, default=1234, help="Seed for reproducible sampling (set -1 for none).")
    parser.add_argument("--ui", action="store_true", help="Launch Gradio UI instead of CLI output.")
    args = parser.parse_args()

    gen_cfg = GenConfig(num_candidates=args.num_cands, final_count=args.final, seed=None if args.seed < 0 else args.seed)

    if not args.ui:
        captions = generate_best_four(
            image_path=args.image,
            hint=args.hint,
            blip_cfg=BLIPConfig(),
            gen_cfg=gen_cfg,
            rerank_cfg=RerankConfig()
        )
        for i, c in enumerate(captions, 1):
            print(f"{i}. {c}")
    else:
        # Lazy import gradio to keep CLI lightweight
        import gradio as gr

        blip_cfg = BLIPConfig()
        gen_cfg_local = gen_cfg
        rerank_cfg = RerankConfig()

        def run_ui(image_path, hint, num_cands, seed):
            gen_cfg_local.num_candidates = int(num_cands)
            gen_cfg_local.seed = None if seed is None or str(seed).strip() == "" else int(seed)
            caps = generate_best_four(
                image_path=image_path,
                hint=hint,
                blip_cfg=blip_cfg,
                gen_cfg=gen_cfg_local,
                rerank_cfg=rerank_cfg
            )
            return "\n\n".join([f"{i+1}. {c}" for i, c in enumerate(caps)])

        demo = gr.Interface(
            fn=run_ui,
            inputs=[
                gr.Image(type="filepath", label="Image"),
                gr.Textbox(label="Exact hint (optional)", placeholder="(leave blank for unconditional)"),
                gr.Slider(8, 40, value=args.num_cands, step=1, label="Candidates to sample"),
                gr.Textbox(label="Seed (blank = random)", value=str(args.seed if args.seed >= 0 else ""))
            ],
            outputs=gr.Textbox(label="Top 4 Captions (reranked)", lines=12),
            title="Image Caption Generator",
            description="Creates 4 description alternatives for social media, coordinated with the image. "
                        "Hint is used exactly as provided (no prefixes)."
        )
        demo.launch()

if __name__ == "__main__":
    main()
