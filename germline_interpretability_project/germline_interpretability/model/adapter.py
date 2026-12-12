"""Expose final hidden states and conditional MedRep inputs without changing weights."""

from dataclasses import dataclass
import torch


@dataclass
class PreparedInputs:
    model: object
    base_embeddings: torch.Tensor
    ehr_mask: torch.Tensor
    medrep_positions: torch.Tensor
    vectors: torch.Tensor
    survey_soft_tokens: torch.Tensor | None

    @classmethod
    def from_batch(cls, model, batch, device):
        # Survey/text context stays fixed for the MedRep-only perturbations/IG.
        with torch.no_grad():
            inputs = {key: value.to(device) for key, value in batch.items()}
            base = model.ehr_backbone.get_input_embeddings()(inputs["ehr_input_ids"]).detach()
            soft = None
            if model.experiment.use_survey:
                hidden = model.survey_backbone(
                    input_ids=inputs["survey_input_ids"],
                    attention_mask=inputs["survey_attention_mask"],
                    return_dict=True,
                ).last_hidden_state
                soft = model._survey_soft_tokens(hidden, inputs["survey_attention_mask"]).detach()
        return cls(
            model,
            base,
            inputs["ehr_attention_mask"],
            inputs["medrep_positions"],
            inputs["medrep_vectors"].detach(),
            soft,
        )

    def repeat_single(self, count):
        if self.base_embeddings.shape[0] != 1:
            raise ValueError("Repeat requires one patient.")
        positions = self.medrep_positions.repeat(count, 1).clone()
        n = len(self.medrep_positions)
        if n:
            positions[:, 0] = torch.arange(count, device=positions.device).repeat_interleave(n)
        return PreparedInputs(
            self.model,
            self.base_embeddings.expand(count, -1, -1),
            self.ehr_mask.expand(count, -1).clone(),
            positions,
            self.vectors.repeat(count, 1),
            (
                None
                if self.survey_soft_tokens is None
                else self.survey_soft_tokens.expand(count, -1, -1)
            ),
        )

    def forward(self, vectors=None, ehr_mask=None, capture=False):
        model = self.model
        embeddings = self.base_embeddings.clone()
        vectors = self.vectors if vectors is None else vectors
        if self.medrep_positions.numel():
            mapped = model.medrep_projection(vectors.float()).to(dtype=embeddings.dtype)
            embeddings[self.medrep_positions[:, 0], self.medrep_positions[:, 1]] = mapped
        mask = self.ehr_mask if ehr_mask is None else ehr_mask
        if self.survey_soft_tokens is not None:
            soft = self.survey_soft_tokens.to(dtype=embeddings.dtype)
            embeddings = torch.cat([embeddings[:, :1], soft, embeddings[:, 1:]], dim=1)
            mask = torch.cat(
                [
                    mask[:, :1],
                    torch.ones(soft.shape[:2], dtype=mask.dtype, device=mask.device),
                    mask[:, 1:],
                ],
                dim=1,
            )
        hidden = model.ehr_backbone(
            inputs_embeds=embeddings, attention_mask=mask, return_dict=True
        ).last_hidden_state
        pooled = model._cls_attention_pool(hidden, mask)
        logits = model.classifier(pooled).squeeze(-1)
        if not capture:
            return logits.float()
        valid = mask.bool().clone()
        valid[:, 0] = False
        pool_hidden = hidden.to(dtype=model.attention_pool.in_proj_weight.dtype)
        _, weights = model.attention_pool(
            pool_hidden[:, :1],
            pool_hidden,
            pool_hidden,
            key_padding_mask=~valid,
            need_weights=True,
            average_attn_weights=False,
        )
        return {
            "logits": logits.float(),
            "pooled": pooled.float(),
            "hidden": hidden.float(),
            "mask": valid,
            "attention": weights.mean(dim=1).squeeze(1).float(),
        }
