"""Survey-only, EHR-only, and survey-conditioned EHR classifiers."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_backbone(model_name, dtype, config=None):
    from transformers import AutoModel

    if config is not None:
        return AutoModel.from_config(config).to(dtype=dtype)
    return AutoModel.from_pretrained(model_name, torch_dtype=dtype)


class GermlineClassifier(nn.Module):
    """Survey-only, EHR-only, or survey-soft-token-conditioned EHR classifier."""

    def __init__(self, cfg, experiment, tokenizers, dtype=torch.float32, backbone_configs=None):
        super().__init__()
        self.cfg, self.experiment = cfg, experiment
        configs = backbone_configs or {}
        self.ehr_backbone = self.survey_backbone = None
        self.survey_soft_queries = None
        self.soft_token_adapter = None
        if experiment.use_ehr:
            self.ehr_backbone = load_backbone(cfg.ehr_model, dtype, configs.get("ehr"))
            self.ehr_backbone.resize_token_embeddings(len(tokenizers["ehr"]))
            positions = cfg.max_ehr_tokens + (cfg.num_soft_tokens if experiment.use_survey else 0)
            self._resize_positions(positions)
        if experiment.use_survey:
            self.survey_backbone = load_backbone(cfg.survey_model, dtype, configs.get("survey"))
            self.survey_backbone.resize_token_embeddings(len(tokenizers["survey"]))
        backbones = self.backbones()
        hidden_sizes = {int(backbone.config.hidden_size) for backbone in backbones}
        if hidden_sizes != {768}:
            raise ValueError(f"All active backbones must have hidden size 768; got {hidden_sizes}.")
        hidden = 768
        if experiment.use_ehr and experiment.use_survey:
            self.survey_soft_queries = nn.Parameter(torch.empty(cfg.num_soft_tokens, hidden))
            nn.init.normal_(self.survey_soft_queries, std=0.02)
            self.soft_token_adapter = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(hidden, hidden),
            )
            self.soft_token_norm = nn.LayerNorm(hidden)
        self.attention_pool = nn.MultiheadAttention(
            hidden, cfg.pool_heads, dropout=cfg.dropout, batch_first=True
        )
        self.pool_dropout = nn.Dropout(cfg.dropout)
        self.pool_norm = nn.LayerNorm(hidden)
        self.classifier = nn.Sequential(
            nn.Linear(hidden, cfg.mlp_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.mlp_hidden, 1),
        )
        # This projection is ONLY the MedRep -> BERT alignment transform.
        # Disabling it leaves the survey soft-token adapter unchanged.
        # Identity initialization makes projected/unprojected initial EHR
        # embeddings identical, isolating the benefit of learning a transform.
        self.medrep_projection = nn.Identity()
        if experiment.projection:
            self.medrep_projection = nn.Linear(768, 768)
            nn.init.eye_(self.medrep_projection.weight)
            nn.init.zeros_(self.medrep_projection.bias)
        self.register_buffer("pos_weight", torch.tensor(cfg.pos_weight, dtype=torch.float32))
        if cfg.gradient_checkpointing:
            for backbone in backbones:
                if hasattr(backbone, "gradient_checkpointing_enable"):
                    backbone.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                if hasattr(backbone.config, "use_cache"):
                    backbone.config.use_cache = False

    def backbones(self):
        return [model for model in (self.ehr_backbone, self.survey_backbone) if model is not None]

    def set_backbones_trainable(self, trainable):
        for backbone in self.backbones():
            backbone.requires_grad_(trainable)

    def _resize_positions(self, length):
        # Same random_all learned-position initialization as the input script.
        embeddings = self.ehr_backbone.embeddings
        old = embeddings.position_embeddings.weight
        position_table = nn.Embedding(length, old.shape[1], device=old.device, dtype=old.dtype)
        nn.init.normal_(position_table.weight, std=self.ehr_backbone.config.initializer_range)
        embeddings.position_embeddings = position_table
        embeddings.register_buffer(
            "position_ids", torch.arange(length, device=old.device)[None], persistent=False
        )
        if hasattr(embeddings, "token_type_ids"):
            embeddings.register_buffer(
                "token_type_ids",
                torch.zeros((1, length), dtype=torch.long, device=old.device),
                persistent=False,
            )
        self.ehr_backbone.config.max_position_embeddings = length

    def _survey_soft_tokens(self, hidden, mask):
        # Preserve the original learned-query adapter: it can attend to every
        # non-padding survey output, including CLS. The final CLS-query
        # patient pool below excludes CLS from its own keys and values.
        valid = mask.bool()
        if not valid.any(dim=1).all():
            raise ValueError("A survey has no non-CLS token for attention.")
        queries = self.survey_soft_queries.to(dtype=hidden.dtype)
        scores = torch.einsum("bsh,kh->bks", hidden, queries) / math.sqrt(hidden.shape[-1])
        scores = scores.masked_fill(~valid[:, None], torch.finfo(scores.dtype).min)
        weights = scores.float().softmax(-1).to(dtype=hidden.dtype)
        pooled = torch.bmm(weights, hidden).float()
        return self.soft_token_norm(
            pooled + self.survey_soft_queries[None] + self.soft_token_adapter(pooled)
        )

    def _cls_attention_pool(self, hidden, mask):
        # CLS supplies the patient-specific query and is excluded from K/V.
        valid = mask.bool().clone()
        valid[:, 0] = False
        if not valid.any(dim=1).all():
            raise ValueError("A patient has no valid non-CLS pooling token.")
        hidden = hidden.to(dtype=self.attention_pool.in_proj_weight.dtype)
        pooled, _ = self.attention_pool(
            hidden[:, :1], hidden, hidden, key_padding_mask=~valid, need_weights=False
        )
        return self.pool_norm(self.pool_dropout(pooled[:, 0]))

    def forward(
        self,
        ehr_input_ids=None,
        ehr_attention_mask=None,
        medrep_positions=None,
        medrep_vectors=None,
        survey_input_ids=None,
        survey_attention_mask=None,
        labels=None,
    ):
        survey_hidden = None
        if self.experiment.use_survey:
            survey_hidden = self.survey_backbone(
                input_ids=survey_input_ids, attention_mask=survey_attention_mask, return_dict=True
            ).last_hidden_state
        if self.experiment.use_ehr:
            embeddings = self.ehr_backbone.get_input_embeddings()(ehr_input_ids)
            if medrep_positions is not None and medrep_positions.numel():
                # Standalone fp32 projection remains trainable during BOTH
                # frozen-backbone warmup and full fine-tuning.
                mapped = self.medrep_projection(medrep_vectors.float()).to(dtype=embeddings.dtype)
                embeddings = embeddings.clone()
                embeddings[medrep_positions[:, 0], medrep_positions[:, 1]] = mapped
            mask = ehr_attention_mask
            if self.experiment.use_survey:
                soft = self._survey_soft_tokens(survey_hidden, survey_attention_mask).to(
                    dtype=embeddings.dtype
                )
                embeddings = torch.cat([embeddings[:, :1], soft, embeddings[:, 1:]], dim=1)
                soft_mask = torch.ones(soft.shape[:2], dtype=mask.dtype, device=mask.device)
                mask = torch.cat([mask[:, :1], soft_mask, mask[:, 1:]], dim=1)
            hidden = self.ehr_backbone(
                inputs_embeds=embeddings, attention_mask=mask, return_dict=True
            ).last_hidden_state
        else:
            # A true survey-only model never constructs an EHR backbone,
            # MedRep inputs, or survey soft tokens.
            hidden, mask = survey_hidden, survey_attention_mask
        representation = self._cls_attention_pool(hidden, mask)
        logits = self.classifier(representation).squeeze(-1)
        loss = (
            None
            if labels is None
            else F.binary_cross_entropy_with_logits(
                logits.float(), labels.float(), pos_weight=self.pos_weight
            )
        )
        return {"logits": logits, "loss": loss}
