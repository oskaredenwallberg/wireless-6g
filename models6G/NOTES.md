<!-- Parallel Transformer with shared representations
    Strong candidate for capturing global dependencies between CSI fields.
    Avoids sequential error propagation.
    Flexible conditioning on input features.

CNN (frequency × power grid)
    Strong candidate for local smoothness across RBᵢ and P_lvl.
    Great if your CSI changes smoothly across frequency/power space.
    Could be combined with an attention layer at the top for capturing long-range/global correlations.

Hybrid (Conv → Transformer)
    First use CNN to extract local structure in RB–P space.
    Then use a transformer or MLP to model global dependencies between CSI fields.
    This is similar to Vision Transformers (ViTs): local patches via conv, then global reasoning via attention. -->

| Model | Difficulty | Paper |
|-------|------------|-------|
| CVAE                  | easy      |
| Tranformer MHA        | medium    |
| CNN (RB_i x P_lvl)    | easy      |
| GNN                   | hard      |
| ViT (CNN + Transf.)   | hard      |

