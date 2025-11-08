class ConditionEncoder(nn.Module):
    def __init__(
            self,
            condition_dim : int,
            embed_dim : int,
            # dropout : float = 0.0,  # NOTE add later on
            ):
        super().__init__()
        self.condition_dim = condition_dim
        # self.dropout = dropout
        self.embed_dim = embed_dim

        self.pld_embedding = nn.Embedding( 19, embed_dim)  # power level delta
        self.pl_embedding  = nn.Embedding( 10, embed_dim)  # power level
        self.rb_embedding  = nn.Embedding(100, embed_dim)  # resource block

        self.pld_linear = nn.Linear(embed_dim, embed_dim)
        self.pl_linear  = nn.Linear(embed_dim, embed_dim)
        self.rb_linear  = nn.Linear(embed_dim, embed_dim)
        self.gl_linear  = nn.Linear(7, embed_dim)

        self.silu = nn.SiLU()
        self.norm = nn.LayerNorm(4*embed_dim)
        self.condition_linear = nn.Linear(4*embed_dim, condition_dim)

    def forward(
            self,
            pl_tgt : torch.Tensor,
            rb_idx : torch.Tensor,
            bs_geo : torch.Tensor,
            ue_geo : torch.Tensor,
        ) -> torch.Tensor:
        batch_size = rb_idx.size(0)
        assert pl_tgt.ndim == rb_idx.ndim == bs_geo.ndim == ue_geo.ndim == 2
        assert pl_tgt.size(0) == rb_idx.size(0) == batch_size, (pl_tgt.shape, rb_idx.shape)
        assert bs_geo.size(0) == ue_geo.size(0) == batch_size, (bs_geo.shape, ue_geo.shape)
        assert pl_tgt.size(1) == rb_idx.size(1) == 1, (pl_tgt.shape, rb_idx.shape)
        assert bs_geo.size(1) == ue_geo.size(1) == 3, (bs_geo.shape, ue_geo.shape)

        assert ((1 <= pl_tgt) & (pl_tgt <= 10)).all(), (pl_tgt.min(), pl_tgt.max())
        assert ((0 <= rb_idx) & (rb_idx <= 99)).all(), (rb_idx.min(), rb_idx.max())

        dxyz = (ue_geo - bs_geo)
        dx, dy, dz = dxyz.split(1, dim=1)
        eucl = dxyz.square().sum(dim=1).sqrt().unsqueeze(1) + 1e-3
        azim = torch.atan2(dy, dx)  # azimuth
        elev = torch.atan2(dz, (dx.square() + dy.square()).sqrt())  # elevation

        assert eucl.ndim == azim.ndim == elev.ndim == 2, (eucl.ndim, azim.ndim, elev.ndim)

        pld: torch.Tensor = self.pld_embedding((pl_tgt - 4).squeeze(1).long() + 9)  # shift to 0..18 from -9..9
        pl:  torch.Tensor = self.pl_embedding(pl_tgt.squeeze(1).long() - 1)  # shift to 0..9 from 1..10
        rb:  torch.Tensor = self.rb_embedding(rb_idx.squeeze(1).long())
        gl:  torch.Tensor = torch.cat([dxyz, eucl, azim.sin(), azim.cos(), elev], dim=1)

        assert pld.size(1) == self.embed_dim, pld.shape
        assert pl.size(1) == self.embed_dim, pl.shape
        assert rb.size(1) == self.embed_dim, rb.shape
        assert gl.size(1) == 7, gl.shape

        pld_emb = self.pld_linear(pld)
        pl_emb  = self.pl_linear(pl)
        rb_emb  = self.rb_linear(rb)
        gl_emb  = self.gl_linear(gl)

        condition: torch.Tensor = torch.cat([pld_emb, pl_emb, rb_emb, gl_emb], dim=1)
        condition = self.silu(condition)
        condition = self.norm(condition)
        assert condition.size(1) == 4*self.embed_dim, condition.shape
        condition_emb: torch.Tensor = self.condition_linear(condition)
        
        return condition_emb