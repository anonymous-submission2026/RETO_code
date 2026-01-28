#dag_model.py
import torch
import torch.nn as nn

class ToolPlanningModel(nn.Module):
    def __init__(self, embed_dim=768, proj_dim=256, nhead=8, num_layers=2, max_layers=4,dropout=0.1):
        super().__init__()
        self.max_layers = max_layers
        self.num_thresholds = max_layers - 1

        self.q_proj = nn.Sequential(
            nn.Linear(embed_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.ReLU(),
        )
        self.t_proj = nn.Sequential(
            nn.Linear(embed_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.ReLU(),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=proj_dim, nhead=nhead, batch_first=True
        )

        #self.input_dropout = nn.Dropout(dropout)
        #encoder_layer = nn.TransformerEncoderLayer(
        #    d_model=proj_dim, nhead=nhead, batch_first=True,dropout=dropout
        #)
         
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(proj_dim, self.num_thresholds)

    def forward(self, q_emb, tool_embs):
        # q_emb: [D], tool_embs: [N, D]
        q = self.q_proj(q_emb.unsqueeze(0))       # [1, D'] -> [1, D']
        t = self.t_proj(tool_embs)                # [N, D'] -> [N, D']
        seq = torch.cat([q, t], dim=0).unsqueeze(0)  # [1, 1+N, D']

        enc = self.encoder(seq)                   # [1, 1+N, D']
        tool_hidden = enc[:, 1:, :]               # [1, N, D']
        logits = self.head(tool_hidden).squeeze(0)  # [N, num_thresholds]
        return logits
