import torch
import torch.nn as nn


class LayerFilter(nn.Module):
    """
    Per-layer task-aware filter.
    arch:
      - "linear":  Linear(d_in -> d_out)
      - "mlp2":    Linear(d_in -> h) -> GELU -> (Dropout) -> Linear(h -> d_out)
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        *,
        arch: str = "linear",
        mlp_hidden: int | None = None,
        dropout: float = 0.0,
        with_head: bool = False,
        vocab_size: int | None = None,
    ):
        super().__init__()
        arch = arch.lower()
        if arch not in {"linear", "mlp2"}:
            raise ValueError(f"Unknown arch={arch}. Use 'linear' or 'mlp2'.")

        self.arch = arch

        if arch == "linear":
            self.core = nn.Linear(d_in, d_out, bias=True)
        else:
            if mlp_hidden is None:
                mlp_hidden = 4 * d_out
            self.core = nn.Sequential(
                nn.Linear(d_in, mlp_hidden, bias=True),
                nn.GELU(),
                nn.Dropout(p=float(dropout)) if float(dropout) > 0 else nn.Identity(),
                nn.Linear(mlp_hidden, d_out, bias=True),
            )

        self.head = None
        if with_head:
            if vocab_size is None:
                raise ValueError("vocab_size must be provided if with_head=True")
            self.head = nn.Linear(d_out, int(vocab_size), bias=True)

    def forward(self, h):
        params = list(self.core.parameters())
        if len(params) > 0:
            p = params[0]
            if h.device != p.device or h.dtype != p.dtype:
                h = h.to(device=p.device, dtype=p.dtype)
        return self.core(h)


    def forward_with_head(self, h: torch.Tensor) -> torch.Tensor:
        z = self.core(h)
        if self.head is None:
            raise ValueError("LayerFilter has no head")
        return self.head(z)


class FilterStack(nn.Module):
    def __init__(
        self,
        n_layers: int,
        d_in: int,
        d_out: int,
        *,
        arch: str = "linear",
        mlp_hidden: int | None = None,
        dropout: float = 0.0,
        with_heads: bool = False,
        vocab_size: int | None = None,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                LayerFilter(
                    d_in,
                    d_out,
                    arch=arch,
                    mlp_hidden=mlp_hidden,
                    dropout=dropout,
                    with_head=with_heads,
                    vocab_size=vocab_size,
                )
                for _ in range(n_layers)
            ]
        )

    def proj_all(self, h_list):
        assert len(h_list) == len(self.layers)
        return [lf(h) for h, lf in zip(h_list, self.layers)]

    def heads_all(self, h_list):
        if self.layers[0].head is None:
            raise ValueError("FilterStack was created with with_heads=False")
        assert len(h_list) == len(self.layers)
        return [lf.forward_with_head(h) for h, lf in zip(h_list, self.layers)]
