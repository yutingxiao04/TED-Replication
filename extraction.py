import torch

def extract_hidden_matrix(tok, model, text: str, device):
    """
    Run a single forward pass on `text` and return stacked hidden states
    from each decoder layer with shape: (num_layers, seq_len, hidden_size).
    """
    # list for layer outputs
    layer_stats = {}

    # also capture full hidden tensors (without batch dim) for stacking
    layer_values = {}

    # basically, a hook itself is user-defined function (I define what is done at each layer of a pass)
    # attaching a hook to a layer of the model is a function provided by PyTorch
    # we use a nested function here because we need a seperate hook function for each layer
    def make_hook(idx):
        def hook(module, inputs, output):
            # output is a tuple in the form of: (hidden_states, maybe other stuff)
            h = output[0] if isinstance(output, tuple) else output
            h_cpu = h.detach().to("cpu")
            layer_stats[idx] = (tuple(h_cpu.shape), float(h_cpu.mean()), float(h_cpu.std()))
            # store per-layer hidden without batch dim; keep float32 for stability
            layer_values[idx] = h_cpu[0].float()
        return hook

    # register hooks on each decoder block
    # register_forward_hook returns a handle
    # a handle is an object to manage hooks
    handles = []
    # block is an instance of LlamaDecoderLayer
    for i, block in enumerate(model.model.layers):
        # hook in pytorch is a callback function that can be "attached" to a layer
        # after attaching, it will be called every time after forward() produces output 
        # return type: torch.utils.hooks.RemovableHandle
        # torch.nn.modules.module.register_module_forward_hook(hook, *, with_kwargs=False, always_call=False)
        handles.append(block.register_forward_hook(make_hook(i)))

    # run a single forward pass
    inputs = tok(text, return_tensors="pt").to(device)
    with torch.no_grad():
        _ = model(**inputs)

    # remove hooks
    # remove handles after running so future passes we don't store redundant ones
    for h in handles:
        h.remove()

    # show results
    '''
    print(f"\nCaptured {len(layer_stats)} layers:")
    for i in sorted(layer_stats.keys()):
        shp, m, s = layer_stats[i]
        print(f"Layer {i:02d}: shape={shp}  mean={m:.5f}  std={s:.5f}")
    '''

    # store layer tuple (num_layers, seq_len, hidden_size) in depth order
    hidden_stack = torch.stack([layer_values[i] for i in sorted(layer_values.keys())], dim=0)
    return hidden_stack


def extract_hidden(model, **kw):
    out = model(output_hidden_states=True, use_cache=False, **kw)
    hiddens = out.hidden_states[1:]
    return hiddens, out.logits





