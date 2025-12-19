import math
import torch
import torch.nn.functional as F
from transformers.optimization import Adafactor

from filters import FilterStack
from load_models import load_teacher_and_student, ensure_pad_token
from data import make_loader

def safe_to(model, device):
    """
    bitsandbytes 8-bit/4-bit models don't support .to().
    So we skip moving them and assume device_map already placed them.
    """
    if getattr(model, "is_loaded_in_8bit", False) or getattr(model, "is_loaded_in_4bit", False):
        return model
    return model.to(device)

def fp32(x):
    return x.float() if isinstance(x, torch.Tensor) else x

def list_fp32(xs):
    return [fp32(x) for x in xs]


def fwd_hidden(model, batch, device):
    """
    Forward pass that returns per-layer hidden states and logits.

    model: HF/llama model with output_hidden_states=True support
    batch: dict with "input_ids", "attention_mask", "labels"
    device: device to put inputs on (e.g., "cuda")
    """
    input_ids = batch["input_ids"].to(device)
    attn = batch["attention_mask"].to(device)
    out = model(
        input_ids=input_ids,
        attention_mask=attn,
        output_hidden_states=True,
        use_cache=False,
    )
    # hidden_states: (embeddings, layer1, ..., layerL) — take 1..L
    h = [x for x in out.hidden_states[1:]]  # list length L, each [B,T,H]
    return h, out.logits  # logits: [B,T,V]


def per_layer_aux_ce_from_filters(teacher, Ft, Fs, h_t, h_s, labels, chunk_tokens=8):
    """
    VRAM-safe:
      - no global fp32 hidden copies
      - no W.float() (LM head vocab is huge)
      - logits computed in weight dtype (fp16/bf16)
      - chunk over tokens to cap peak
    """
    # next-token labels
    y = labels[:, 1:].contiguous()
    B, Tm1 = y.shape
    N = B * Tm1
    y = y.view(N)

    # keep lm_head weights in their native dtype (likely fp16/bf16)
    W = teacher.lm_head.weight.detach()
    b = teacher.lm_head.bias.detach() if getattr(teacher.lm_head, "bias", None) is not None else None
    dtype_w = W.dtype

    loss_total = 0.0
    n_layers = min(len(h_t), len(h_s))

    for i in range(n_layers):
        # Compute filter outputs in fp16/bf16 to keep memory low
        zt = Ft.layers[i](h_t[i].to(dtype_w))[:, :-1, :].contiguous().view(N, -1)
        zs = Fs.layers[i](h_s[i].to(dtype_w))[:, :-1, :].contiguous().view(N, -1)

        layer_sum = 0.0
        layer_cnt = 0

        for start in range(0, N, chunk_tokens):
            end = min(N, start + chunk_tokens)
            yy = y[start:end]

            # logits in fp16/bf16
            lt = F.linear(zt[start:end], W, b)
            ls = F.linear(zs[start:end], W, b)

            # CE internally is stable enough; if you still see NaNs, swap .float() back in
            layer_sum += F.cross_entropy(lt.float(), yy, ignore_index=-100, reduction="sum")
            layer_sum += F.cross_entropy(ls.float(), yy, ignore_index=-100, reduction="sum")


            del lt, ls
            layer_cnt += (end - start)

        loss_total += layer_sum / max(layer_cnt, 1)

        del zt, zs
        torch.cuda.empty_cache()

    return loss_total / max(n_layers, 1)


def linear_layer_map(k, Ls, Lt):
    """
    Map student layer index k (0..Ls-1) to a teacher layer index (0..Lt-1)
    using simple linear interpolation, like in the TED paper.
    """
    if Ls == 1:
        return 0
    # interpolate in [0, Lt-1]
    return round(k * (Lt - 1) / (Ls - 1))


def ted_hidden_loss(Ft, Fs, h_t, h_s, L_t, L_s):
    """
    TED-style hidden-state loss between teacher and student, using filters.

    Ft, Fs: FilterStack (no heads)
    h_t: list of teacher hidden states, length L_t (each [B,T,D_t])
    h_s: list of student hidden states, length L_s (each [B,T,D_s])
    """
    # Numerical stability: compute TED loss in fp32.
    # Also ensure hidden states live on the same device as the (frozen) filters.
    filt_dev = next(Ft.parameters()).device
    h_t = [x.to(device=filt_dev, dtype=torch.float32) for x in h_t]
    h_s = [x.to(device=filt_dev, dtype=torch.float32) for x in h_s]

    # Filter stacks should be fp32 in stage2 (we enforce this there). Avoid repeated casts.
    if next(Ft.parameters()).dtype != torch.float32:
        Ft = Ft.to(dtype=torch.float32)
    if next(Fs.parameters()).dtype != torch.float32:
        Fs = Fs.to(dtype=torch.float32)

    z_t = Ft.proj_all(h_t)  # list of [B,T,D_t], len L_t
    z_s = Fs.proj_all(h_s)  # list of [B,T,D_t], len L_s

    losses = []
    for k in range(L_s):
        idx_t = linear_layer_map(k, L_s, L_t)
        zt = z_t[idx_t]
        zs = z_s[k]

        # Compute MSE in float32 for stability
        losses.append(F.mse_loss(zs, zt))

    if not losses:
        # If something weird happens and we have no layers
        return torch.tensor(0.0, device=z_t[0].device)

    return torch.stack(losses, dim=0).mean()


def train_stage1_filters(
    teacher,
    student,
    loader,
    L_t,
    D_t,
    L_s,
    D_s,
    vocab_size,
    epochs=1,
    lr=3e-4,
    device=None,
    log_every=50,
    save_path_t="Ft.pt",
    save_path_s="Fs.pt",
    max_steps_per_epoch=0,
):
    """
    Stage-1 (TED): Train task-aware filters while BOTH models are frozen.
    For decoder-only causal LMs: next-token CE at every layer (teacher + student),
    using the teacher's LM head for logits.

    max_steps_per_epoch > 0: limit the number of batches per epoch (for speed).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Move to device. Note: teacher may be 8-bit (bnb) and doesn't support .to().
    teacher = safe_to(teacher, device)
    student = safe_to(student, device)

    teacher.eval()
    student.eval()

    # freeze backbones
    for p in teacher.parameters():
        p.requires_grad_(False)
    for p in student.parameters():
        p.requires_grad_(False)

    # Filters in fp32 for stability (prevents NaNs when student/teacher run in fp16/bf16).
    base_dtype = teacher.lm_head.weight.dtype
    mlp_hidden = args.filter_mlp_hidden if args.filter_mlp_hidden > 0 else None

    Ft = FilterStack(
        L_t, D_t, D_t,
        arch=args.filter_arch,
        mlp_hidden=mlp_hidden,
        dropout=args.filter_dropout,
        with_heads=False,
        vocab_size=None,
    ).to(device=device, dtype=base_dtype)

    Fs = FilterStack(
        L_s, D_s, D_t,
        arch=args.filter_arch,
        mlp_hidden=mlp_hidden,
        dropout=args.filter_dropout,
        with_heads=False,
        vocab_size=None,
    ).to(device=device, dtype=base_dtype)

    optim = Adafactor(
        list(Ft.parameters()) + list(Fs.parameters()),
        lr=lr,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
    )

    global_step = 0

    for epoch in range(1, epochs + 1):
        for step, batch in enumerate(loader, start=1):
            if max_steps_per_epoch > 0 and step > max_steps_per_epoch:
                break

            global_step += 1

            labels = batch["labels"].to(device)

            # Forward teacher & student with no grad (only filters train)
            with torch.no_grad():
                h_t, _ = fwd_hidden(teacher, batch, device)
                h_s, _ = fwd_hidden(student, batch, device)

            loss = per_layer_aux_ce_from_filters(teacher, Ft, Fs, h_t, h_s, labels, chunk_tokens=16)

            # free big tensors ASAP
            del h_t, h_s
            del batch, labels
            torch.cuda.empty_cache()


            if not torch.isfinite(loss):
                print(f"[Stage1] Non-finite loss at step {global_step}: {loss}")
                return Ft, Fs  # bail out to avoid propagating NaNs

            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(Ft.parameters()) + list(Fs.parameters()), 1.0)
            optim.step()

            if global_step % log_every == 0:
                loss_val = float(loss.item())
                try:
                    ppl = math.exp(loss_val)
                except OverflowError:
                    ppl = float("inf")
                print(
                    f"[Stage1] epoch {epoch} step {global_step} | "
                    f"loss {loss_val:.3f} | exp(loss)~{ppl:.2f}",
                    flush=True,
                )

    # Save filter stacks
    if save_path_t:
        torch.save(Ft.state_dict(), save_path_t)
    if save_path_s:
        torch.save(Fs.state_dict(), save_path_s)

    return Ft, Fs


def train_stage2_ted(
    teacher,
    student,
    loader,
    Ft,
    Fs,
    L_t,
    L_s,
    epochs=1,
    lr=3e-4,
    alpha_pred=2.5,
    alpha_ted=0.1,
    T=2.0,
    device=None,
    log_every=50,
    save_path_student="student_ted.pt",
    max_steps_per_epoch=0,
):
    """
    Stage-2 (TED): Train the student using
      - standard next-token CE on labels
      - prediction distillation (KL between teacher & student logits)
      - TED hidden-state loss via filters (Ft, Fs)

    max_steps_per_epoch > 0: limit the number of batches per epoch (for speed).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Move everything to device, keep dtype as-is
    safe_to(teacher, device)
    safe_to(student, device)

    Ft.to(device)
    Fs.to(device)

    teacher.eval()
    # Keep frozen filters in fp32 for numerical stability.
    Ft = Ft.to(dtype=torch.float32).eval()
    Fs = Fs.to(dtype=torch.float32).eval()

    # Freeze teacher + filters
        # Freeze teacher + filters
    for p in teacher.parameters():
        p.requires_grad_(False)
    for p in Ft.parameters():
        p.requires_grad_(False)
    for p in Fs.parameters():
        p.requires_grad_(False)

    # If the student is loaded in 8-bit/4-bit, many weights are int8 and CANNOT require grads.
    # Only enable grads for floating-point params (e.g., norms/adapters). If none exist,
    # fall back to training the student-side filter stack (Fs), which is fp32.
    trainable_params = []
    for name, p in student.named_parameters():
        if p.is_floating_point():
            p.requires_grad_(True)
            trainable_params.append(p)
        else:
            p.requires_grad_(False)

    if len(trainable_params) == 0:
        # Fully-quantized student => train Fs instead so backward() has something float to update.
        for p in Fs.parameters():
            p.requires_grad_(True)
        trainable_params = [p for p in Fs.parameters() if p.requires_grad]

    assert len(trainable_params) > 0, "No trainable parameters found (student fully quantized and Fs empty?)"

    student.train()
    Fs.train()  # only matters if we fell back to training Fs

    optim = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )


    global_step = 0

    for epoch in range(1, epochs + 1):
        for step, batch in enumerate(loader, start=1):
            if max_steps_per_epoch > 0 and step > max_steps_per_epoch:
                break

            global_step += 1

            labels = batch["labels"].to(device)

            # Teacher forward (no grad)
            with torch.no_grad():
                h_t, logits_t = fwd_hidden(teacher, batch, device)

            # Student forward (with grad)
            h_s, logits_s = fwd_hidden(student, batch, device)

            # --- Standard next-token CE on student logits (in float32) ---
            logits_s_shift = logits_s[:, :-1, :].reshape(-1, logits_s.size(-1)).to(torch.float32)
            labels_shift = labels[:, 1:].reshape(-1)
            loss_ce = F.cross_entropy(
                logits_s_shift,
                labels_shift,
                ignore_index=-100,
            )

            # --- Prediction distillation: KL(teacher || student), in float32 ---
            logits_t_shift = logits_t[:, :-1, :].reshape(-1, logits_t.size(-1)).to(torch.float32)
            logits_s_shift_T = logits_s_shift / T
            logits_t_shift_T = logits_t_shift / T

            with torch.no_grad():
                p_t = F.softmax(logits_t_shift_T, dim=-1)

            log_p_s = F.log_softmax(logits_s_shift_T, dim=-1)
            loss_kd = F.kl_div(
                log_p_s,
                p_t,
                reduction="batchmean",
            ) * (T * T)

            # --- TED hidden-state loss via filters (in float32 for loss) ---
            loss_ted = ted_hidden_loss(Ft, Fs, h_t, h_s, L_t, L_s)

            #loss = loss_ce + alpha_pred * loss_kd + alpha_ted * loss_ted
            with torch.amp.autocast(device_type="cuda", enabled=False):
                '''
                loss_ce_f  = loss_ce.float()  if torch.is_tensor(loss_ce)  else torch.tensor(loss_ce,  dtype=torch.float32, device=device)
                loss_kd_f  = loss_kd.float()  if torch.is_tensor(loss_kd)  else torch.tensor(loss_kd,  dtype=torch.float32, device=device)
                loss_ted_f = loss_ted.float() if torch.is_tensor(loss_ted) else torch.tensor(loss_ted, dtype=torch.float32, device=device)
                '''
                def as_fp32(x, device):
                    return x.to(torch.float32) if torch.is_tensor(x) else torch.tensor(x, dtype=torch.float32, device=device)
                
                loss_ce_f  = as_fp32(loss_ce, device)
                loss_kd_f  = as_fp32(loss_kd, device)
                loss_ted_f = as_fp32(loss_ted, device)


                # also cast scalars to fp32 tensors on the right device
                a_pred = torch.tensor(alpha_pred, dtype=torch.float32, device=loss_ce_f.device)
                a_ted  = torch.tensor(alpha_ted,  dtype=torch.float32, device=loss_ce_f.device)

                loss = loss_ce_f + a_pred * loss_kd_f + a_ted * loss_ted_f


            if not torch.isfinite(loss):
                print(f"[Stage2] Non-finite loss at step {global_step}: {loss}")
                return student  # bail to avoid saving NaNs

            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optim.step()

            if global_step % log_every == 0:
                print(
                    f"[Stage2] epoch {epoch} step {global_step} | "
                    f"loss {float(loss.item()):.3f} | "
                    f"CE {float(loss_ce.item()):.3f} | "
                    f"KD {float(loss_kd.item()):.3f} | "
                    f"TED {float(loss_ted.item()):.3f}",
                    flush=True,
                )

    if save_path_student:
        torch.save(student.state_dict(), save_path_student)

    return student


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--train_txt",
        nargs="+",
        required=True,
        help="Path(s) to .txt training files",
    )
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--filter_arch", type=str, default="linear", choices=["linear", "mlp2"])
    p.add_argument("--filter_mlp_hidden", type=int, default=0, help="0 = auto (4*d_out)")
    p.add_argument("--filter_dropout", type=float, default=0.0)
    p.add_argument("--teacher_name", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--student_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")


    # Optional caps on how many mini-batches each stage sees (for faster runs)
    p.add_argument(
        "--max_steps_stage1",
        type=int,
        default=0,
        help="If >0, limit Stage 1 to this many mini-batches per epoch.",
    )
    p.add_argument(
        "--max_steps_stage2",
        type=int,
        default=0,
        help="If >0, limit Stage 2 to this many mini-batches per epoch.",
    )

    # Stage-1 hyperparameters
    p.add_argument("--epochs_stage1", type=int, default=1)
    p.add_argument("--lr_stage1", type=float, default=3e-4)
    p.add_argument("--save_t", type=str, default="Ft.pt")
    p.add_argument("--save_s", type=str, default="Fs.pt")

    # Stage-2 hyperparameters
    p.add_argument("--epochs_stage2", type=int, default=0)  # 0 = skip Stage-2
    p.add_argument("--lr_stage2", type=float, default=3e-4)
    p.add_argument("--alpha_pred", type=float, default=2.5)
    p.add_argument("--alpha_ted", type=float, default=0.1)
    p.add_argument("--temp", type=float, default=2.0)
    p.add_argument("--save_student", type=str, default="student_ted.pt")

    args = p.parse_args()

    # Load teacher + student + tokenizers
    teacher, tok_t, student, tok_s, dims = load_teacher_and_student(teacher_name=args.teacher_name, student_name=args.student_name)

    L_t, D_t, L_s, D_s, vocab_size = dims

    # Ensure pad tokens exist for both tokenizers
    ensure_pad_token(tok_t)
    ensure_pad_token(tok_s)

    # Build training loader using STUDENT tokenizer
    # Make sure max_len <= model's context length (e.g., 2048, 4096, etc.)
    loader, _ = make_loader(
        tok_s,
        args.train_txt,
        batch_size=args.batch_size,
        max_len=args.max_len,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # === Stage 1: train filters ===
    Ft, Fs = train_stage1_filters(
        teacher,
        student,
        loader,
        L_t,
        D_t,
        L_s,
        D_s,
        vocab_size,
        epochs=args.epochs_stage1,
        lr=args.lr_stage1,
        device=device,
        save_path_t=args.save_t,
        save_path_s=args.save_s,
        max_steps_per_epoch=args.max_steps_stage1,
    )

    # === Stage 2: optional TED training of student ===
    if args.epochs_stage2 > 0:
        student = train_stage2_ted(
            teacher,
            student,
            loader,
            Ft,
            Fs,
            L_t,
            L_s,
            epochs=args.epochs_stage2,
            lr=args.lr_stage2,
            alpha_pred=args.alpha_pred,
            alpha_ted=args.alpha_ted,
            T=args.temp,
            device=device,
            save_path_student=args.save_student,
            max_steps_per_epoch=args.max_steps_stage2,
        )