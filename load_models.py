import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def ensure_pad_token(tok):
    """
    Ensure the tokenizer has a pad token.
    For many causal LMs (LLaMA/Qwen/etc.) we usually reuse eos_token as pad_token.
    """
    if tok.pad_token is not None:
        return
    if tok.eos_token is not None:
        tok.pad_token = tok.eos_token
        print("[load_models] Using EOS token as PAD token.")
    else:
        tok.add_special_tokens({"pad_token": "<|pad|>"})
        print("[load_models] Added new PAD token '<|pad|>' to tokenizer.")


def _infer_layers_and_hidden(cfg):
    # Works across LLaMA/Qwen/GPT-like configs
    L = getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "n_layer", None)
    D = getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", None)
    if L is None or D is None:
        raise ValueError(f"Could not infer (L,D) from config fields: {cfg.__dict__.keys()}")
    return int(L), int(D)


def _pick_dtype():
    # Colab GPUs: bf16 if supported; else fp16; CPU -> fp32
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

def load_teacher_and_student(
    teacher_name,
    student_name,
    trust_remote_code=True,
):
    print(f"[load_models] Loading teacher tokenizer: {teacher_name}")
    tok_t = AutoTokenizer.from_pretrained(
        teacher_name,
        use_fast=True,
        trust_remote_code=trust_remote_code,
    )

    print(f"[load_models] Loading student tokenizer: {student_name}")
    tok_s = AutoTokenizer.from_pretrained(
        student_name,
        use_fast=True,
        trust_remote_code=trust_remote_code,
    )

    # ---- pad token fix (Qwen often has no pad token) ----
    def ensure_pad_token(tok):
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

    ensure_pad_token(tok_t)
    ensure_pad_token(tok_s)

    tok_t.padding_side = "left"
    tok_s.padding_side = "left"

    print("[load_models] Loading teacher model (8-bit)...")
    bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_name,
        device_map="auto",
        quantization_config=bnb_cfg,
        trust_remote_code=trust_remote_code,
    )

    print("[load_models] Loading student model (8-bit)...")
    student_bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
    student = AutoModelForCausalLM.from_pretrained(
        student_name,
        device_map="auto",
        quantization_config=student_bnb_cfg,
        trust_remote_code=trust_remote_code,
    )


    # ---- training.py expects dims = (L_t, D_t, L_s, D_s, vocab_size) ----
    L_t = int(getattr(teacher.config, "num_hidden_layers"))
    D_t = int(getattr(teacher.config, "hidden_size"))
    L_s = int(getattr(student.config, "num_hidden_layers"))
    D_s = int(getattr(student.config, "hidden_size"))

    # safest vocab size to use for embedding/projection sizes
    vocab_size = int(getattr(student.config, "vocab_size", len(tok_s)))

    dims = (L_t, D_t, L_s, D_s, vocab_size)
    return teacher, tok_t, student, tok_s, dims
