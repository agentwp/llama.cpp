"""
main.mojo — Mojo port of examples/main/main.cpp

End-to-end text generation example. Mirrors the minimal path through
examples/main/main.cpp:
  1. Load model from GGUF file
  2. Create inference context
  3. Tokenize prompt
  4. Prefill (llama_decode with all prompt tokens)
  5. Generate up to n_predict tokens via sample → decode loop
  6. Print each token as it is generated

Usage:
    pixi run mojo run main.mojo -- -m /path/to/model.gguf -p "Hello!" -n 128
"""

import sys
from collections import Dict

from include.llama import (
    llama_backend_init,
    llama_backend_free,
    llama_model_default_params,
    llama_model_load_from_file,
    llama_context_default_params,
    llama_init_from_model,
    llama_n_vocab,
    llama_n_ctx,
    llama_tokenize,
    llama_token_to_piece,
    llama_token_is_eog,
    llama_token_bos,
    llama_token_eos,
    llama_batch_get_one,
    llama_decode,
    llama_get_logits_ith,
    llama_sampler_chain_default_params,
    llama_sampler_chain_init,
    llama_sampler_chain_add,
    llama_sampler_sample,
    llama_sampler_init_top_p,
    llama_sampler_init_temp,
    llama_sampler_init_dist,
)

from src.llama-context import LlamaContextParams


# ---------------------------------------------------------------------------
# Argument parsing helpers
# ---------------------------------------------------------------------------

fn _parse_args() -> Dict[String, String]:
    """Parse command-line arguments into a simple key→value dict.

    Supported flags:
      -m / --model   path to GGUF file (required)
      -p / --prompt  prompt string (default: "Hello, how are you?")
      -n / --n-predict  tokens to generate (default: 128)
      -c / --ctx-size   context window size (default: 512)
      -t / --threads    CPU threads (default: 4)
      --temp            temperature (default: 0.8)
      --top-p           nucleus sampling p (default: 0.9)
      --seed            random seed (default: 42)
    """
    var args = Dict[String, String]()
    args["model"]     = ""
    args["prompt"]    = "Hello, how are you?"
    args["n_predict"] = "128"
    args["ctx_size"]  = "512"
    args["threads"]   = "4"
    args["temp"]      = "0.8"
    args["top_p"]     = "0.9"
    args["seed"]      = "42"

    var argv = sys.argv()
    var i = 1
    while i < len(argv):
        var a = argv[i]
        if (a == "-m" or a == "--model") and i + 1 < len(argv):
            i += 1
            args["model"] = argv[i]
        elif (a == "-p" or a == "--prompt") and i + 1 < len(argv):
            i += 1
            args["prompt"] = argv[i]
        elif (a == "-n" or a == "--n-predict") and i + 1 < len(argv):
            i += 1
            args["n_predict"] = argv[i]
        elif (a == "-c" or a == "--ctx-size") and i + 1 < len(argv):
            i += 1
            args["ctx_size"] = argv[i]
        elif (a == "-t" or a == "--threads") and i + 1 < len(argv):
            i += 1
            args["threads"] = argv[i]
        elif a == "--temp" and i + 1 < len(argv):
            i += 1
            args["temp"] = argv[i]
        elif a == "--top-p" and i + 1 < len(argv):
            i += 1
            args["top_p"] = argv[i]
        elif a == "--seed" and i + 1 < len(argv):
            i += 1
            args["seed"] = argv[i]
        i += 1

    return args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() raises:
    """Entry point. Mirrors examples/main/main.cpp."""
    var args = _parse_args()

    var model_path = args["model"]
    if len(model_path) == 0:
        print("error: no model specified. Use -m /path/to/model.gguf")
        return

    var prompt    = args["prompt"]
    var n_predict = Int(atol(args["n_predict"]))
    var ctx_size  = Int(atol(args["ctx_size"]))
    var n_threads = Int(atol(args["threads"]))
    var temp      = Float32(Float64(atof(args["temp"])))
    var top_p     = Float32(Float64(atof(args["top_p"])))
    var seed      = UInt32(atol(args["seed"]))

    # --- 1. Backend init ---
    llama_backend_init()

    # --- 2. Load model ---
    print("Loading model: " + model_path)
    var model_params = llama_model_default_params()
    var model = llama_model_load_from_file(model_path, model_params)
    print("Model loaded. vocab=" + str(llama_n_vocab(model)) + " ctx_train=" + str(llama_n_ctx_train(model)))

    # --- 3. Create context ---
    var ctx_params = llama_context_default_params()
    ctx_params.n_ctx     = UInt32(ctx_size)
    ctx_params.n_threads = UInt32(n_threads)
    var ctx = llama_init_from_model(model^, ctx_params)
    print("Context ready. n_ctx=" + str(llama_n_ctx(ctx)))

    # --- 4. Tokenize prompt ---
    var tokens = llama_tokenize(ctx.model, prompt, add_special=True, parse_special=True)
    print("Prompt tokens: " + str(len(tokens)))

    if len(tokens) == 0:
        print("error: tokenizer produced no tokens")
        return

    if len(tokens) >= Int(llama_n_ctx(ctx)):
        print("error: prompt is longer than context window")
        return

    # --- 5. Build sampler chain ---
    var sparams = llama_sampler_chain_default_params()
    var smpl    = llama_sampler_chain_init(sparams)
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(top_p, 1))
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp))
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed))

    # Print prompt (decoded)
    print("\n--- Prompt ---")
    for tok in tokens:
        try:
            var piece = llama_token_to_piece(ctx.model, tok[])
            print(piece, end="")
        except:
            pass
    print("\n--- Response ---")

    # --- 6. Prefill: decode the prompt in one batch ---
    var batch = llama_batch_get_one(tokens)
    _ = llama_decode(ctx, batch)

    # --- 7. Generate tokens ---
    var n_generated = 0
    while n_generated < n_predict:
        # Sample next token from last logit position
        var new_token = llama_sampler_sample(smpl, ctx, Int32(-1))

        # Check for end-of-generation
        if llama_token_is_eog(ctx.model, new_token):
            break

        # Decode and print the new token
        try:
            var piece = llama_token_to_piece(ctx.model, new_token)
            print(piece, end="")
        except:
            pass

        # Decode the new token (single-token batch)
        var single = List[Int32]()
        single.append(new_token)
        var next_batch = llama_batch_get_one(single)
        _ = llama_decode(ctx, next_batch)

        n_generated += 1

    print("\n\n--- Stats ---")
    print("Generated " + str(n_generated) + " tokens")

    # --- 8. Cleanup ---
    llama_backend_free()
