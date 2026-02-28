"""
llama-sampler — Mojo port of src/llama-sampler.h / src/llama-sampler.cpp

Implements token sampling strategies for autoregressive generation.

Key types:
  struct LlamaSamplerChainParams  — mirrors llama_sampler_chain_params
  struct LlamaSampler             — mirrors struct llama_sampler (vtable-based)

Key functions (mirrors the llama_sampler_init_* family):
  llama_sampler_init_greedy()
  llama_sampler_init_top_k()
  llama_sampler_init_top_p()
  llama_sampler_init_temp()
  llama_sampler_chain_init()
  llama_sampler_chain_add()
  llama_sampler_sample()
"""

from python import Python, PythonObject

# ---------------------------------------------------------------------------
# Sampler type tags
# ---------------------------------------------------------------------------

alias LLAMA_SAMPLER_GREEDY = 0
alias LLAMA_SAMPLER_TOP_K  = 1
alias LLAMA_SAMPLER_TOP_P  = 2
alias LLAMA_SAMPLER_TEMP   = 3
alias LLAMA_SAMPLER_CHAIN  = 4
alias LLAMA_SAMPLER_DIST   = 5

# ---------------------------------------------------------------------------
# LlamaSamplerChainParams  (mirrors llama_sampler_chain_params)
# ---------------------------------------------------------------------------

struct LlamaSamplerChainParams(Copyable, Movable):
    """Parameters for the sampler chain. Mirrors llama_sampler_chain_params."""

    var no_perf: Bool   # disable performance metrics

    fn __init__(out self):
        self.no_perf = False


fn llama_sampler_chain_default_params() -> LlamaSamplerChainParams:
    """Return default chain params. Mirrors llama_sampler_chain_default_params()."""
    return LlamaSamplerChainParams()


# ---------------------------------------------------------------------------
# LlamaSampler  (mirrors struct llama_sampler — union-style in Mojo)
# ---------------------------------------------------------------------------

struct LlamaSampler(Copyable, Movable):
    """One sampler node in a sampler chain.

    Uses a type-tag approach instead of C vtables.
    """

    var sampler_type: Int32   # LLAMA_SAMPLER_*
    var top_k:        Int32
    var top_p:        Float32
    var min_keep:     Int
    var temp:         Float32
    var seed:         UInt32

    fn __init__(out self):
        self.sampler_type = LLAMA_SAMPLER_GREEDY
        self.top_k        = 50
        self.top_p        = 0.9
        self.min_keep     = 1
        self.temp         = 1.0
        self.seed         = 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Constructor functions  (mirror llama_sampler_init_* family)
# ---------------------------------------------------------------------------

fn llama_sampler_init_greedy() -> LlamaSampler:
    """Greedy sampler (argmax). Mirrors llama_sampler_init_greedy()."""
    var s = LlamaSampler()
    s.sampler_type = LLAMA_SAMPLER_GREEDY
    return s


fn llama_sampler_init_top_k(k: Int32) -> LlamaSampler:
    """Top-K sampler. Mirrors llama_sampler_init_top_k()."""
    var s = LlamaSampler()
    s.sampler_type = LLAMA_SAMPLER_TOP_K
    s.top_k = k
    return s


fn llama_sampler_init_top_p(p: Float32, min_keep: Int = 1) -> LlamaSampler:
    """Top-P (nucleus) sampler. Mirrors llama_sampler_init_top_p()."""
    var s = LlamaSampler()
    s.sampler_type = LLAMA_SAMPLER_TOP_P
    s.top_p    = p
    s.min_keep = min_keep
    return s


fn llama_sampler_init_temp(temp: Float32) -> LlamaSampler:
    """Temperature sampler. Mirrors llama_sampler_init_temp()."""
    var s = LlamaSampler()
    s.sampler_type = LLAMA_SAMPLER_TEMP
    s.temp = temp
    return s


fn llama_sampler_init_dist(seed: UInt32 = 0xFFFFFFFF) -> LlamaSampler:
    """Stochastic distribution sampler. Mirrors llama_sampler_init_dist()."""
    var s = LlamaSampler()
    s.sampler_type = LLAMA_SAMPLER_DIST
    s.seed = seed
    return s


# ---------------------------------------------------------------------------
# LlamaSamplerChain  (mirrors llama_sampler chain + llama_sampler_chain_add)
# ---------------------------------------------------------------------------

struct LlamaSamplerChain(Movable):
    """A chain of samplers applied in sequence.

    Mirrors the chain sampler from src/llama-sampler.cpp.
    """

    var params:   LlamaSamplerChainParams
    var samplers: List[LlamaSampler]

    fn __init__(out self, params: LlamaSamplerChainParams):
        self.params   = params
        self.samplers = List[LlamaSampler]()


fn llama_sampler_chain_init(
    params: LlamaSamplerChainParams,
) -> LlamaSamplerChain:
    """Create a new sampler chain. Mirrors llama_sampler_chain_init()."""
    return LlamaSamplerChain(params)


fn llama_sampler_chain_add(
    chain: inout LlamaSamplerChain,
    smpl: LlamaSampler,
):
    """Append a sampler to the chain. Mirrors llama_sampler_chain_add()."""
    chain.samplers.append(smpl)


# ---------------------------------------------------------------------------
# llama_sampler_sample  (mirrors llama_sampler_sample())
# ---------------------------------------------------------------------------

fn llama_sampler_sample(
    chain: inout LlamaSamplerChain,
    logits: PythonObject,   # numpy float32 array [vocab_size]
) raises -> Int32:
    """Apply the sampler chain to logits and return the chosen token.

    Mirrors llama_sampler_sample() from src/llama-sampler.cpp.

    Args:
        chain:  Sampler chain.
        logits: Float32 numpy array of shape [vocab_size].

    Returns:
        Sampled token ID as Int32.
    """
    var np = Python.import_module("numpy")

    var probs = logits.astype(np.float32).copy()

    for i in range(len(chain.samplers)):
        var s = chain.samplers[i]

        if s.sampler_type == LLAMA_SAMPLER_GREEDY:
            return Int32(np.argmax(probs))

        elif s.sampler_type == LLAMA_SAMPLER_TEMP:
            if Float64(s.temp) > 0.0:
                probs = probs / Float64(s.temp)

        elif s.sampler_type == LLAMA_SAMPLER_TOP_K:
            var k = Int(s.top_k)
            if k > 0 and k < Int(probs.shape[0]):
                var threshold = Float32(np.partition(probs, -k)[-k])
                probs = np.where(probs >= threshold, probs, Float32(-1e20))

        elif s.sampler_type == LLAMA_SAMPLER_TOP_P:
            var sorted_idx = np.argsort(probs)[::-1]
            var sorted_probs = probs[sorted_idx]
            # Softmax
            var e = np.exp(sorted_probs - np.max(sorted_probs))
            var soft = e / np.sum(e)
            var cumsum = np.cumsum(soft)
            var cutoff = Float64(s.top_p)
            var last_idx = Int(np.searchsorted(cumsum, cutoff))
            var mask = np.zeros_like(probs)
            mask.__setitem__(sorted_idx[:last_idx + 1], 1.0)
            probs = np.where(mask > 0, probs, Float32(-1e20))

        elif s.sampler_type == LLAMA_SAMPLER_DIST:
            # Softmax + multinomial sample
            var e = np.exp(probs - np.max(probs))
            var soft = e / np.sum(e)
            var rng = np.random.default_rng(Int(s.seed) if s.seed != 0xFFFFFFFF else None)
            return Int32(rng.choice(Int(probs.shape[0]), p=soft))

    # Default: greedy if chain didn't return early
    return Int32(np.argmax(probs))
