def sample_ids(balls, k, rng):
    """Return k distinct IDs in uniform draw order. Leave only the undrawn IDs in balls."""
    raise NotImplementedError


def estimate_exact_red(red, blue, k, r, trials, rng):
    """Estimate P(exactly r reds in k draws without replacement)."""
    raise NotImplementedError


def reservoir_sample(stream, k, rng):
    """Return a uniform subset of up to k positions from a one-pass stream."""
    raise NotImplementedError
