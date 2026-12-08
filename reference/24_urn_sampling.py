def sample_ids(balls, k, rng):
    drawn = []
    for _ in range(k):
        index = rng.randrange(len(balls))
        drawn.append(balls[index])
        balls[index] = balls[-1]
        balls.pop()
    return drawn


def estimate_exact_red(red, blue, k, r, trials, rng):
    if r > min(red, k) or k - r > blue:
        return 0.0
    matches = 0
    for _ in range(trials):
        red_left = red
        total_left = red + blue
        for _ in range(k):
            if rng.randrange(total_left) < red_left:
                red_left -= 1
            total_left -= 1
        if red - red_left == r:
            matches += 1
    return matches / trials


def reservoir_sample(stream, k, rng):
    sample = []
    if k == 0:
        return sample
    for count, item in enumerate(stream, start=1):
        if count <= k:
            sample.append(item)
        else:
            slot = rng.randrange(count)
            if slot < k:
                sample[slot] = item
    return sample


# The exact probability is C(red, r) * C(blue, k-r) / C(red+blue, k)
# for feasible counts. Four times as many independent trials halve the
# standard error, sqrt(p * (1-p) / trials).
#
# At step i, a new item enters with probability k/i. An existing slot
# survives with probability (i-1)/i, so an earlier item survives overall
# with probability (k/(i-1)) * ((i-1)/i) = k/i.
