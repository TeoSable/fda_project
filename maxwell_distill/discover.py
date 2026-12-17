"""Search the Maxwell grammar with a risk-seeking recurrent policy."""

import numpy as np

from .rewrites import EXPRESSION_GRAPHS, SLOTS, branch_name, grammar_forms


FORMS = tuple(map(grammar_forms, SLOTS))


def encode_graph(terms):
    """Encode a graph as its choice index in each grammar slot."""
    by_slot = {branch_name(term): term for term in terms}
    return [
        choices.index(by_slot.get(slot))
        for slot, choices in zip(SLOTS, FORMS)
    ]


TOKENS = np.array([encode_graph(terms) for terms in EXPRESSION_GRAPHS])


class GrammarPolicy:
    """Assign probabilities to the five form choices of a complete DAG."""

    def __init__(self, rng, width=16):
        """Initialize the recurrence and one output head per grammar slot."""
        self.recurrent = rng.normal(0, 0.25 / np.sqrt(width), (width, width))
        self.embeddings = [
            rng.normal(0, 0.15, (len(forms), width)) for forms in FORMS[:-1]
        ]
        self.heads = [
            rng.normal(0, 0.1, (width + 1, len(forms))) for forms in FORMS
        ]

    def forward(self):
        """Return path log probabilities and the states for backpropagation."""
        state = np.zeros((len(TOKENS), len(self.recurrent)))
        hidden, inputs, probabilities = [], [], []
        log_prob = np.zeros(len(TOKENS))

        for slot, (tokens, head) in enumerate(zip(TOKENS.T, self.heads)):
            augmented = np.column_stack((state, np.ones(len(state))))
            logits = augmented @ head
            logits -= logits.max(axis=1, keepdims=True)
            probability = np.exp(logits)
            probability /= probability.sum(axis=1, keepdims=True)
            log_prob += np.log(probability[np.arange(len(tokens)), tokens])
            hidden.append(state)
            inputs.append(augmented)
            probabilities.append(probability)
            if slot < len(self.embeddings):
                state = np.tanh(state @ self.recurrent
                                + self.embeddings[slot][tokens])

        return log_prob, (hidden, inputs, probabilities)

    def update(self, tape, weights, rate=0.15):
        """Backpropagate a weighted sum of log grammar-path probabilities."""
        hidden, inputs, probabilities = tape
        carry = np.zeros_like(hidden[-1])
        recurrent_gradient = np.zeros_like(self.recurrent)

        for slot in reversed(range(len(FORMS))):
            tokens = TOKENS[:, slot]
            probability = probabilities[slot]
            delta = -probability.copy()
            delta[np.arange(len(tokens)), tokens] += 1
            delta *= weights[:, None]
            head = self.heads[slot]
            carry += delta @ head[:-1].T
            head += rate * (inputs[slot].T @ delta)

            if slot:
                derivative = carry * (1 - hidden[slot] ** 2)
                recurrent_gradient += hidden[slot - 1].T @ derivative
                embedding_gradient = np.zeros_like(self.embeddings[slot - 1])
                np.add.at(embedding_gradient, TOKENS[:, slot - 1], derivative)
                self.embeddings[slot - 1] += rate * embedding_gradient
                carry = derivative @ self.recurrent.T

        self.recurrent += rate * recurrent_gradient


def batch_gradient(batch, rewards, available, log_prob, elite=0.25):
    """Compute the elite policy gradient under sequential masked draws.

    Each sampled graph leaves the eligible set before the next draw. The
    result weights the log probability of each complete grammar path.
    """
    probability = np.exp(log_prob)
    cutoff = np.quantile(rewards, 1 - elite)
    advantage = np.maximum(rewards - cutoff, 0)
    scale = max(rewards.std(), 1e-12) * max(len(batch) * elite, 1)
    gradient = np.zeros_like(probability)
    eligible = available.copy()

    for index, weight in zip(batch, advantage / scale):
        conditional = probability * eligible
        conditional /= conditional.sum()
        gradient -= weight * conditional
        gradient[index] += weight
        eligible[index] = False

    # The entropy bonus maintains exploration even when elite scores tie.
    entropy = -np.dot(probability, log_prob)
    return gradient - 0.01 * probability * (log_prob + entropy)


def discover(evaluate, starts, seed, weight, budget, batch_size=8):
    """Spend the distinct-graph budget, including the common starting DAGs."""
    if len(starts) != len(set(starts)) or batch_size < 1:
        raise ValueError("Use distinct starting DAGs and a nonempty batch")
    if not len(starts) <= budget <= len(EXPRESSION_GRAPHS):
        raise ValueError("The budget must accommodate the starts and grammar")
    rng = np.random.default_rng(seed)
    policy = GrammarPolicy(rng)
    available = np.ones(len(TOKENS), dtype=bool)
    history = []
    visited = {}

    for terms in starts:
        available[EXPRESSION_GRAPHS.index(terms)] = False
        visited[terms] = evaluate(terms).score(weight)

    while len(visited) < budget:
        log_prob, tape = policy.forward()
        size = min(batch_size, budget - len(visited))
        pool = np.flatnonzero(available)
        probabilities = np.exp(log_prob[pool])
        batch = rng.choice(
            pool, size, replace=False, p=probabilities / probabilities.sum()
        )
        scores = []
        for index in batch:
            terms = EXPRESSION_GRAPHS[index]
            score = evaluate(terms).score(weight)
            visited[terms] = score
            scores.append(score)
            history.append({"terms": terms, "score": score})

        rewards = -np.array(scores)
        gradient = batch_gradient(batch, rewards, available, log_prob)
        policy.update(tape, gradient)
        available[batch] = False

    return min(visited, key=visited.get), visited, history
