"""K-rule fixed-CV adaptation of an exact-refit validation completion certificate."""
import numpy as np

from whichlabels import LabelCache
from whichlabels.api import NUMERICAL_GUARD
from whichlabels.solver import fit


def prepare_certificate(designs, splits, penalty, provider):
    """Buy the training union, freeze all CV fits, then certify over validation completions.

    For a fitted logit v the loss is log(1+exp(v)) - y*v. Thus a pair's
    score difference is affine in the remaining binary labels even when
    a validation object occurs in several folds. Each coordinate is charged
    once across training, validation and the final fitted model.
    """
    objects, attrs = designs[0].shape[:2]
    cache = LabelCache(objects, attrs, provider)
    train_union = np.unique(np.concatenate([train for train, _ in splits]))
    cache.query_objects(train_union, 'cv_train')
    intercepts = np.zeros(len(designs))
    coefficients = np.zeros((len(designs), objects * attrs))
    radii = np.zeros(len(designs))
    for train, val in splits:
        train_labels = cache.query_objects(train, 'cv_train')
        val_keys = (val[:, None] * attrs + np.arange(attrs)).ravel()
        for k, z in enumerate(designs):
            theta, info = fit(z[train], train_labels, penalty)
            logits = (z[val] @ theta).ravel()
            intercepts[k] += np.logaddexp(0., logits).mean() / len(splits)
            coefficients[k, val_keys] -= logits / (len(splits) * len(val_keys))
            radii[k] += (np.linalg.norm(z[val], axis=-1).mean()
                         * info['parameter_error_bound'] / len(splits))

    # A coordinate's maximum impact across all pairwise differences equals
    # max_i b_ik - min_i b_ik. Lexicographic order breaks impact ties.
    impact = np.ptp(coefficients, axis=0)
    unknown = np.flatnonzero(~cache.seen & (impact > 0))
    order = unknown[np.argsort(-impact[unknown], kind='stable')]
    known = np.flatnonzero(cache.seen)
    centers = intercepts + coefficients[:, known] @ cache.query_keys(known, 'cv_train')
    raw_upper = centers[:, None] - centers[None, :]
    # D[k,i,j] is the coefficient of label k in fitted loss(i)-loss(j).
    values = coefficients[:, order].T
    D = values[:, :, None] - values[:, None, :]
    positive = np.maximum(D, 0.)
    raw_upper += positive.sum(axis=0)
    upper = raw_upper + radii[:, None] + radii[None, :] + NUMERICAL_GUARD
    np.fill_diagonal(upper, 0.)
    return (train_union, cache.query_objects(train_union, 'cv_train'), upper,
            order, D, positive)


def run_certificate(prepared, designs, penalty, provider, final, *, tolerance):
    """Replay one independently billed path; only identical paid fits are reused."""
    train_union, fitted_labels, initial_upper, order, D, positive = prepared
    objects, attrs = designs[0].shape[:2]
    cache = LabelCache(objects, attrs, provider)
    if not np.array_equal(cache.query_objects(train_union, 'cv_train'), fitted_labels):
        raise ValueError('training responses differ from those used for the cached fits')
    upper = initial_upper.copy()
    index = 0
    valid = np.flatnonzero(upper.max(axis=1) <= tolerance)
    while valid.size == 0 and index < len(order):
        key = order[index]
        answer = cache.query_keys(np.array([key]), 'cv_validation')[0]
        upper += answer * D[index] - positive[index]
        index += 1
        valid = np.flatnonzero(upper.max(axis=1) <= tolerance)
    if valid.size == 0:
        raise ArithmeticError('solver error still prevents certification after full validation')
    choice = int(valid[0])
    regret_bound = float(upper[choice].max())
    comparison_labels = cache.count
    final_labels = cache.query_objects(final, 'final_fit')
    theta, _ = fit(designs[choice][final], final_labels, penalty)
    return dict(choice=choice, regret_bound=regret_bound, final_parameter=theta,
                training=cache.stage_counts['cv_train'],
                validation=cache.stage_counts.get('cv_validation', 0),
                final_new=cache.count-comparison_labels, total_labels=cache.count)
