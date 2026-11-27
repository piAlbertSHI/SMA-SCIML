"""Small utilities for projecting auxiliary objectives away from conflicts."""

from collections.abc import Sequence

import torch


def project_conflicting_auxiliary_gradient(
    base_gradients: Sequence[torch.Tensor | None],
    auxiliary_gradients: Sequence[torch.Tensor | None],
    auxiliary_weight: float,
) -> tuple[tuple[torch.Tensor | None, ...], dict[str, float | bool | None]]:
    """Combine gradients after removing an opposing auxiliary component.

    Projection is computed over the concatenated parameter space while keeping
    the per-parameter representation needed by PyTorch optimizers.
    """
    if len(base_gradients) != len(auxiliary_gradients):
        raise ValueError("Base and auxiliary gradient lists must have equal length")
    if not torch.isfinite(torch.as_tensor(auxiliary_weight)) or auxiliary_weight < 0:
        raise ValueError("Auxiliary weight must be finite and nonnegative")

    base_norm_squared = None
    dot_product = None
    for base, auxiliary in zip(base_gradients, auxiliary_gradients):
        for gradient in (base, auxiliary):
            if gradient is not None and (
                not gradient.is_floating_point() or not torch.isfinite(gradient).all()
            ):
                raise ValueError("Gradients must be finite floating-point tensors")
        if base is not None:
            if auxiliary is not None and (
                base.shape != auxiliary.shape
                or base.device != auxiliary.device
                or base.dtype != auxiliary.dtype
            ):
                raise ValueError("Paired gradients must have matching shape, device, and dtype")
            squared_norm = base.detach().to(torch.float64).square().sum()
            base_norm_squared = squared_norm if base_norm_squared is None else base_norm_squared + squared_norm
        if base is not None and auxiliary is not None:
            product = (base.detach() * auxiliary.detach()).to(torch.float64).sum()
            dot_product = product if dot_product is None else dot_product + product

    if base_norm_squared is None:
        reference = next((g for g in auxiliary_gradients if g is not None), None)
        zero = torch.zeros((), dtype=torch.float64, device=reference.device if reference is not None else "cpu")
        base_norm_squared = zero
        dot_product = zero
    elif dot_product is None:
        dot_product = torch.zeros_like(base_norm_squared)

    base_norm_squared_value = float(base_norm_squared)
    dot_product_value = float(dot_product)
    projection_coefficient = (
        dot_product / base_norm_squared
        if dot_product_value < 0.0 and base_norm_squared_value > 0.0
        else torch.zeros_like(base_norm_squared)
    )

    combined = []
    projected_dot = torch.zeros_like(dot_product)
    projected_aux_norm_squared = torch.zeros_like(base_norm_squared)
    auxiliary_norm_squared = torch.zeros_like(base_norm_squared)
    for base, auxiliary in zip(base_gradients, auxiliary_gradients):
        if auxiliary is not None:
            auxiliary_norm_squared = auxiliary_norm_squared + auxiliary.detach().to(torch.float64).square().sum()
        if base is None and auxiliary is None:
            combined.append(None)
            continue
        if base is None:
            projected_auxiliary = auxiliary
            update = auxiliary_weight * projected_auxiliary
        elif auxiliary is None:
            projected_auxiliary = None
            update = base
        else:
            projected_auxiliary = auxiliary - projection_coefficient.to(auxiliary) * base
            update = base + auxiliary_weight * projected_auxiliary
        combined.append(update)
        if base is not None and projected_auxiliary is not None:
            projected_dot = projected_dot + (base.detach() * projected_auxiliary.detach()).to(torch.float64).sum()
            projected_aux_norm_squared = projected_aux_norm_squared + projected_auxiliary.detach().to(torch.float64).square().sum()
        elif base is None and projected_auxiliary is not None:
            projected_aux_norm_squared = projected_aux_norm_squared + projected_auxiliary.detach().to(torch.float64).square().sum()

    base_norm = base_norm_squared_value**0.5
    auxiliary_norm = float(auxiliary_norm_squared) ** 0.5
    projected_auxiliary_norm = float(projected_aux_norm_squared) ** 0.5
    base_auxiliary_cosine = (
        dot_product_value / (base_norm * auxiliary_norm)
        if base_norm > 0.0 and auxiliary_norm > 0.0
        else None
    )
    projected_cosine = (
        float(projected_dot) / (base_norm * projected_auxiliary_norm)
        if base_norm > 0.0 and projected_auxiliary_norm > 0.0
        else None
    )
    return tuple(combined), {
        "projected": bool(dot_product_value < 0.0 and base_norm_squared_value > 0.0),
        "base_norm": base_norm,
        "auxiliary_norm": auxiliary_norm,
        "base_auxiliary_dot": dot_product_value,
        "base_auxiliary_cosine": base_auxiliary_cosine,
        "projection_coefficient": float(projection_coefficient),
        "projected_auxiliary_norm": projected_auxiliary_norm,
        "base_projected_cosine": projected_cosine,
    }


def project_auxiliary_against_protected_gradients(
    protected_gradients: Sequence[Sequence[torch.Tensor | None]],
    auxiliary_gradients: Sequence[torch.Tensor | None],
    auxiliary_weight: float,
) -> tuple[tuple[torch.Tensor | None, ...], dict[str, object]]:
    """Combine an auxiliary update while protecting several objectives.

    ``protected_gradients[0]`` is the base update that is retained in the
    returned gradients.  Additional protected gradients (for example, an
    entry-field objective) constrain only the auxiliary component.  The
    auxiliary vector is projected onto the intersection of the half-spaces
    ``dot(protected, auxiliary) >= 0`` for constraints it initially opposes.
    An active-set projection is used instead of sequential projections so a
    second constraint cannot silently undo the first one.
    """
    if not protected_gradients:
        raise ValueError("At least one protected gradient set is required")
    parameter_count = len(auxiliary_gradients)
    if any(len(gradients) != parameter_count for gradients in protected_gradients):
        raise ValueError("All gradient sets must have equal length")
    if not torch.isfinite(torch.as_tensor(auxiliary_weight)) or auxiliary_weight < 0:
        raise ValueError("Auxiliary weight must be finite and nonnegative")

    reference = next(
        (gradient for gradients in protected_gradients for gradient in gradients
         if gradient is not None),
        None,
    )
    if reference is None:
        reference = next((gradient for gradient in auxiliary_gradients if gradient is not None), None)
    device = reference.device if reference is not None else torch.device("cpu")

    def validate_gradient(gradient, paired):
        if gradient is None:
            return
        if not gradient.is_floating_point() or not torch.isfinite(gradient).all():
            raise ValueError("Gradients must be finite floating-point tensors")
        if paired is not None and (
            gradient.shape != paired.shape
            or gradient.device != paired.device
            or gradient.dtype != paired.dtype
        ):
            raise ValueError("Paired gradients must have matching shape, device, and dtype")

    for gradients in protected_gradients:
        for index, gradient in enumerate(gradients):
            validate_gradient(gradient, auxiliary_gradients[index])
    for index, gradient in enumerate(auxiliary_gradients):
        validate_gradient(gradient, None)

    templates = []
    for index in range(parameter_count):
        template = auxiliary_gradients[index]
        if template is None:
            template = next(
                (gradients[index] for gradients in protected_gradients
                 if gradients[index] is not None),
                None,
            )
        templates.append(template)
    if all(template is None for template in templates):
        return tuple(None for _ in auxiliary_gradients), {
            "projected": False,
            "active_constraint_count": 0,
            "protected_dot_products_before": [0.0] * len(protected_gradients),
            "protected_dot_products_after": [0.0] * len(protected_gradients),
            "auxiliary_norm": 0.0,
            "projected_auxiliary_norm": 0.0,
        }

    def flatten(gradients):
        return torch.cat([
            (torch.empty(0, dtype=torch.float64, device=device)
             if gradient is None and templates[index] is None else
             torch.zeros_like(templates[index]) if gradient is None else gradient)
            .detach().to(torch.float64).reshape(-1)
            for index, gradient in enumerate(gradients)
        ]) if parameter_count else torch.empty(0, dtype=torch.float64, device=device)

    auxiliary = flatten(auxiliary_gradients)
    protected = torch.stack([flatten(gradients) for gradients in protected_gradients])
    before = protected @ auxiliary
    active = {int(index) for index, value in enumerate(before) if float(value) < 0.0}
    projected = auxiliary
    for _ in range(len(protected_gradients) + 1):
        if active:
            active_indices = sorted(active)
            matrix = protected[active_indices]
            gram = matrix @ matrix.T
            coefficients = torch.linalg.pinv(gram) @ (matrix @ auxiliary)
            projected = auxiliary - matrix.T @ coefficients
        else:
            projected = auxiliary
        after = protected @ projected
        violated = {int(index) for index, value in enumerate(after) if float(value) < -1e-12}
        updated = active | violated
        if updated == active:
            break
        active = updated

    slices = []
    cursor = 0
    for gradient in auxiliary_gradients:
        size = 0 if gradient is None else gradient.numel()
        slices.append(projected[cursor:cursor + size])
        cursor += size
    base_gradients = protected_gradients[0]
    combined = []
    for index, (base, auxiliary_gradient) in enumerate(zip(base_gradients, auxiliary_gradients)):
        if base is None and auxiliary_gradient is None:
            combined.append(None)
            continue
        projected_auxiliary = None if auxiliary_gradient is None else slices[index].to(auxiliary_gradient).reshape_as(auxiliary_gradient)
        if base is None:
            combined.append(auxiliary_weight * projected_auxiliary)
        elif projected_auxiliary is None:
            combined.append(base)
        else:
            combined.append(base + auxiliary_weight * projected_auxiliary)

    auxiliary_norm = float(torch.linalg.vector_norm(auxiliary))
    projected_norm = float(torch.linalg.vector_norm(projected))
    protected_norms = torch.linalg.vector_norm(protected, dim=1)
    protected_cosines = [
        float(value / (norm * auxiliary_norm))
        if float(norm) > 0.0 and auxiliary_norm > 0.0 else None
        for value, norm in zip(before, protected_norms)
    ]
    return tuple(combined), {
        "projected": bool(active),
        "active_constraint_count": len(active),
        "protected_dot_products_before": [float(value) for value in before],
        "protected_dot_products_after": [float(value) for value in protected @ projected],
        "protected_auxiliary_cosines_before": protected_cosines,
        "auxiliary_norm": auxiliary_norm,
        "projected_auxiliary_norm": projected_norm,
    }
