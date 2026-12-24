"""Fixed NovelAI V5 High sampling settings shared by payload and diagnostics."""

NAI_STEPS = 28
NAI_CFG_DEFAULT = 6.0
NAI_SAMPLER = "k_euler_ancestral"
NAI_NOISE_SCHEDULE = "karras"


def novelai_sampling_settings() -> dict[str, str | int | float]:
    """Return a fresh copy of the fixed sampling settings."""
    return {"steps": NAI_STEPS, "scale": NAI_CFG_DEFAULT, "sampler": NAI_SAMPLER,
            "noise_schedule": NAI_NOISE_SCHEDULE}
