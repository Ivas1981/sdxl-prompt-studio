from typing import Optional
from .schema import OutputScene, InputScene, RuleViolations
from .rules import (
    verify_scene as check_scene,
    build_violations_message,
    check_banned_words,
    check_abstractions,
    check_prompt_length,
    check_negative_length,
    check_eye_contact,
    check_name_pattern,
    check_placeholder_start
)


def verify_scene(
    scene: dict,
    positive: str = None,
    negative: str = None,
    used_outfits: Optional[list[str]] = None,
    camera_terms_to_avoid: Optional[list[str]] = None,
    require_exposure: bool = False,
    require_environment: bool = False,
    require_light: bool = False,
    require_name_content: bool = False,
    name_evidence: str = "",
    role: str = "",
    world: str = "",
    require_role: bool = False,
    require_world: bool = False,
    used_exposure_areas: Optional[list[str] | set[str]] = None,
) -> RuleViolations:
    """Thin wrapper over `rules.verify_scene`.

    `used_outfits`, `camera_terms_to_avoid` and `require_exposure` come from the
    generator/converter profile context.
    """
    return check_scene(
        scene,
        positive,
        negative,
        used_outfits=used_outfits,
        camera_terms_to_avoid=camera_terms_to_avoid,
        require_exposure=require_exposure,
        require_environment=require_environment,
        require_light=require_light,
        require_name_content=require_name_content,
        name_evidence=name_evidence,
        role=role,
        world=world,
        require_role=require_role,
        require_world=require_world,
        used_exposure_areas=used_exposure_areas,
    )


def build_reasoning_for_recheck(
    scene: dict,
    violations: RuleViolations
) -> str:
    if not violations.has_violations:
        return ""
    
    reasoning = "Fix these violations:\n"
    for v in violations.violations:
        if v.value in violations.details:
            reasoning += f"- {v.value}: {violations.details[v.value]}\n"
    
    return reasoning
